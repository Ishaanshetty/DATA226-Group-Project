"""Random access into the ListenBrainz spark dump over HTTP.

The spark dump is one uncompressed ~245 GB ``.tar`` of numbered parquet files
that are ordered by time (0.parquet = 2005, the last file = the dump date).
Instead of downloading all of it we:

1. walk the 512-byte tar headers with HTTP Range requests to build an index
   (member name, byte offset, size) - cached as JSON after the first run;
2. read each candidate parquet *footer* through a seekable range-backed file
   object to get the min/max ``listened_at`` without downloading the data;
3. download only the members that overlap the time window we need.
"""

from __future__ import annotations

import http.client
import io
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TarMember:
    name: str
    offset: int  # byte offset of the member's data (after its header)
    size: int


class RangeClient:
    """Keep-alive HTTPS client that fetches byte ranges with retries."""

    def __init__(self, host: str, path: str, timeout: int = 120):
        self.host, self.path, self.timeout = host, path, timeout
        self._conn = http.client.HTTPSConnection(host, timeout=timeout)

    def get(self, start: int, end_inclusive: int, retries: int = 6) -> bytes:
        for attempt in range(retries):
            try:
                self._conn.request("GET", self.path, headers={"Range": f"bytes={start}-{end_inclusive}"})
                resp = self._conn.getresponse()
                body = resp.read()
                if resp.status not in (200, 206):
                    raise OSError(f"HTTP {resp.status} for range {start}-{end_inclusive}")
                return body
            except (OSError, http.client.HTTPException) as exc:
                wait = 2**attempt
                log.warning("range request failed (%s); retry in %ss", exc, wait)
                self._conn.close()
                time.sleep(wait)
                self._conn = http.client.HTTPSConnection(self.host, timeout=self.timeout)
        raise OSError(f"giving up on range {start}-{end_inclusive}")

    def stream_to(self, start: int, size: int, dest: Path, chunk: int = 8 << 20) -> None:
        """Download ``size`` bytes starting at ``start`` into ``dest`` (resumable)."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        done = tmp.stat().st_size if tmp.exists() else 0
        with open(tmp, "ab") as fh:
            while done < size:
                end = min(start + size, start + done + chunk) - 1
                data = self.get(start + done, end)
                fh.write(data)
                done += len(data)
        if tmp.stat().st_size != size:
            raise OSError(f"size mismatch for {dest}: {tmp.stat().st_size} != {size}")
        tmp.rename(dest)


def parse_header(block: bytes) -> tuple[str, int] | None:
    """Return (name, size) from a 512-byte ustar header, or None at end of archive."""
    if len(block) < 512 or block == b"\0" * 512:
        return None
    name = block[:100].rstrip(b"\0").decode()
    prefix = block[345:500].rstrip(b"\0").decode()
    if prefix:
        name = f"{prefix}/{name}"
    size = int(block[124:136].rstrip(b"\0 ").decode() or "0", 8)
    return name, size


def build_index(client: RangeClient, cache: Path) -> list[TarMember]:
    if cache.exists():
        return [TarMember(**m) for m in json.loads(cache.read_text())]
    members: list[TarMember] = []
    offset = 0
    t0 = time.time()
    while True:
        parsed = parse_header(client.get(offset, offset + 511))
        if parsed is None:
            break
        name, size = parsed
        members.append(TarMember(name=name, offset=offset + 512, size=size))
        offset += 512 + ((size + 511) // 512) * 512
        if len(members) % 500 == 0:
            log.info("indexed %d members (%.1f GB) in %.0fs", len(members), offset / 1e9, time.time() - t0)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps([asdict(m) for m in members]))
    return members


class RangeFile(io.RawIOBase):
    """Read-only, seekable file object over one tar member (for pyarrow)."""

    def __init__(self, client: RangeClient, member: TarMember):
        self.client, self.member, self.pos = client, member, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.member.size}[whence]
        self.pos = base + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.member.size - self.pos
        n = min(n, self.member.size - self.pos)
        if n <= 0:
            return b""
        data = self.client.get(self.member.offset + self.pos, self.member.offset + self.pos + n - 1)
        self.pos += len(data)
        return data

    def readinto(self, b) -> int:  # type: ignore[override]
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)
