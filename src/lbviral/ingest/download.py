"""Download the most recent ``WINDOW_DAYS`` of listens from the spark dump.

Usage:
    python -m lbviral.ingest.download            # index + select + download
    python -m lbviral.ingest.download --dry-run  # only print what would be fetched

The dump is chosen by ``LB_DUMP_NAME`` (config). Re-running with the same dump is
idempotent: finished files are skipped and the manifest is rewritten unchanged.
With ``--skip-if-unchanged`` (used by the Airflow DAG) the process exits with code
99 when nothing new was fetched; BashOperator marks that as *skipped*, so no
Dataset event is emitted and ETL/train/score are not re-triggered for old data.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from lbviral import config
from lbviral.ingest.remote_tar import RangeClient, RangeFile, TarMember, build_index

log = logging.getLogger("lbviral.ingest")


def listened_at_range(client: RangeClient, member: TarMember) -> tuple[datetime, datetime]:
    """Min/max listened_at of one dump file without downloading it.

    Uses the footer statistics when present. Newer dump files are written
    without column statistics; then only the listened_at column chunk of the
    first and last row groups is fetched (files are time-ordered, a few MB).
    """
    pf = pq.ParquetFile(RangeFile(client, member))
    meta = pf.metadata
    col = meta.schema.to_arrow_schema().get_field_index("listened_at")
    stats = [meta.row_group(rg).column(col).statistics for rg in range(meta.num_row_groups)]
    if stats and all(s is not None and s.has_min_max for s in stats):
        return min(s.min for s in stats), max(s.max for s in stats)
    groups = sorted({0, meta.num_row_groups - 1})
    values = pa.concat_arrays(
        [pf.read_row_group(rg, columns=["listened_at"]).column(0).combine_chunks() for rg in groups]
    )
    mm = pc.min_max(values)
    return mm["min"].as_py(), mm["max"].as_py()


def select_members(
    client: RangeClient, members: list[TarMember], window_days: int
) -> tuple[list[TarMember], datetime, datetime]:
    """Binary-search the time-ordered parquet members for the first one in the window."""
    parquets = sorted(
        (m for m in members if m.name.endswith(".parquet")),
        key=lambda m: int(Path(m.name).stem),
    )
    _, dump_end = listened_at_range(client, parquets[-1])
    cutoff = dump_end - timedelta(days=window_days)
    lo, hi = 0, len(parquets) - 1
    while lo < hi:  # first member whose max listened_at >= cutoff
        mid = (lo + hi) // 2
        _, mx = listened_at_range(client, parquets[mid])
        if mx >= cutoff:
            hi = mid
        else:
            lo = mid + 1
    return parquets[lo:], cutoff, dump_end


def index_path(raw: Path) -> Path:
    """Tar index cache for the configured dump.

    The index is dump-specific (offsets differ between dumps). Keep the original
    ``tar_index.json`` for the dump recorded in the manifest and use a per-dump file
    for any other dump, so switching ``LB_DUMP_NAME`` never reuses stale offsets.
    """
    manifest = raw / "manifest.json"
    if not manifest.exists() or json.loads(manifest.read_text()).get("dump") == config.DUMP_NAME:
        return raw / "tar_index.json"
    return raw / f"tar_index_{config.DUMP_NAME}.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--window-days", type=int, default=config.WINDOW_DAYS)
    ap.add_argument("--skip-if-unchanged", action="store_true",
                    help="exit 99 (Airflow 'skipped') if no file was downloaded and the manifest is unchanged")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    raw = config.RAW_DIR
    client = RangeClient(config.MIRROR_HOST, config.SPARK_DUMP_PATH)
    members = build_index(client, index_path(raw))
    selected, cutoff, dump_end = select_members(client, members, args.window_days)
    total_gb = sum(m.size for m in selected) / 1e9
    log.info("window %s -> %s: %d files, %.1f GB", cutoff, dump_end, len(selected), total_gb)

    manifest = {
        "dump": config.DUMP_NAME,
        "window_start": cutoff.isoformat(),
        "window_end": dump_end.isoformat(),
        "files": [m.name for m in selected],
        "compressed_bytes": sum(m.size for m in selected),
    }
    if args.dry_run:
        print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, indent=2))
        return

    out_dir = raw / "parquet"

    def fetch(m: TarMember) -> str:
        dest = out_dir / Path(m.name).name
        if dest.exists() and dest.stat().st_size == m.size:
            return f"skip {dest.name}"
        RangeClient(config.MIRROR_HOST, config.SPARK_DUMP_PATH).stream_to(m.offset, m.size, dest)
        if pq.ParquetFile(dest).metadata.num_rows == 0:  # integrity check: footer must parse
            raise OSError(f"{dest} has no rows")
        return f"ok   {dest.name} ({m.size / 1e6:.0f} MB)"

    manifest_path = raw / "manifest.json"
    previous = manifest_path.read_text() if manifest_path.exists() else None
    fetched = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for fut in as_completed([pool.submit(fetch, m) for m in selected]):
            msg = fut.result()
            fetched += not msg.startswith("skip")
            log.info(msg)
    manifest_text = json.dumps(manifest, indent=2)
    manifest_path.write_text(manifest_text)
    log.info("done; %d files fetched; manifest at %s", fetched, manifest_path)
    if args.skip_if_unchanged and fetched == 0 and previous == manifest_text:
        log.info("nothing new for %s; exiting 99 so Airflow marks the task skipped", config.DUMP_NAME)
        sys.exit(99)


if __name__ == "__main__":
    main()
