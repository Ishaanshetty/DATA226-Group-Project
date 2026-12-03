import io
import tarfile

from lbviral.ingest.remote_tar import RangeFile, TarMember, parse_header


def _tar_bytes(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class FakeClient:
    def __init__(self, blob: bytes):
        self.blob = blob

    def get(self, start: int, end: int) -> bytes:
        return self.blob[start : end + 1]


def _walk(blob: bytes) -> list[TarMember]:
    client, off, out = FakeClient(blob), 0, []
    while (h := parse_header(client.get(off, off + 511))) is not None:
        name, size = h
        out.append(TarMember(name, off + 512, size))
        off += 512 + ((size + 511) // 512) * 512
    return out


def test_header_walk_matches_tarfile():
    files = {"dump/0.parquet": b"a" * 700, "dump/1.parquet": b"b" * 10, "dump/TIMESTAMP": b"2026"}
    blob = _tar_bytes(files)
    members = _walk(blob)
    assert [m.name for m in members] == list(files)
    for m in members:
        assert blob[m.offset : m.offset + m.size] == files[m.name]


def test_range_file_seek_and_read():
    blob = _tar_bytes({"x.bin": bytes(range(200))})
    m = _walk(blob)[0]
    f = RangeFile(FakeClient(blob), m)
    f.seek(-8, io.SEEK_END)
    assert f.read() == bytes(range(192, 200))
    f.seek(10)
    assert f.read(5) == bytes(range(10, 15)) and f.tell() == 15
    assert f.read(1000) == bytes(range(15, 200)) and f.read(1) == b""
