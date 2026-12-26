"""The two layouts of a scan give the same boxes: plain zarr v2, and zarr v3 shards of vc-delta3d chunks (the reconstructions of December 2026)."""
import http.server
import json
import struct
import threading

import numpy as np
import pytest

from cropink.scan import Scan, settings

delta = pytest.importorskip("vc_delta3d")


def write_v3(root, vol, chunk=32, per=4):
    side = chunk * per
    (root / "0").mkdir(parents=True)
    inner = dict(chunk_shape=[chunk] * 3, codecs=[dict(name="bytes"), dict(name="vc-delta3d")], index_codecs=[dict(name="bytes"), dict(name="crc32c")], index_location="end")
    meta = dict(zarr_format=3, node_type="array", shape=list(vol.shape), data_type="uint8", fill_value=0, chunk_grid=dict(name="regular", configuration=dict(chunk_shape=[side] * 3)),
                chunk_key_encoding=dict(name="default", configuration=dict(separator="/")), codecs=[dict(name="sharding_indexed", configuration=inner)])
    (root / "0" / "zarr.json").write_text(json.dumps(meta))
    pad = np.zeros([-(-n // side) * side for n in vol.shape], np.uint8)
    pad[tuple(slice(n) for n in vol.shape)] = vol
    for s in np.ndindex(*[n // side for n in pad.shape]):
        body, table = b"", []
        for r in np.ndindex(per, per, per):
            c = pad[tuple(slice((a * per + b) * chunk, (a * per + b + 1) * chunk) for a, b in zip(s, r))]
            if not c.any():
                table.append((2 ** 64 - 1,) * 2)
                continue
            packed = delta.compress(c.tobytes(), chunk, chunk, chunk, 1)
            table.append((len(body), len(packed)))
            body += packed
        if body:
            f = root / "0" / "c" / "/".join(map(str, s))
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(body + b"".join(struct.pack("<QQ", *t) for t in table) + b"\0" * 4)


@pytest.fixture(scope="module")
def scan(tmp_path_factory):
    rng, root = np.random.default_rng(3), tmp_path_factory.mktemp("v3")
    vol = rng.integers(1, 255, (200, 150, 290), np.uint8)
    vol[:70, :, 100:260] = 0                                                 # empty chunks, and one empty shard below
    vol[:128, :128, 128:256] = 0
    write_v3(root, vol)
    return root, vol


def same(sc, vol):
    rng = np.random.default_rng(8)
    for _ in range(25):
        lo = rng.integers(-40, 180, 3)
        hi = lo + rng.integers(1, 170, 3)
        want = np.zeros(hi - lo, np.uint8)
        a, b = np.maximum(lo, 0), np.minimum(hi, vol.shape)
        if (a < b).all():
            want[tuple(slice(*t) for t in zip(a - lo, b - lo))] = vol[tuple(slice(*t) for t in zip(a, b))]
        assert (sc.box(lo, hi) == want).all()
        if rng.random() < .3:
            sc.held = {}


def test_v3_from_disk(scan):
    same(Scan(scan[0]), scan[1])


def test_v3_over_http(scan):
    root, vol = scan

    class Bucket(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            p = root / self.path.strip("/")
            if not p.is_file():
                return self.send_error(404)
            b, r = p.read_bytes(), self.headers.get("Range")
            if r:
                first, last = r.split("=")[1].split("-")
                b = b[int(first):int(last) + 1] if first else b[-int(last):]
            self.send_response(206 if r else 200)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def log_message(self, *_):
            pass
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Bucket)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        same(Scan(f"http://127.0.0.1:{s.server_port}"), vol)
    finally:
        s.shutdown()


def test_a_missing_scan_says_so(tmp_path):
    with pytest.raises(FileNotFoundError):
        Scan(tmp_path)


def test_settings_may_be_gzipped():
    import gzip
    assert settings(gzip.compress(b'{"a": 1}')) == settings(b'{"a": 1}') == {"a": 1}
