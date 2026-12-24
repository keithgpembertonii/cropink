"""A made up scroll with bars painted along one sheet: the strip must follow that sheet, show the bars, and save a surface others can load."""
import json

import numpy as np
import tifffile
import torch

import test_synthetic as ts
from cropink.scan import Scan, centre_line
from cropink.strip import follow, save_tifxyz


def test_strip_follows_its_sheet(tmp_path, monkeypatch):
    monkeypatch.setattr(ts, "SHAPE", (256, 512, 256))
    ct, f, d, _, _ = ts.make(tmp_path)
    level = np.round(ts.phase(128., 256., 128.))
    z, y = np.arange(256)[:, None, None], np.arange(512)[None, :, None]
    ct = np.where(ct > 180, 90, ct).astype(np.uint8)
    ct[(np.round(f) == level) & (d > -3.2) & (d < .2) & (abs(z - 128) < 30) & (y // 24 % 2 == 0)] = 200
    c = 128
    for k in np.ndindex(2, 4, 2):
        (tmp_path / "scan" / "0" / ".".join(map(str, k))).write_bytes(ct[tuple(slice(i * c, i * c + c) for i in k)].tobytes())
    here, scan = {}, Scan(tmp_path / "scan")
    box = scan.box
    scan.box = lambda lo, hi, **k: here.update(o=np.asarray(lo)) or box(lo, hi, **k)

    def sheets(cube):
        p = ts.phase(*np.meshgrid(*[np.arange(192, dtype=np.float32) + o for o in here["o"]], indexing="ij"))
        s = np.random.choice([-1, 1])
        return torch.from_numpy(s * (p - np.round(p.mean()))).float(), torch.from_numpy(np.clip(1 - abs(p - np.round(p)) * ts.P / 4, 0, 1)).float()

    start = np.argwhere((np.round(f) == level) & (abs(d) < .5) & (z == 128) & (y == 256))[0]
    s = follow(scan, centre_line(tmp_path / "centre.json"), start, sheets, [ts.Bright()], "cpu", half=(0, 108), check=True)
    q = s.zyx[s.covered]
    off = abs(ts.phase(*q.T) - level) * ts.P
    assert s.covered.mean() > .8 and np.percentile(off, 99) < 1.5                      # it stays on its own sheet
    want = (abs(q[:, 0] - 128) < 26) & (np.floor(q[:, 1] / 24) % 2 == 0) & (abs(q[:, 1] % 24 - 12) < 9)
    bare = (abs(q[:, 0] - 128) < 26) & (np.floor(q[:, 1] / 24) % 2 == 1) & (abs(q[:, 1] % 24 - 12) < 9)
    ink = s.ink[s.covered] > .5
    assert ink[want].mean() > .95 and ink[bare].mean() < .02                           # and shows the bars on it
    assert s.doubtful() < .02                                                            # which vanish with the layers reversed
    meta = save_tifxyz(s, tmp_path / "surface", 8.64)
    g = np.stack([tifffile.imread(tmp_path / "surface" / f"{c}.tif") for c in "xyz"], -1)
    on = (g > 0).all(-1)
    assert g.dtype == np.float32 and meta["scale"] == [.05, .05] and json.loads((tmp_path / "surface/meta.json").read_text())["format"] == "tifxyz"
    r, k = np.argwhere(on[:-1, :-1] & on[1:, :-1] & on[:-1, 1:]).mean(0).astype(int)
    out = np.cross(g[r, k + 1] - g[r, k], g[r + 1, k] - g[r, k])
    assert np.linalg.norm(g[r, k + 1] - g[r, k]) > 17 and out @ (g[r, k] - np.array([ts.CX, ts.CY, g[r, k, 2]])) > 0   # columns by rows points outward
