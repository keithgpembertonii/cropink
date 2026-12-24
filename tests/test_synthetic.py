"""A made up scroll with letters painted just inside one sheet: the ink must come back on that sheet and nowhere else."""
import json

import numpy as np
import torch

from cropink.scan import Scan, centre_line
from cropink.volume import by_grain, by_sheets, origins, read_box

P, CY, CX, SHAPE = 17., 300., -250., (256, 384, 256)


def phase(z, y, x):
    return np.hypot(y - CY, x - CX) / P - np.arctan2(y - CY, x - CX) / (2 * np.pi)


def make(tmp):
    z, y, x = np.meshgrid(*[np.arange(n, dtype=np.float32) for n in SHAPE], indexing="ij")
    f = phase(z, y, x)
    d = (f - np.round(f)) * P
    ct = 70 + 70 * np.exp(-(d - 3) ** 2 / 18) + np.random.default_rng(0).normal(0, 5, SHAPE)
    level = np.round(phase(128., 192., 128.))
    painted = (np.round(f) == level) & (d > -3.2) & (d < .2) & (abs(z - 128) < 30) & (abs(y - 192) < 40)
    ct[painted] = 200
    ct = ct.clip(1, 255).astype(np.uint8)
    root = tmp / "scan" / "0"
    root.mkdir(parents=True)
    c = 128
    (root / ".zarray").write_text(json.dumps(dict(chunks=[c] * 3, shape=SHAPE, dtype="|u1", compressor=None, dimension_separator=".")))
    for k in np.ndindex(*[n // c for n in SHAPE]):
        (root / ".".join(map(str, k))).write_bytes(ct[tuple(slice(i * c, i * c + c) for i in k)].tobytes())
    (tmp / "centre.json").write_text(json.dumps(dict(points_zyx=[[0, CY, CX], [500, CY, CX]])))
    return ct, f, d, level, painted


class Bright:   # stands in for a reader: ink where the layers just inside the sheet are bright
    tile = 192

    def __call__(self, planes, mask):
        return torch.sigmoid((sum(planes(-o) for o in (1., 2.)) / 2 - 170) / 6) * mask


def test_ink_lands_on_its_sheet(tmp_path):
    ct, f, d, level, painted = make(tmp_path)
    here = {}
    scan = Scan(tmp_path / "scan")
    box = scan.box
    scan.box = lambda lo, hi, **k: here.update(o=np.asarray(lo)) or box(lo, hi, **k)

    def sheets(cube):   # a perfect sheet model, with the sign left random as the real one leaves it
        g = np.meshgrid(*[np.arange(192, dtype=np.float32) + o for o in here["o"]], indexing="ij")
        p = phase(*g)
        s = np.random.choice([-1, 1])
        return torch.from_numpy(s * (p - np.round(p.mean()))).float(), torch.from_numpy(np.clip(1 - abs(p - np.round(p)) * P / 4, 0, 1)).float()

    lo, hi = np.array([64, 96, 64]), np.array([192, 288, 192])
    ink = read_box(scan, centre_line(tmp_path / "centre.json"), lo, hi, by_sheets(sheets, [Bright()]), "cpu", say=lambda *_: None)
    w = tuple(slice(a, b) for a, b in zip(lo, hi))
    near = abs(d[w]) < .8
    own = near & (np.round(f[w]) == level) & (abs(np.arange(64, 192) - 128)[:, None, None] < 24) & (abs(np.arange(96, 288) - 192)[None, :, None] < 34)
    other = near & (abs(np.round(f[w]) - level) >= 1)
    assert (ink[own] > 127).mean() > .9
    assert (ink[other] > 127).mean() < .01


class BrightTiles:   # the same stand-in for tiles that are scaled already; layer 8 is the surface, higher ones lie further in
    def tiles(self, x):
        return torch.sigmoid(torch.maximum(x[:, 6:8].mean(1), x[:, 9:11].mean(1)) * 2 - 5)


def test_ink_lands_on_its_sheet_without_a_sheet_model(tmp_path):
    ct, f, d, level, painted = make(tmp_path)
    lo, hi = np.array([64, 128, 64]), np.array([192, 256, 192])
    m = by_grain([BrightTiles()])
    line = centre_line(tmp_path / "centre.json")
    cubes = set()

    def read(cube, o, centre):
        cubes.add(tuple(int(v) for v in o))
        return m.read(cube, o, centre)
    ink = read_box(Scan(tmp_path / "scan"), line, lo, hi, m._replace(read=read), "cpu", say=lambda *_: None) / 255.
    w = tuple(slice(a, b) for a, b in zip(lo, hi))
    inner = (abs(np.arange(64, 192) - 128)[:, None, None] < 24) & (abs(np.arange(128, 256) - 192)[None, :, None] < 34)
    wrap = np.round(f[w]) - level
    at = {o: ink[(abs(d[w] - o) < 1) & (wrap == 0) & inner].mean() for o in range(-8, 9, 2)}      # by distance from the painted sheet
    next_to = max(ink[(abs(d[w] - o) < 1) & (abs(wrap) == 1) & inner].mean() for o in range(-8, 9, 2))
    assert all(v % 128 == 0 for o in cubes for v in o) and len(cubes) == 18                        # the grid is fixed to the scan
    assert max(at, key=at.get) in (-2, 0)                                                         # the paint lies 0 to 3 voxels inside
    assert at[-2] > .35 and next_to < at[-2] / 5


def test_box_reads_match_the_scan(tmp_path):
    ct, *_ = make(tmp_path)
    s = Scan(tmp_path / "scan")
    assert (s.box((100, 90, -20), (200, 260, 140))[:, :, 20:] == ct[100:200, 90:260, :140]).all()
    assert (s.box((100, 90, -20), (200, 260, 140))[:, :, :20] == 0).all()


def test_cores_tile_the_box():
    o = origins((0, 0, 0), (192, 96, 288)) + 48
    assert len(o) == 2 * 1 * 3 and o.min() == 0 and o.max() == 192
