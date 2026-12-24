import json

import numpy as np
import torch

from cropink import volume, whole
from cropink.scan import Scan


def test_blocks_give_the_same_volume_as_one_box(tmp_path, monkeypatch):
    """Written block by block and read back, the output equals the plain box reader's, across block borders too."""
    shape = (400, 420, 330)
    (tmp_path / "scan" / "0").mkdir(parents=True)
    (tmp_path / "scan" / "0" / ".zarray").write_text(json.dumps(dict(chunks=[128] * 3, shape=shape, dtype="|u1", compressor=None, zarr_format=2)))
    for k in np.ndindex(4, 4, 3):
        (tmp_path / "scan" / "0" / ".".join(map(str, k))).write_bytes(b"\x64" * 128 ** 3)
    scan = Scan(tmp_path / "scan")

    def crop(cube, o, *_):                                 # any answer that differs from cube to cube will do
        g = torch.Generator().manual_seed(int(o[0] * 7919 + o[1] * 104729 + o[2] * 13 + 10 ** 9))
        den = torch.rand(192, 192, 192, generator=g) * (torch.rand(192, 192, 192, generator=g) > .5)
        return den * torch.rand(192, 192, 192, generator=g), den
    monkeypatch.setattr(volume, "read_crop", crop)
    monkeypatch.setattr(whole, "read_crop", crop)
    want = volume.read_box(scan, None, (0, 0, 0), (384, 480, 384), None, None, "cpu", say=lambda *_: None)[96:288, 96:384, 96:288]
    whole.create(tmp_path / "ink", shape, dict(voxel_um=8.64))
    for b in ((1, 1), (3, 1)):
        whole.run_block(scan, None, b, (1, 3), 2, None, None, tmp_path / "ink", "cpu", min_fill=0.)
    got = Scan(tmp_path / "ink").box((96, 96, 96), (288, 384, 288))
    assert want.max() > 200 and abs(got.astype(int) - want).max() <= 1


def test_blocks_cover_the_scan_once():
    b = whole.blocks((1000, 2000, 1500), 4)
    assert len(b) == len(set(b)) and {(y // 4, x // 4) for y, x in b} == {(i, j) for i in range(6) for j in range(4)} and whole.C == 96
