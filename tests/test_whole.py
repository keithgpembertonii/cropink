import json

import numpy as np
import pytest
import torch

from cropink import whole
from cropink.scan import Scan
from cropink.volume import Method, read_box


@pytest.mark.parametrize("name,size,step,before", [("sheets", 192, 96, 48), ("grain", 256, 128, 0)])
def test_blocks_give_the_same_volume_as_one_box(tmp_path, name, size, step, before):
    """Written block by block and read back, the output equals the plain box reader's, across block borders too."""
    shape = (400, 540, 540)
    (tmp_path / "scan" / "0").mkdir(parents=True)
    (tmp_path / "scan" / "0" / ".zarray").write_text(json.dumps(dict(chunks=[128] * 3, shape=shape, dtype="|u1", compressor=None, zarr_format=2)))
    for k in np.ndindex(4, 5, 5):
        (tmp_path / "scan" / "0" / ".".join(map(str, k))).write_bytes(b"\x64" * 128 ** 3)
    scan = Scan(tmp_path / "scan")

    def crop(cube, o, *_):                                 # any answer that differs from cube to cube will do
        g = torch.Generator().manual_seed(int(o[0] * 7919 + o[1] * 104729 + o[2] * 13 + 10 ** 9))
        den = torch.rand(size, size, size, generator=g) * (torch.rand(size, size, size, generator=g) > .5)
        return den * torch.rand(size, size, size, generator=g), den
    m = Method(name, crop, size, step, before)
    lo, hi = np.array([1, 1, 1]) * step, np.array([3, 4, 3]) * step
    pad = step if name == "sheets" else 0                  # the box reader tiles cores; one more ring gives the inside every cube
    want = read_box(scan, None, lo - pad, hi + pad, m, "cpu", say=lambda *_: None)
    want = want[tuple(slice(pad, n - pad) for n in want.shape)]
    whole.create(tmp_path / "ink", shape, dict(voxel_um=8.64), step)
    for b in ((1, 1), (3, 1)):
        whole.run_block(scan, None, b, (1, 3), 2, m, tmp_path / "ink", "cpu", min_fill=0.)
    got = Scan(tmp_path / "ink").box(lo, hi)
    assert want.max() > 200 and abs(got.astype(int) - want).max() <= 1


def test_blocks_cover_the_scan_once():
    b = whole.blocks((1000, 2000, 1500), 4, 96)
    assert len(b) == len(set(b)) and {(y // 4, x // 4) for y, x in b} == {(i, j) for i in range(6) for j in range(4)}
