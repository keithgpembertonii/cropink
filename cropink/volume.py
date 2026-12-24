"""Slides cubes over a box of the scan and blends their ink into one volume."""
import time
from collections import namedtuple

import numpy as np
import torch

from . import grain
from .readers import blend
from .sheets import CORE0, S, STRIDE, crop_sheets, samp


Method = namedtuple("Method", "name read size step before")   # read(cube, origin, centre); cubes start `before` ahead of a multiple of `step`


def by_grain(readers, views=4):
    """No sheet model: surfaces follow the grain of the papyrus, tiles are read four ways."""
    return Method("grain", lambda cube, o, centre: grain.read_crop(cube, o, centre, readers, views), grain.S, grain.STRIDE, grain.CORE0)


def by_sheets(sheet_model, readers):
    """Sheets come from the organisers' winding_surface_model_v3."""
    return Method("sheets", lambda cube, o, centre: read_crop(cube, o, centre, sheet_model, readers), S, STRIDE, CORE0)


def origins(lo, hi, before=CORE0, step=STRIDE):
    """Cube corners whose central 96 cubes tile the box."""
    ax = [np.arange(a - before, b - before, step) for a, b in zip(lo, hi)]
    return np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)


def lattice(lo, hi, m):
    """Corners of every cube that touches the box. The grid is fixed to the scan, so a voxel gets the same answer whatever box it is asked in."""
    if m.name == "sheets":
        return origins(lo, hi)
    ax = [np.arange((a // m.step - m.size // m.step + 1) * m.step - m.before, b, m.step) for a, b in zip(lo, hi)]
    return np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)


def hann(n, device):
    w = torch.hann_window(n + 2, periodic=False, device=device)[1:-1]
    return torch.outer(w, w).clamp_min(1e-3)


@torch.no_grad()
def read_crop(cube, origin, centre, sheet_model, readers, reach=8, sigma=2.5):
    """One 192 cube (uint8 tensor) -> (ink sum, weight), each (192, 192, 192). Uses this cube and the centre line only.
    Ink is written up to `reach` voxels either side of its sheet, fading with distance, so the nearest sheet decides each voxel."""
    dev = cube.device
    num, den = torch.zeros(S ** 3, device=dev), torch.zeros(S ** 3, device=dev)
    ct = cube.float()
    if not (ct > 0).any():
        return num.view(S, S, S), den.view(S, S, S)
    phase, band = sheet_model(ct)
    T = readers[0].tile
    sh = crop_sheets(ct, phase, band, origin, lambda z: tuple(np.ravel(centre(z))), spacing=48, T=T, keep_min=.3, hmax=80)
    if sh is None:
        return num.view(S, S, S), den.view(S, S, S)
    planes = lambda o: samp(ct[None], sh["P"] + o * sh["N"])[..., 0].round()
    mask = sh["ok"] & (planes(0.) > 0)
    good = mask.float().mean((1, 2)) > .25
    if not good.any():
        return num.view(S, S, S), den.view(S, S, S)
    sh = {k: v[good] for k, v in sh.items()}
    mask = mask[good]
    maps = [r(planes, mask) for r in readers]
    ink = maps[0] if len(maps) == 1 else blend(maps)
    w = hann(T, dev)[None] * mask
    for t in range(-reach, reach + 1):
        fade = float(np.exp(-t * t / (2 * sigma ** 2)))
        q = torch.floor(sh["P"] + t * sh["N"] + .5).long()   # round() sends every half to the even slice and leaves each other one empty
        m = (w > 0) & (q >= 0).all(-1) & (q < S).all(-1)
        i = ((q[..., 0] * S + q[..., 1]) * S + q[..., 2])[m]
        den.index_add_(0, i, fade * w[m])
        num.index_add_(0, i, fade * (w * ink)[m])
    return num.view(S, S, S), den.view(S, S, S)


def read_box(scan, centre, lo, hi, method, device="cuda", say=print):
    """uint8 ink volume (0 to 255) for lo <= zyx < hi. 0 also marks voxels without an answer."""
    lo, hi = np.asarray(lo), np.asarray(hi)
    num, den = np.zeros(hi - lo, np.float32), np.zeros(hi - lo, np.float32)
    o, t0, size = lattice(lo, hi, method), time.time(), method.size
    for n, c in enumerate(o):
        ct = scan.box(c, c + size, keep_from_z=c[0])
        if method.name == "sheets" or (ct > 0).mean() >= .05:
            a, w = (v.cpu().numpy() for v in method.read(torch.from_numpy(ct).to(device), c, centre))
            p, q = np.maximum(lo, c), np.minimum(hi, c + size)
            big, small = tuple(slice(*t) for t in zip(p - lo, q - lo)), tuple(slice(*t) for t in zip(p - c, q - c))
            num[big] += a[small]
            den[big] += w[small]
        if n % 50 == 49 or n + 1 == len(o):
            say(f"{n + 1}/{len(o)} cubes, {time.time() - t0:.0f} s")
    return finish(num, den)


def finish(num, den):
    return (np.where(den > 1e-6, num / np.maximum(den, 1e-9), 0) * 255).round().astype(np.uint8)
