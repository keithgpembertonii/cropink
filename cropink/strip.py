"""From one point in a raw scan to a readable strip: follows the papyrus sheet through that point and draws the ink on it.

No traced surface and no surface prediction volume are needed. The strip is returned with its 3D position at every pixel, so it can be
saved as a tifxyz surface and opened, grown or rendered in VC3D."""
import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .readers import blend
from .sheets import S, crop_sheets, samp


@dataclass
class Strip:
    """Pictures share one pixel grid, one pixel per voxel, turned so that writing reads the right way round."""
    papyrus: np.ndarray
    ink: np.ndarray                # 0 to 1
    covered: np.ndarray            # bool
    zyx: np.ndarray                # position of every pixel, nan where nothing was found
    cubes: int = 0
    refused: dict = field(default_factory=dict)
    backwards: np.ndarray | None = None    # the same reading with the layers reversed: ink seen here too is a false alarm

    def doubtful(self):
        """Share of the ink that the reversed reading shows in the same place. None when the check was not run."""
        hit = (self.ink > .5) & self.covered
        return None if self.backwards is None or not hit.any() else float((self.backwards[hit] > .5).mean())


@torch.no_grad()
def tiles(cube, origin, centre, sheet_model, readers, near, check=False, keep=.1):
    """Every sheet tile near a point of one cube: positions, usable pixels, ink, grey values, ink with the layers reversed. None when there is none."""
    ct = cube.float()
    if not (ct > 0).any():
        return None
    phase, band = sheet_model(ct)
    sh = crop_sheets(ct, phase, band, origin, lambda z: tuple(np.ravel(centre(z))), near=near, spacing=48, T=readers[0].tile, keep_min=keep, hmax=80)
    if sh is None:
        return None
    planes = lambda o: samp(ct[None], sh["P"] + o * sh["N"])[..., 0].round()
    mask = sh["ok"] & (planes(0.) > 0)
    good = mask.float().mean((1, 2)) > .08
    if not good.any():
        return None
    sh, mask = {k: v[good] for k, v in sh.items()}, mask[good]
    def read(at):
        maps = [r(at, mask) for r in readers]
        return (maps[0] if len(maps) == 1 else blend(maps)).float().cpu().numpy()
    ink = read(planes)
    return sh["P"].cpu().numpy() + np.asarray(origin), mask.cpu().numpy(), ink, planes(0.).cpu().numpy(), read(lambda o: planes(-o)) if check else ink


def follow(scan, centre, point, sheet_model, readers, device="cuda", half=(144, 288), step=36, limit=70, touch=3.5, slip=6., check=False, say=lambda *_: None):
    """Follows the sheet nearest `point` (z, y, x in full resolution voxels) outward, nearest gaps first.

    half: how far to go up and down, and left and right, in voxels. limit: the most cubes to read.
    A new tile must pass within `touch` voxels of the sheet so far and agree with it to `slip` voxels where they overlap; otherwise it is
    refused and the walk goes round it. check: also read every tile with its layers reversed."""
    T = readers[0].tile
    H, W = 2 * half[0] + T, 2 * half[1] + T
    xyz = np.full((H, W, 3), np.nan, np.float32)               # first answer: steers the walk
    pos = np.zeros((H, W, 3), np.float32)                      # weighted mean: what is returned
    ink, back, ct, wt = (np.zeros((H, W), np.float32) for _ in range(4))
    h = np.hanning(T + 2)[1:-1]
    w0 = (np.outer(h, h) + 1e-3).astype(np.float32)
    steps = [(i, j) for i in range(-(half[0] // step), half[0] // step + 1) for j in range(-(half[1] // step), half[1] // step + 1)]
    steps.sort(key=lambda k: k[0] ** 2 + k[1] ** 2)
    seen, cubes, refused = set(), 0, dict(empty=0, apart=0, slipped=0)
    pixel = lambda k: (H // 2 + k[0] * step, W // 2 + k[1] * step)

    def next_step():
        for k in steps:
            if k in seen:
                continue
            y, x = pixel(k)
            if k != (0, 0):
                if np.isnan(xyz[y, x, 0]):
                    continue
                if np.isfinite(xyz[max(0, y - 84):y + 84, max(0, x - 84):x + 84, 0]).mean() > .9:
                    seen.add(k)                                # nothing left to gain here
                    continue
            return k

    while cubes < limit and (k := next_step()) is not None:
        seen.add(k)
        y, x = pixel(k)
        p = np.asarray(point, float) if k == (0, 0) else xyz[y, x].astype(float)
        o = np.floor(p).astype(int) - S // 2
        if len(scan.held) > 300:
            scan.held = {}
        r = tiles(torch.from_numpy(scan.box(o, o + S)).to(device), o, centre, sheet_model, readers,
                  lambda q, p=p: np.linalg.norm(q - p, axis=1) < 60, check)
        cubes += 1
        if cubes % 10 == 0:
            say(f"{cubes} cubes, {np.isfinite(xyz[..., 0]).mean():.0%} of the strip")
        if r is None:
            refused["empty"] += 1
            continue
        P, m, f, c, b = r
        d = np.where(m, np.linalg.norm(P - p, axis=-1), 1e9)
        dm = d.reshape(len(d), -1).min(1)
        cand = np.nonzero(dm <= (touch if k != (0, 0) else max(touch, 12.)))[0]
        if not len(cand):
            refused["apart"] += 1
            continue
        i = int(dm.argmin()) if k == (0, 0) else int(cand[np.argmax(m[cand].mean((1, 2)))])
        ty, tx = np.unravel_index(int(d[i].argmin()), d[i].shape)
        cy, cx = y - ty, x - tx
        y0, x0, y1, x1 = max(cy, 0), max(cx, 0), min(cy + T, H), min(cx + T, W)
        big, sm = (slice(y0, y1), slice(x0, x1)), (slice(y0 - cy, y1 - cy), slice(x0 - cx, x1 - cx))
        a, mm, old = P[i][sm], m[i][sm], xyz[big]
        both = mm & np.isfinite(old[..., 0])
        if both.sum() > 300 and np.median(np.linalg.norm(old[both] - a[both], axis=-1)) > slip:
            refused["slipped"] += 1
            continue
        w = w0[sm] * mm
        ink[big] += w * f[i][sm]
        back[big] += w * b[i][sm]
        ct[big] += w * c[i][sm]
        pos[big] += w[..., None] * np.where(mm[..., None], a, 0)
        wt[big] += w
        new = mm & np.isnan(old[..., 0])
        old[new] = a[new]
    on = wt > 1e-4
    n = np.maximum(wt, 1e-6)
    zyx = np.where(on[..., None], pos / n[..., None], np.nan)
    turn = lambda v: v[:, ::-1].copy()                          # tiles come mirrored to the published canvases
    return Strip(turn(ct / n), turn(ink / n), turn(on), turn(zyx), cubes, refused, turn(back / n) if check else None)


def save_tifxyz(strip, folder, voxel_um, step=20, source="cropink strip"):
    """Writes the strip as a tifxyz surface folder (x.tif, y.tif, z.tif, meta.json), one grid point every `step` voxels, -1 where empty."""
    import tifffile
    g, on = strip.zyx[::step, ::step], strip.covered[::step, ::step]
    g = np.where(on[..., None], g, -1).astype(np.float32)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate("zyx"):
        tifffile.imwrite(folder / f"{c}.tif", g[..., i])
    quads = int((on[:-1, :-1] & on[1:, :-1] & on[:-1, 1:] & on[1:, 1:]).sum())
    v = g[on]
    box = [v.min(0)[::-1].tolist(), v.max(0)[::-1].tolist()] if on.any() else [[-1.] * 3] * 2
    meta = dict(scale=[1 / step] * 2, bbox=box, area_vx2=quads * step ** 2, area_cm2=quads * step ** 2 * voxel_um ** 2 / 1e8,
                format="tifxyz", type="seg", uuid=str(uuid.uuid4()), source=source)
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def main(argv=None):
    """cropink-strip --scroll PHerc1447 --point z y x --out folder"""
    import argparse

    import tifffile

    from .catalog import add_arguments, resolve
    from .cli import sheet_model
    from .readers import NineMicron
    from .scan import Scan, centre_line
    ap = argparse.ArgumentParser(description="Follow the sheet through one point of a raw scan and draw its ink.")
    add_arguments(ap)
    ap.add_argument("--point", required=True, type=float, nargs=3, metavar=("Z", "Y", "X"))
    ap.add_argument("--half", type=int, nargs=2, default=(144, 288), metavar=("UP", "ACROSS"), help="reach in voxels")
    ap.add_argument("--limit", type=int, default=70, help="the most cubes to read")
    ap.add_argument("--check", action="store_true", help="also read with the layers reversed, to expose false alarms")
    ap.add_argument("--um", type=float, help="voxel size for the area in meta.json, when the scan is given by hand (8.64 if left out)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True, help="folder for the surface, papyrus.tif and ink.tif")
    a = ap.parse_args(argv)
    found = resolve(ap, a)
    um = a.um or found or 8.64
    s = follow(Scan(a.volume), centre_line(a.centre), a.point, sheet_model(a.sheets, a.device), [NineMicron(r, a.device) for r in a.reader],
               a.device, tuple(a.half), limit=a.limit, check=a.check, say=print)
    if not s.covered.any():
        raise SystemExit("no sheet found at that point")
    meta = save_tifxyz(s, a.out, um)
    tifffile.imwrite(Path(a.out) / "ink.tif", (s.ink * s.covered * 255).round().astype(np.uint8))
    tifffile.imwrite(Path(a.out) / "papyrus.tif", (s.papyrus * s.covered).round().clip(0, 255).astype(np.uint8))
    if a.check:
        tifffile.imwrite(Path(a.out) / "ink_reversed.tif", (s.backwards * s.covered * 255).round().astype(np.uint8))
        print("share of the ink also seen with the layers reversed:", s.doubtful())
    print(f"wrote {a.out}: {s.covered.mean():.0%} covered, {meta['area_cm2']:.2f} square cm, {s.cubes} cubes, refused {s.refused}")


if __name__ == "__main__":
    main()
