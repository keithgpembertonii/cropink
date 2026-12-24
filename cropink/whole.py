"""cropink-volume: 3D ink for a whole scroll or a range of slices, written straight to an OME zarr that VC3D can open.

Every prediction comes from one 192 voxel cube (1.66 to 1.80 mm) and the centre line. Overlapping cubes are averaged with fixed weights,
nothing else is shared between them. Work goes block by block, so memory stays small, a stopped run picks up where it left off, and
several graphics cards can share one scroll (--part)."""
import json
import time
from pathlib import Path

import numpy as np
import torch

from .sheets import CORE0, S, STRIDE
from .volume import read_crop

C = STRIDE                                                 # chunk edge of the output


def create(out, shape, attrs):
    """Empty uint8 zarr (v2) with one level at out/0."""
    out = Path(out)
    (out / "0").mkdir(parents=True, exist_ok=True)
    meta = dict(zarr_format=2, shape=[int(v) for v in shape], chunks=[C] * 3, dtype="|u1", fill_value=0, order="C", filters=None,
                dimension_separator="/", compressor=dict(id="zlib", level=3))
    old = out / "0" / ".zarray"
    if old.exists() and json.loads(old.read_text())["shape"] != meta["shape"]:
        raise ValueError(f"{out} already holds a volume of another shape")
    axes = [dict(name=a, type="space", unit="micrometer") for a in "zyx"]
    scale = dict(path="0", coordinateTransformations=[dict(type="scale", scale=[attrs["voxel_um"]] * 3)])
    old.write_text(json.dumps(meta))
    (out / ".zgroup").write_text('{"zarr_format": 2}')
    (out / ".zattrs").write_text(json.dumps(dict(multiscales=[dict(version="0.4", axes=axes, datasets=[scale])], cropink=attrs), indent=1))


def write_chunk(out, key, block):
    import zlib
    p = Path(out) / "0" / "/".join(map(str, key))
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + ".part")
    t.write_bytes(zlib.compress(block.tobytes(), 3))
    t.replace(p)


def blocks(shape, across):
    n = [int(np.ceil(s / C)) for s in shape]
    return [(y, x) for y in range(0, n[1], across) for x in range(0, n[2], across)]


def run_block(scan, centre, block, z, across, sheet_model, readers, out, device="cuda", min_fill=.05):
    """Reads chunk rows and columns block .. block + across over chunk layers z[0] .. z[1]. Returns (cubes read, chunks written)."""
    n = [int(np.ceil(s / C)) for s in scan.shape]
    ys, xs = (range(b, min(b + across, m)) for b, m in zip(block, n[1:]))
    acc, cubes, written = {}, 0, 0
    for k in range(z[0] - 1, z[1] + 1):                    # one more cube on every side, so that borders are blended like the inside
        for j in range(ys[0] - 1, ys[-1] + 2):
            for i in range(xs[0] - 1, xs[-1] + 2):
                o = np.array([k, j, i]) * C - CORE0
                if len(scan.held) > 250:
                    scan.held = {}
                ct = scan.box(o, o + S)
                if (ct > 0).mean() < min_fill:
                    continue
                num, den = (v.cpu().numpy() for v in read_crop(torch.from_numpy(ct).to(device), o, centre, sheet_model, readers))
                cubes += 1
                for key in np.ndindex(3, 3, 3):
                    c = (k - 1 + key[0], j - 1 + key[1], i - 1 + key[2])
                    if not (z[0] <= c[0] < z[1] and c[1] in ys and c[2] in xs):
                        continue
                    lo = np.maximum(np.array(c) * C, o)
                    hi = np.minimum(np.array(c) * C + C, o + S)
                    a, b = tuple(slice(*t) for t in zip(lo - o, hi - o)), tuple(slice(*t) for t in zip(lo - np.array(c) * C, hi - np.array(c) * C))
                    if not (den[a] > 0).any():
                        continue
                    if c not in acc:
                        acc[c] = np.zeros((2, C, C, C), np.float32)
                    acc[c][0][b] += num[a]
                    acc[c][1][b] += den[a]
        for c in [c for c in acc if c[0] < k]:             # no later cube reaches these
            s, w = acc.pop(c)
            v = (np.where(w > 0, s / np.maximum(w, 1e-9), 0) * 255).round().astype(np.uint8)
            if v.any():
                write_chunk(out, c, v)
                written += 1
    for c, (s, w) in acc.items():
        v = (np.where(w > 0, s / np.maximum(w, 1e-9), 0) * 255).round().astype(np.uint8)
        if v.any():
            write_chunk(out, c, v)
            written += 1
    return cubes, written


def main(argv=None):
    """cropink-volume --scroll PHerc1447 --z 13920 14304 --out ink.zarr"""
    import argparse

    from .catalog import add_arguments, resolve
    from .cli import sheet_model
    from .readers import NineMicron
    from .scan import Scan, centre_line
    ap = argparse.ArgumentParser(description="3D ink for a whole scroll or a range of slices.")
    add_arguments(ap)
    ap.add_argument("--z", nargs=2, type=int, metavar=("FROM", "TO"), help="range of slices, widened to multiples of 96; the whole scan when left out")
    ap.add_argument("--top-third", action="store_true", help="the highest third of the slices, where the 3D Ink Detection Prize is judged")
    ap.add_argument("--part", default="1/1", help="share the work: 2/4 is the second of four machines")
    ap.add_argument("--across", type=int, default=16, help="size of a block in chunks of 96 voxels; smaller needs less memory and is slower")
    ap.add_argument("--fast", action="store_true", help="one pass instead of three")
    ap.add_argument("--um", type=float, help="voxel size, when the scan is given by hand (8.64 if left out)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True, help="folder of the output zarr")
    a = ap.parse_args(argv)
    found = resolve(ap, a)
    um = a.um or found or 8.64
    if not 8. < um < 10.:
        ap.error("made for scans of 8.6 to 9.4 microns")
    scan = Scan(a.volume)
    depth = int(scan.shape[0])
    z = (int(np.ceil(2 * depth / 3)), depth) if a.top_third else tuple(a.z or (0, depth))
    layers = (max(0, z[0] // C), int(np.ceil(min(z[1], depth) / C)))
    if layers[0] >= layers[1]:
        ap.error("the range of slices is empty")
    part, parts = map(int, a.part.split("/"))
    create(a.out, scan.shape, dict(voxel_um=um, scan=str(a.volume), centre=str(a.centre), readers=[Path(str(r)).name for r in a.reader], passes=1 if a.fast else 3))
    model, readers, line = sheet_model(a.sheets, a.device), [NineMicron(r, a.device, tta=not a.fast) for r in a.reader], centre_line(a.centre)
    done = Path(a.out) / "done"
    done.mkdir(exist_ok=True)
    todo = blocks(scan.shape, a.across)[part - 1::parts]
    t0 = time.time()
    for n, b in enumerate(todo):
        mark = done / f"{layers[0]}-{layers[1]}-{b[0]}-{b[1]}-{a.across}"
        if mark.exists():
            continue
        cubes, written = run_block(scan, line, b, layers, a.across, model, readers, a.out, a.device)
        mark.write_text(json.dumps(dict(cubes=cubes, chunks=written)))
        print(f"block {n + 1}/{len(todo)}: {cubes} cubes, {written} chunks, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
