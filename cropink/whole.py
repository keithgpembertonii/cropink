"""cropink-volume: 3D ink for a whole scroll or a range of slices, written straight to an OME zarr that VC3D can open.

Every prediction comes from one cube, 256 voxels (2.21 to 2.40 mm) or 192 with --method sheets, and the centre line. Overlapping cubes are averaged with fixed weights,
nothing else is shared between them. Work goes block by block, so memory stays small, a stopped run picks up where it left off, and
several graphics cards can share one scroll (--part)."""
import json
import time
from pathlib import Path

import numpy as np
import torch

from .volume import by_grain, by_sheets, finish


def create(out, shape, attrs, C):
    """Empty uint8 zarr (v2) with one level at out/0, in chunks of C voxels."""
    out = Path(out)
    (out / "0").mkdir(parents=True, exist_ok=True)
    meta = dict(zarr_format=2, shape=[int(v) for v in shape], chunks=[C] * 3, dtype="|u1", fill_value=0, order="C", filters=None,
                dimension_separator="/", compressor=dict(id="zlib", level=3))
    old = out / "0" / ".zarray"
    if old.exists() and any(json.loads(old.read_text())[k] != meta[k] for k in ("shape", "chunks")):
        raise ValueError(f"{out} already holds a volume of another shape or method")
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


def blocks(shape, across, C):
    n = [int(np.ceil(s / C)) for s in shape]
    return [(y, x) for y in range(0, n[1], across) for x in range(0, n[2], across)]


def run_block(scan, centre, block, z, across, method, out, device="cuda", min_fill=.05):
    """Reads chunk rows and columns block .. block + across over chunk layers z[0] .. z[1]. Returns (cubes read, chunks written)."""
    C, S = method.step, method.size
    n = [int(np.ceil(s / C)) for s in scan.shape]
    ys, xs = (range(b, min(b + across, m)) for b, m in zip(block, n[1:]))
    first, wide = -(method.before > 0), int(np.ceil((S - method.before) / C)) + (method.before > 0)      # chunks that a cube reaches, from its own
    reach = lambda r: range(r[0] - first - wide + 1, r[-1] - first + 1)                                 # cubes that reach a run of chunks
    acc, cubes, written = {}, 0, 0

    def flush(keys):
        done = 0
        for c in keys:
            v = finish(*acc.pop(c))
            if v.any():
                write_chunk(out, c, v)
                done += 1
        return done
    for k in reach(range(*z)):
        for j in reach(ys):
            for i in reach(xs):
                o = np.array([k, j, i]) * C - method.before
                if len(scan.held) > 250:
                    scan.held = {}
                ct = scan.box(o, o + S)
                if (ct > 0).mean() < min_fill:
                    continue
                num, den = (v.cpu().numpy() for v in method.read(torch.from_numpy(ct).to(device), o, centre))
                cubes += 1
                for key in np.ndindex(wide, wide, wide):
                    c = (k + first + key[0], j + first + key[1], i + first + key[2])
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
        written += flush([c for c in acc if c[0] <= k + first])          # no later cube reaches these
    return cubes, written + flush(list(acc))


def main(argv=None):
    """cropink-volume --scroll PHerc1447 --z 13920 14304 --out ink.zarr"""
    import argparse

    from .catalog import add_arguments, resolve
    from .cli import sheet_model
    from .readers import NineMicron
    from .scan import Scan, centre_line
    ap = argparse.ArgumentParser(description="3D ink for a whole scroll or a range of slices.")
    add_arguments(ap, "grain")
    ap.add_argument("--z", nargs=2, type=int, metavar=("FROM", "TO"), help="range of slices, widened to whole chunks; the whole scan when left out")
    ap.add_argument("--top-third", action="store_true", help="the highest third of the slices, where the 3D Ink Detection Prize is judged")
    ap.add_argument("--part", default="1/1", help="share the work: 2/4 is the second of four machines")
    ap.add_argument("--across", type=int, default=12, help="size of a block in chunks; smaller needs less memory and is slower")
    ap.add_argument("--fast", action="store_true", help="two views instead of four, or one pass instead of three with --method sheets")
    ap.add_argument("--um", type=float, help="voxel size, when the scan is given by hand (8.64 if left out)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True, help="folder of the output zarr")
    a = ap.parse_args(argv)
    found = resolve(ap, a)
    um = a.um or found or 8.64
    if not 8. < um < 10.:
        ap.error("made for scans of 8.6 to 9.4 microns")
    scan = Scan(a.volume)
    depth, C = int(scan.shape[0]), 128 if a.method == "grain" else 96
    z = (int(np.ceil(2 * depth / 3)), depth) if a.top_third else tuple(a.z or (0, depth))
    layers = (max(0, z[0] // C), int(np.ceil(min(z[1], depth) / C)))
    if layers[0] >= layers[1]:
        ap.error("the range of slices is empty")
    part, parts = map(int, a.part.split("/"))
    create(a.out, scan.shape, dict(voxel_um=um, scan=str(a.volume), centre=str(a.centre), readers=[Path(str(r)).name for r in a.reader],
                                   method=a.method, fast=a.fast), C)
    readers, line = [NineMicron(r, a.device, tta=not a.fast) for r in a.reader], centre_line(a.centre)
    method = by_grain(readers, 2 if a.fast else 4) if a.method == "grain" else by_sheets(sheet_model(a.sheets, a.device), readers)
    done = Path(a.out) / "done"
    done.mkdir(exist_ok=True)
    todo = blocks(scan.shape, a.across, C)[part - 1::parts]
    t0 = time.time()
    for n, b in enumerate(todo):
        mark = done / f"{layers[0]}-{layers[1]}-{b[0]}-{b[1]}-{a.across}"
        if mark.exists():
            continue
        cubes, written = run_block(scan, line, b, layers, a.across, method, a.out, a.device)
        mark.write_text(json.dumps(dict(cubes=cubes, chunks=written)))
        print(f"block {n + 1}/{len(todo)}: {cubes} cubes, {written} chunks, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
