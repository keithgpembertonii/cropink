"""cropink --scroll PHerc1447 --box z0 z1 y0 y1 x0 x1 --out ink.npy"""
import argparse
import json

import numpy as np
import torch

from .catalog import add_arguments, resolve
from .readers import NineMicron
from .scan import Scan, centre_line
from .volume import by_grain, by_sheets, read_box


def sheet_model(path, device):
    """The organisers' winding_surface_model_v3 (loader from vesuvius-windsync)."""
    from vesuvius_windsync.wsm_bridge import load_wsm_v3
    net, _ = load_wsm_v3(path, device=device)

    @torch.no_grad()
    def run(ct):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
            o = net(ct[None])
        return o["phi_192"].float().reshape(ct.shape), o["band_p"].float().reshape(ct.shape)
    return run


def main(argv=None):
    ap = argparse.ArgumentParser(description="Ink from raw scan crops, with no traced surface.")
    add_arguments(ap, "grain")
    ap.add_argument("--box", required=True, type=int, nargs=6, metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"))
    ap.add_argument("--fast", action="store_true", help="two views instead of four, or one pass instead of three with --method sheets")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True, help=".npy; the box is written beside it as .json")
    a = ap.parse_args(argv)
    resolve(ap, a)
    z0, z1, y0, y1, x0, x1 = a.box
    if not (z0 < z1 and y0 < y1 and x0 < x1):
        ap.error("each box range must run from low to high")
    readers = [NineMicron(r, a.device, tta=not a.fast) for r in a.reader]
    method = by_grain(readers, 2 if a.fast else 4) if a.method == "grain" else by_sheets(sheet_model(a.sheets, a.device), readers)
    ink = read_box(Scan(a.volume), centre_line(a.centre), (z0, y0, x0), (z1, y1, x1), method, a.device)
    np.save(a.out, ink)
    with open(a.out.removesuffix(".npy") + ".json", "w") as f:
        json.dump(dict(volume=a.volume, origin_zyx=[z0, y0, x0], shape=list(ink.shape), method=a.method, readers=[str(r) for r in a.reader]), f, indent=1)
    print("wrote", a.out, ink.shape, "voxels with ink over one half:", int((ink > 127).sum()))


if __name__ == "__main__":
    main()
