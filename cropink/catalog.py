"""Finds a scroll's scan and centre line by name, and downloads the two networks once."""
import json
import os
import urllib.request
from pathlib import Path

from .scan import fetch

SCANS = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
LINES = "https://huggingface.co/datasets/SharpMeow/vesuvius-center-lines/resolve/main/"
SOURCES = ["bucket", "drobkov", "finder", "tauil", "dopico", "finder-polished"]          # which centre line to prefer
WEIGHTS = {"winding_surface_model_v3.pt": "https://huggingface.co/scrollprize/winding_surface_model_v3/resolve/main/winding_surface_model_v3.pt",
           "argus-v3.pth": "https://huggingface.co/ruiconte/argus-v3/resolve/main/argus-v3.pth"}


def scrolls():
    """{name: (scan url, centre line url, voxel size in microns)} for every scroll with a published centre line."""
    best = {}
    for row in fetch(LINES + "tables/lines.jsonl").decode().splitlines():
        d = json.loads(row)
        if d["source"] in SOURCES and (d["scroll"] not in best or SOURCES.index(d["source"]) < SOURCES.index(best[d["scroll"]]["source"])):
            best[d["scroll"]] = d
    return {k: (f"{SCANS}{k}/volumes/{d['volume']}", LINES + d["file"], float(d["volume"].split("um")[0].split("-")[-1])) for k, d in best.items()}


def weights(name):
    """Path of a network's weights, downloaded on first use to $CROPINK_HOME or ~/.cache/cropink."""
    p = Path(os.environ.get("CROPINK_HOME", Path.home() / ".cache" / "cropink")) / name
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {name}")
        part = p.with_name(name + ".part")
        urllib.request.urlretrieve(WEIGHTS[name], part)
        part.replace(p)
    return p


def add_arguments(ap, method=None):
    """`method` is the default way to find the sheets, for the commands that offer a choice."""
    if method:
        ap.add_argument("--method", choices=["grain", "sheets"], default=method,
                        help="grain needs no sheet model; sheets uses the organisers' winding_surface_model_v3")
    ap.add_argument("--scroll", help="a scroll by name, such as PHerc1447: finds its scan and centre line")
    ap.add_argument("--volume", help="folder or url of an OME zarr scan at 8.6 to 9.4 microns, instead of --scroll")
    ap.add_argument("--centre", help="the scroll's centre line (umbilicus) json, instead of --scroll")
    ap.add_argument("--sheets", help="winding_surface_model_v3.pt; downloaded when left out")
    ap.add_argument("--reader", action="append", help="reader-v3.pth or argus-v3.pth; repeat to blend; argus v3 is downloaded when left out")


def resolve(ap, a):
    """Fills in what the user left out. Returns the voxel size, or None when the scan was given by hand."""
    um = None
    if a.scroll:
        found = scrolls()
        if a.scroll not in found:
            ap.error(f"no centre line for {a.scroll}; known: {', '.join(sorted(found))}")
        volume, centre, um = found[a.scroll]
        um = None if a.volume else um
        a.volume, a.centre = a.volume or volume, a.centre or centre
    if not (a.volume and a.centre):
        ap.error("give --scroll, or both --volume and --centre")
    if getattr(a, "method", "sheets") == "sheets":
        a.sheets = a.sheets or weights("winding_surface_model_v3.pt")
    a.reader = a.reader or [weights("argus-v3.pth")]
    return um
