import argparse
import json

from cropink import catalog


def test_scroll_by_name(monkeypatch, tmp_path):
    """The preferred centre line wins, and the voxel size is read from the scan's name."""
    row = dict(scroll="PHerc1", volume="20250521-8.640um-1.2m-116keV-masked.zarr")
    table = "\n".join(json.dumps(dict(row, source=s, file=f"lines/{s}.json")) for s in ("finder", "bucket", "unknown"))
    monkeypatch.setattr(catalog, "fetch", lambda url: table.encode())
    monkeypatch.setenv("CROPINK_HOME", str(tmp_path))
    for name in catalog.WEIGHTS:
        (tmp_path / name).write_bytes(b"x")
    ap = argparse.ArgumentParser()
    catalog.add_arguments(ap)
    a = ap.parse_args(["--scroll", "PHerc1"])
    assert catalog.resolve(ap, a) == 8.64
    assert a.volume.endswith("PHerc1/volumes/" + row["volume"]) and a.centre.endswith("lines/bucket.json")
    assert a.sheets.name == "winding_surface_model_v3.pt" and [r.name for r in a.reader] == ["argus-v3.pth"]
