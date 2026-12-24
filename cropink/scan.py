"""Reads boxes of a zarr scan, over http or from disk, holding only the chunks in use. Also reads centre line files."""
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def fetch(url, tries=6):
    """The bytes at a url or path; None when the object does not exist (an empty chunk)."""
    if "://" not in str(url):
        p = Path(url)
        return p.read_bytes() if p.exists() else None
    for t in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=120).read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            time.sleep(1 + t)
        except Exception:
            time.sleep(1 + t)
    raise RuntimeError(f"download failed: {url}")


class Scan:
    def __init__(self, root, level=0):
        self.root = f"{str(root).rstrip('/')}/{level}/"
        raw = fetch(self.root + ".zarray")
        if raw is None:
            raise FileNotFoundError(f"no .zarray under {self.root}")
        meta = json.loads(raw)
        if len(set(meta["chunks"])) != 1 or np.dtype(meta["dtype"]) != np.uint8:
            raise ValueError("expected a uint8 zarr (v2) with cubic chunks")
        self.chunk, self.shape = meta["chunks"][0], np.array(meta["shape"])
        self.sep = meta.get("dimension_separator", ".")
        self.codec = None
        if meta.get("compressor"):
            import numcodecs
            self.codec = numcodecs.get_codec(meta["compressor"])
        self.held = {}

    def _load(self, key):
        b = fetch(self.root + self.sep.join(map(str, key)))
        self.held[key] = None if b is None else np.frombuffer(
            self.codec.decode(b) if self.codec else b, np.uint8).reshape((self.chunk,) * 3)

    def box(self, lo, hi, keep_from_z=None):
        """uint8 array for lo <= zyx < hi; zero outside the scan. Chunks wholly below keep_from_z are dropped."""
        lo, hi, c = np.asarray(lo), np.asarray(hi), self.chunk
        out = np.zeros(hi - lo, np.uint8)
        a, b = np.maximum(lo, 0), np.minimum(hi, self.shape)
        if (a >= b).any():
            return out
        r = [range(a[i] // c, (b[i] - 1) // c + 1) for i in range(3)]
        keys = [(z, y, x) for z in r[0] for y in r[1] for x in r[2]]
        with ThreadPoolExecutor(32) as ex:
            list(ex.map(self._load, [k for k in keys if k not in self.held]))
        for k in keys:
            v = self.held[k]
            if v is None:
                continue
            o = np.array(k) * c
            p, q = np.maximum(a, o), np.minimum(b, o + c)
            out[tuple(slice(*t) for t in zip(p - lo, q - lo))] = v[tuple(slice(*t) for t in zip(p - o, q - o))]
        if keep_from_z is not None:
            self.held = {k: v for k, v in self.held.items() if (k[0] + 1) * c > keep_from_z}
        return out


def centre_line(source):
    """f(z) -> (y, x) from a centre line file: {"control_points": [{z, y, x}]} or {"points_zyx": [[z, y, x]]}."""
    d = json.loads(fetch(source))
    p = [(q["z"], q["y"], q["x"]) for q in d["control_points"]] if "control_points" in d else d["points_zyx"]
    p = np.array(sorted(map(tuple, p)), float)

    def f(z):
        z = np.asarray(z, float)
        return np.stack([np.interp(z, p[:, 0], p[:, 1]), np.interp(z, p[:, 0], p[:, 2])], -1)
    return f
