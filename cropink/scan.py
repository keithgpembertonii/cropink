"""Reads boxes of a zarr scan, over http or from disk, holding only the chunks in use. Also reads centre line files.

Two layouts: the plain zarr v2 of the first scans, and the sharded zarr v3 with vc-delta3d of the reconstructions of December 2026."""
import gzip
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def fetch(url, tries=6, span=None):
    """The bytes at a url or path; None when the object does not exist (an empty chunk). span: (first, last) byte, or -n for the last n."""
    if "://" not in str(url):
        p = Path(url)
        if not p.exists():
            return None
        if span is None:
            return p.read_bytes()
        with open(p, "rb") as f:
            if isinstance(span, int):
                f.seek(span, 2)
                return f.read()
            f.seek(span[0])
            return f.read(span[1] - span[0] + 1)
    head = {} if span is None else {"Range": f"bytes={span}" if isinstance(span, int) else f"bytes={span[0]}-{span[1]}"}
    for t in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=120).read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            time.sleep(1 + t)
        except Exception:
            time.sleep(1 + t)
    raise RuntimeError(f"download failed: {url}")



def settings(raw):
    """A json file of the bucket, which may be stored gzipped."""
    return json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)


class Scan:
    def __init__(self, root, level=0):
        self.root = f"{str(root).rstrip('/')}/{level}/"
        self.shard = None
        raw = fetch(self.root + ".zarray")
        if raw is None:
            return self._open_v3()
        meta = settings(raw)
        if len(set(meta["chunks"])) != 1 or np.dtype(meta["dtype"]) != np.uint8:
            raise ValueError("expected a uint8 zarr (v2) with cubic chunks")
        self.chunk, self.shape = meta["chunks"][0], np.array(meta["shape"])
        self.sep = meta.get("dimension_separator", ".")
        self.codec = None
        if meta.get("compressor"):
            import numcodecs
            self.codec = numcodecs.get_codec(meta["compressor"])
        self.held = {}

    def _open_v3(self):
        raw = fetch(self.root + "zarr.json")
        if raw is None:
            raise FileNotFoundError(f"no .zarray or zarr.json under {self.root}")
        m = settings(raw)
        c = m["codecs"][0]
        inner = c.get("configuration", {})
        if (m["data_type"], len(m["codecs"]), c["name"], [q["name"] for q in inner.get("codecs", [])], [q["name"] for q in inner.get("index_codecs", [])],
                inner.get("index_location", "end"), m["chunk_key_encoding"]["name"], int(m.get("fill_value") or 0)) != (
                "uint8", 1, "sharding_indexed", ["bytes", "vc-delta3d"], ["bytes", "crc32c"], "end", "default", 0):
            raise ValueError("expected a uint8 zarr v3 in shards of vc-delta3d chunks")
        big, small = m["chunk_grid"]["configuration"]["chunk_shape"], inner["chunk_shape"]
        if len(set(small)) != 1 or any(a % b for a, b in zip(big, small)):
            raise ValueError("expected cubic chunks that fill their shard")
        import vc_delta3d
        self.unpack = vc_delta3d.decompress
        self.chunk, self.shape = small[0], np.array(m["shape"])
        self.sep = m["chunk_key_encoding"].get("configuration", {}).get("separator", "/")
        self.shard, self.held, self.tables = [a // small[0] for a in big], {}, {}

    def _table(self, shard):
        """Where each chunk of a shard lies: (n, 2) offsets and lengths, or None when the shard does not exist."""
        n = int(np.prod(self.shard)) * 16
        url = self.root + "c/" + self.sep.join(map(str, shard))
        b = fetch(url, span=-(n + 4))
        if b is not None and len(b) != n + 4:
            raise RuntimeError(f"short index in {url}")
        self.tables[shard] = None if b is None else np.frombuffer(b[:n], "<u8").reshape(-1, 2)

    def _load_v3(self, keys, ex):
        n = self.shard
        home = {k: tuple(a // b for a, b in zip(k, n)) for k in keys}
        list(ex.map(self._table, sorted({s for s in home.values() if s not in self.tables})))
        runs, places = [], []
        for k in keys:
            t, r = self.tables[home[k]], [a % b for a, b in zip(k, n)]
            at = None if t is None else t[(r[0] * n[1] + r[1]) * n[2] + r[2]]
            if at is None or at[0] == 2 ** 64 - 1:
                self.held[k] = None
            else:
                places.append((home[k], int(at[0]), int(at[1]), k))
        for s, a, size, k in sorted(places):                                 # neighbours in the file are fetched together
            if runs and runs[-1][0] == s and 0 <= a - runs[-1][2] < 65536:
                runs[-1][2] = a + size
                runs[-1][3].append((a, size, k))
            else:
                runs.append([s, a, a + size, [(a, size, k)]])

        def get(run):
            s, first, end, members = run
            b = fetch(self.root + "c/" + self.sep.join(map(str, s)), span=(first, end - 1))
            if b is None or len(b) != end - first:
                raise RuntimeError(f"short read in shard {s}")
            for a, size, k in members:
                self.held[k] = np.frombuffer(self.unpack(b[a - first:a - first + size], self.chunk ** 3), np.uint8).reshape((self.chunk,) * 3)
        list(ex.map(get, runs))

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
            new = [k for k in keys if k not in self.held]
            list(ex.map(self._load, new)) if self.shard is None else self._load_v3(new, ex)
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
