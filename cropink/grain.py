"""Ink from one cube of raw scan without any sheet model.

The stack of surfaces is Yupeng Tang's method (https://github.com/yupengtang/vesuvius-3d-ink, MIT, see LICENSE.tang): the structure tensor
gives the grain of the papyrus, a stack of height fields follows it through the cube, a surface reader sees 17 layers around each, and the
answers go back to the voxels in between. `normals`, `frame`, `heights` and `scale` are adapted from his ink3d_lift.py with his fixed settings.

Ours: every tile is read four ways (as is, turned, mirrored, both) and averaged, and the normals come from a closed form, because the
batched solver in PyTorch 2.11 asks a graphics card for 66 GB at this size."""
import math

import torch
import torch.nn.functional as F

S, STRIDE, CORE0 = 256, 128, 0                             # cube, distance between cubes, where the grid of cubes starts
STEP, GRID, LAYERS, SMAX, ANCHOR, BEND, SMOOTH, ROUNDS, CG = 4, 8, 17, 96., .03, .05, 4., 8, 30
VIEWS = ((), (2, 3), (3,), (2,))                           # as is, turned, mirrored, both


def blur(v, s):
    """Gaussian blur of (N, 1, D, H, W)."""
    r = max(1, int(3 * s + .5))
    k = torch.exp(-.5 * (torch.arange(-r, r + 1, device=v.device).float() / s) ** 2)
    k = k / k.sum()
    for ax in (2, 3, 4):
        shape, pad = [1] * 5, [0] * 6
        shape[ax] = len(k)
        pad[2 * (4 - ax)] = pad[2 * (4 - ax) + 1] = r
        v = F.conv3d(F.pad(v, pad, mode="replicate"), k.view(shape))
    return v


def tensor_field(x):
    """Structure tensor on cells of 4 voxels, (d, h, w, 3, 3) in zyx. Edges of the masked scan are left out."""
    v = F.avg_pool3d(blur(x[None, None], 1.), 2)
    inside = (F.avg_pool3d((x[None, None] > 0).float(), 2) > .99).float()
    inside = -F.max_pool3d(-inside, 5, 1, 2)
    g = []
    for ax in (2, 3, 4):
        pad = [0] * 6
        pad[2 * (4 - ax)] = pad[2 * (4 - ax) + 1] = 1
        p = F.pad(v, pad, mode="replicate")
        n = p.shape[ax]
        g.append((p.narrow(ax, 2, n - 2) - p.narrow(ax, 0, n - 2)) * inside)
    J = [blur(F.avg_pool3d(g[a] * g[b], 2), 1.)[0, 0] for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]
    return torch.stack([torch.stack([J[0], J[3], J[4]], -1), torch.stack([J[3], J[1], J[5]], -1), torch.stack([J[4], J[5], J[2]], -1)], -2)


def top(M):
    """The two largest eigenvalues and the first eigenvector of symmetric 3 x 3 matrices, in closed form."""
    M = M.double()
    I = torch.eye(3, device=M.device, dtype=M.dtype)
    q = M.diagonal(dim1=-2, dim2=-1).mean(-1)
    K = M - q[..., None, None] * I
    p = (K.square().sum((-2, -1)) / 6).sqrt().clamp_min(1e-12)
    a = torch.acos((torch.linalg.det(K / p[..., None, None]) / 2).clamp(-1, 1)) / 3
    e1, e3 = q + 2 * p * a.cos(), q + 2 * p * (a + 2 * math.pi / 3).cos()
    e2 = 3 * q - e1 - e3
    R = (M - e2[..., None, None] * I) @ (M - e3[..., None, None] * I)
    j = R.square().sum(-2).argmax(-1)
    v = R.gather(-1, j[..., None, None].expand(*j.shape, 3, 1))[..., 0]
    return e1.float(), e2.float(), (v / v.norm(dim=-1, keepdim=True).clamp_min(1e-30)).float()


def normals(x):
    """Sheet normals (3, d, h, w) in zyx and how sure they are (d, h, w)."""
    M = tensor_field(x)
    tr = M.diagonal(dim1=-2, dim2=-1).sum(-1)
    e1, e2, n = top(M / (tr[..., None, None] + 1e-6))
    use = tr > .02 * tr[tr > 0].median() if (tr > 0).any() else tr > 0
    return n.permute(3, 0, 1, 2), (e1 - e2) * use


def frame(n, conf, outward):
    """Axes of the tiles: w points away from the centre line, v runs down the scroll, u is the reading direction seen from inside."""
    o = torch.as_tensor(outward, dtype=torch.float32, device=n.device)
    w = torch.linalg.eigh(torch.einsum("azyx,bzyx,zyx->ab", n, n, conf).double().cpu())[1][:, 2].float().to(n.device)
    w = w if (w @ o) >= 0 else -w
    z = torch.tensor([1., 0, 0], device=n.device)
    v = -(z - (z @ w) * w)
    v = v / v.norm().clamp_min(1e-6)
    u = -torch.linalg.cross(w, -v)
    return u / u.norm().clamp_min(1e-6), v, w


def heights(n, conf, u, v, w):
    """Height fields (N, G, G) along w, one every STEP voxels, each following the grain it starts on. They may touch and never cross."""
    dev, G = n.device, S // GRID
    a = (torch.arange(G, device=dev) + .5) * GRID - S / 2
    s = torch.arange(-.5 * S * math.sqrt(3), .5 * S * math.sqrt(3), STEP, device=dev)
    s = s[(s.abs() <= (S / 2 - .5) * w.abs().sum()) & (s.abs() <= SMAX)]
    N = len(s)
    nw = torch.einsum("azyx,a->zyx", n, w)
    sign = torch.where(nw < 0, -1., 1.)
    nw = (nw * sign).clamp_min(.25)
    slope = torch.stack([-torch.einsum("azyx,a->zyx", n, u) * sign / nw, -torch.einsum("azyx,a->zyx", n, v) * sign / nw, torch.ones_like(nw)])
    field = blur((slope * conf)[:, None], SMOOTH / 4).transpose(0, 1)
    V, U = torch.meshgrid(a, a, indexing="ij")
    base = U[..., None] * u + V[..., None] * v
    h = s[:, None, None].expand(N, G, G).clone()
    anchor = ANCHOR * torch.exp(-(U ** 2 + V ** 2) / (2 * (2 * GRID) ** 2))
    for it in range(ROUNDS):
        q = (base[None] + h[..., None] * w) / (S / 2)
        f = F.grid_sample(field, q.flip(-1)[None], mode="bilinear", padding_mode="zeros", align_corners=False)[0]
        gu, gv, cw = f[0] / f[2].clamp_min(1e-4), f[1] / f[2].clamp_min(1e-4), f[2] + 1e-3
        wu, wv = .5 * (cw[:, :, 1:] + cw[:, :, :-1]), .5 * (cw[:, 1:] + cw[:, :-1])
        tu, tv = wu * .5 * (gu[:, :, 1:] + gu[:, :, :-1]) * GRID, wv * .5 * (gv[:, 1:] + gv[:, :-1]) * GRID
        spread = lambda du, dv: -F.pad(du, (0, 1)) + F.pad(du, (1, 0)) - F.pad(dv, (0, 0, 0, 1)) + F.pad(dv, (0, 0, 1, 0))

        def A(t):
            o = anchor * t + spread(wu * (t[:, :, 1:] - t[:, :, :-1]), wv * (t[:, 1:] - t[:, :-1]))
            for d in (1, 2):                               # stays flat where the grain is unknown
                k = t.narrow(d, 2, G - 2) - 2 * t.narrow(d, 1, G - 2) + t.narrow(d, 0, G - 2)
                for off, m in ((0, 1.), (1, -2.), (2, 1.)):
                    pad = [0, 0, 0, 0]
                    pad[2 * (2 - d)], pad[2 * (2 - d) + 1] = off, 2 - off
                    o = o + BEND * m * F.pad(k, pad)
            return o
        x = h.clone()
        r = anchor * s[:, None, None] + spread(tu, tv) - A(x)
        p, rs = r.clone(), (r * r).sum((1, 2), keepdim=True)
        for _ in range(CG):                                # conjugate gradients, one system per surface
            Ap = A(p)
            al = rs / (p * Ap).sum((1, 2), keepdim=True).clamp_min(1e-12)
            x, r = x + al * p, r - al * Ap
            rn = (r * r).sum((1, 2), keepdim=True)
            p, rs = r + rn / rs.clamp_min(1e-12) * p, rn
        h = .3 * h + .7 * x if it < ROUNDS - 1 else x
    return s, torch.cummax(h, 0)[0] + 1e-3 * torch.arange(N, device=dev)[:, None, None]


def scale(x, ok, bins=2048):
    """Each tile: clip to its 1st and 99th percentiles, subtract the median, divide by 1.4826 MAD, all from one histogram."""
    N, step, dev = len(x), 256 / bins, x.device
    i = (x / step).long().clamp(0, bins - 1) + bins * torch.arange(N, device=dev).view(-1, 1, 1, 1)
    h = torch.bincount(i.flatten()[ok.flatten()], minlength=N * bins).view(N, bins).double()
    n, c = h.sum(1, keepdim=True), h.cumsum(1)

    def quantile(f):
        j = torch.searchsorted(c, f * n).clamp(max=bins - 1)
        before = c.gather(1, j) - h.gather(1, j)
        return (j + ((f * n - before) / h.gather(1, j).clamp_min(1)).clamp(0, 1)) * step
    lo, hi, med = quantile(.01), quantile(.99), quantile(.5)
    d = (((torch.arange(bins, device=dev) + .5) * step)[None] - med).abs()
    o = d.argsort(1)
    j = torch.searchsorted(h.gather(1, o).cumsum(1), .5 * n).clamp(max=bins - 1)
    mad = 1.4826 * d.gather(1, o).gather(1, j)
    lo, hi, med, mad = (t.float().view(N, 1, 1, 1) for t in (lo, hi, med, mad))
    return torch.where(ok, (x.clamp(lo, hi) - med) / mad.clamp_min(1e-3), torch.zeros_like(x)) * (n.view(N, 1, 1, 1) >= 2000)


def window(dev):
    g = torch.exp(-.5 * ((torch.arange(S, device=dev) - (S - 1) / 2) / (.1875 * S)) ** 2)
    return (g[:, None, None] * g[None, :, None] * g[None, None]).clamp_min(1e-3)


@torch.no_grad()
def read_crop(cube, origin, centre, readers, views=4, batch=12):
    """One 256 cube (uint8 tensor) -> (ink sum, weight), each (256, 256, 256). Uses this cube and the side the centre line lies on only."""
    dev, half, x = cube.device, S / 2 - .5, cube.float()
    if not (x > 0).any():
        return torch.zeros_like(x), torch.zeros_like(x)
    c = torch.as_tensor(centre(origin[0] + S / 2)).float().flatten()
    out = torch.tensor([0., float(origin[1]) + S / 2 - float(c[0]), float(origin[2]) + S / 2 - float(c[1])])
    out = out / out.norm() if out.norm() > 1 else torch.tensor([0., 0., 1.])
    n, conf = normals(x)
    u, v, w = frame(n, conf, out)
    s, h = heights(n, conf, u, v, w)
    H = F.interpolate(h[:, None], size=(S, S), mode="bilinear", align_corners=False)[:, 0]
    a = torch.arange(S, device=dev) + .5 - S / 2
    V, U = torch.meshgrid(a, a, indexing="ij")
    base = U[..., None] * u + V[..., None] * v
    gu, gv = torch.gradient(H, dim=2)[0], torch.gradient(H, dim=1)[0]
    normal = (w - gu[..., None] * u - gv[..., None] * v) / torch.sqrt(1 + gu ** 2 + gv ** 2)[..., None]
    depth = LAYERS // 2 - torch.arange(LAYERS, device=dev)  # the readers want the far side of the sheet first
    ink, seen = torch.zeros_like(H), torch.zeros_like(H)
    for i in range(0, len(s), batch):
        P = base[None] + H[i:i + batch][..., None] * w
        B = len(P)
        q = P[:, None] + depth.view(1, -1, 1, 1, 1) * normal[i:i + B][:, None]
        t = F.grid_sample(x[None, None], (q / (S / 2)).flip(-1).view(1, B * LAYERS, S, S, 3), mode="bilinear", padding_mode="border", align_corners=False)
        t = t.view(B, LAYERS, S, S)
        ok = (q.abs() <= half).all(-1) & (t > 0)
        if ok.float().mean((1, 2, 3)).max() <= .02:
            continue
        t, good = scale(t, ok), (ok.float().mean(1) > .5).float()
        p = 0.
        for turn in VIEWS[:views]:
            y = torch.flip(t, turn) if turn else t
            y = torch.stack([r.tiles(y) for r in readers]).mean(0)
            p = p + (torch.flip(y, [d - 1 for d in turn]) if turn else y) / views
        ink[i:i + B], seen[i:i + B] = p * good, good
    # back to voxels: along w, linear between neighbouring surfaces, on a grid of whole voxels, then turned into the axes of the scan
    k = torch.arange(math.floor(float(s[0])) - 2, math.ceil(float(s[-1])) + 3, device=dev).float()
    Hc = H.permute(1, 2, 0).reshape(-1, len(s)).contiguous()
    W = k[None].expand(len(Hc), -1).contiguous()
    j = torch.searchsorted(Hc, W).clamp(1, len(s) - 1)
    h0, h1 = Hc.gather(1, j - 1), Hc.gather(1, j)
    f = ((W - h0) / (h1 - h0).clamp_min(1e-3)).clamp(0, 1)
    inside = ((W >= Hc[:, :1]) & (W <= Hc[:, -1:])).float()
    along = lambda m: (lambda m: (m.gather(1, j - 1) * (1 - f) + m.gather(1, j) * f) * inside)(m.permute(1, 2, 0).reshape(-1, len(s)))
    R = torch.stack([along(ink), along(seen)]).reshape(2, S * S, len(k)).transpose(1, 2).reshape(1, 2, len(k), S, S)
    del W, j, h0, h1, f, inside, Hc
    g = torch.arange(S, device=dev) - half
    num, den = torch.zeros_like(x), torch.zeros_like(x)
    for z in range(0, S, 32):                              # in slabs, to keep memory low
        Q = torch.stack(torch.meshgrid(g[z:z + 32], g, g, indexing="ij"), -1)
        at = torch.stack([(Q @ u) / (S / 2), (Q @ v) / (S / 2), 2 * (Q @ w - k[0] + .5) / len(k) - 1], -1)[None]
        num[z:z + 32], den[z:z + 32] = F.grid_sample(R, at, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
    win = window(dev)
    return num * win * (x > 0), den * win
