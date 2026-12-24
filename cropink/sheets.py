"""Sheets inside one 192 cube of raw scan. Nothing from outside the cube is used except the scroll's centre line.

The sheet model gives a phase whose whole numbers are the sheets. Each sheet is followed as a height map over a flat
tile, so that a surface ink reader can be shown the layers just above and below it."""
import math
import numpy as np
import torch
import torch.nn.functional as F
S = 192; CORE0, CORE1 = 48, 144; STRIDE = CORE1 - CORE0; T = 64

def gkern(n=T):
    x = np.linspace(-1, 1, n + 1); c = 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2))); k = np.diff(c); k = np.outer(k, k); return (k / k.max()).astype(np.float32)

def samp(v, p):
    """v (C,S,S,S), p (...,3) zyx in crop voxels -> (...,C) trilinear, border clamped"""
    s = p.shape[:-1]; g = (p.reshape(1, 1, 1, -1, 3).flip(-1) * 2 / (S - 1)) - 1
    return F.grid_sample(v[None], g, mode='bilinear', padding_mode='border', align_corners=True)[0, :, 0, 0].T.reshape(*s, v.shape[0])

def blur2(h, m, sig=2.0):
    r = int(3 * sig); x = torch.arange(-r, r + 1, device=h.device, dtype=h.dtype); k = torch.exp(-x * x / (2 * sig * sig)); k /= k.sum()
    def c(a): return F.conv2d(F.conv2d(F.pad(a[:, None], (r, r, r, r), mode='replicate'), k[None, None, :, None]), k[None, None, None, :])[:, 0]
    return c(h * m) / c(m).clamp_min(1e-4)

@torch.no_grad()
def crop_sheets(ct, phi, band, origin, umb, near=None, spacing=24, max_seeds=400, T=64, keep_min=0.85, hmax=40):
    """ct, phi, band (S,S,S) tensors; origin zyx; umb(z)->(y,x). near(points zyx abs)->bool only limits compute.
    returns dict(P surface points (N,T,T,3) crop zyx, Nrm outward normals, ok (N,T,T), seeds)"""
    dev = ct.device
    ph = F.avg_pool3d(F.pad(phi[None, None], (1,) * 6, mode='replicate'), 3, 1)[0, 0]
    g = torch.stack(torch.gradient(ph)); g = F.avg_pool3d(F.pad(g[None], (2,) * 6, mode='replicate'), 5, 1)[0]
    uy, ux = umb(origin[0] + S / 2); ax = torch.arange(S, device=dev, dtype=torch.float32)
    ry = (ax + origin[1] - uy)[None, :, None]; rx = (ax + origin[2] - ux)[None, None, :]; rn = torch.sqrt(ry ** 2 + rx ** 2) + 1e-6
    b = band * (ct > 0)
    sgn = torch.sign((b * (g[1] * ry + g[2] * rx) / rn).sum()); sgn = sgn if sgn != 0 else sgn + 1
    ph = ph * sgn; g = g * sgn
    c = slice(CORE0, CORE1); pc = ph[c, c, c]
    sel = (b[c, c, c] > 0.5) & ((pc - pc.round()).abs() < 0.08)
    q = sel.nonzero()
    if len(q) == 0: return None
    k = pc.round()[sel].long(); q = q + CORE0
    cell = q // spacing; d = ((q % spacing) - spacing / 2).float().norm(dim=1)
    key = (k - k.min()) * 4096 + cell[:, 0] * 256 + cell[:, 1] * 16 + cell[:, 2]
    o = torch.argsort(d, stable=True); o = o[torch.argsort(key[o], stable=True)]; kk = key[o]
    first = torch.ones_like(kk, dtype=torch.bool); first[1:] = kk[1:] != kk[:-1]; o = o[first]
    s = q[o].float(); k = k[o].float()
    if near is not None:
        m = torch.from_numpy(near(s.cpu().numpy() + np.asarray(origin))).to(dev); s, k = s[m], k[m]
    if len(s) == 0: return None
    s, k = s[:max_seeds], k[:max_seeds]
    n = samp(g, s); n = n / (n.norm(dim=1, keepdim=True) + 1e-9)
    z = torch.zeros_like(n); z[:, 0] = 1; alt = n[:, 0].abs() > 0.9; z[alt] = torch.tensor([0., 0., 1.], device=dev)
    v = z - (z * n).sum(1, keepdim=True) * n; v = v / v.norm(dim=1, keepdim=True); u = torch.cross(v, n, dim=1)
    a = torch.arange(T, device=dev, dtype=torch.float32) - (T - 1) / 2
    B, A = torch.meshgrid(a, a, indexing='ij')
    base = s[:, None, None] + B[None, ..., None] * v[:, None, None] + A[None, ..., None] * u[:, None, None]
    h = torch.zeros(len(s), T, T, device=dev); N = n[:, None, None]; K = k[:, None, None]
    for it in range(24):
        p = base + h[..., None] * N; f = samp(ph[None], p)[..., 0] - K; sl = (samp(g, p) * N).sum(-1).clamp_min(0.015)
        h = (h - (f / sl).clamp(-3, 3)).clamp(-hmax, hmax)
        if it in (8, 14): h = blur2(h, torch.ones_like(h), 1.5)
    p = base + h[..., None] * N; f = samp(ph[None], p)[..., 0] - K
    ok = (f.abs() < 0.12) & (p > 1).all(-1) & (p < S - 2).all(-1)
    keep = ok.float().mean((1, 2)) > keep_min
    if not keep.any(): return None
    base, h, ok, N, s, k = base[keep], h[keep], ok[keep], N[keep], s[keep], k[keep]
    hs = blur2(h, ok.float() + 1e-3, 1.5); p = base + hs[..., None] * N
    hn = blur2(h, ok.float() + 1e-3, 4.0); pn = base + hn[..., None] * N
    dv = torch.gradient(pn, dim=1)[0]; du = torch.gradient(pn, dim=2)[0]; nr = torch.cross(dv, du, dim=-1); nr = nr / (nr.norm(dim=-1, keepdim=True) + 1e-9)
    nr = nr * torch.sign((nr * N).sum(-1, keepdim=True))
    return dict(P=p, N=nr, ok=ok & (p > 1).all(-1) & (p < S - 2).all(-1), seed=s, k=k)

@torch.no_grad()
def tiles(ct, sh, off, flip):
    """24 layers, 1 voxel apart, centred off voxels outward of the sheet; flip puts them in the ink model's depth order"""
    o = torch.arange(24, device=ct.device, dtype=torch.float32) - 11.5 + off
    x = samp(ct[None].float(), sh['P'][:, None] + o[None, :, None, None, None] * sh['N'][:, None])[..., 0]
    x = x.round().clamp(0, 200); cov = (x.amax(1) > 0).float().mean((1, 2)) > 0.95
    return (x.flip(1) if flip else x) / 255., cov
