"""Surface ink readers behind one call: read(planes) -> ink probability per tile pixel.

`planes(o)` returns the grey values of every tile at o voxels outward of its sheet, shape (N, H, W). `mask` marks usable
pixels. Tiles arrive mirrored with respect to the published canvases, so every reader flips the columns first."""
import torch
import torch.nn.functional as F

UPRIGHT, TURNED, MIRRORED = (lambda t: t.flip(-1)), (lambda t: t.flip(-2)), (lambda t: t)


def robust(x, mask):
    """Each tile: clip to its 1st and 99th percentiles, subtract the median, divide by 1.4826 MAD."""
    out = torch.zeros_like(x)
    for i in range(len(x)):
        v = x[i][:, mask[i]].flatten()
        if v.numel() < 1000:
            continue
        w = v[:: max(1, v.numel() // 200000)].float()
        lo, hi = torch.quantile(w, torch.tensor([.01, .99], device=w.device))
        w = w.clamp(lo, hi)
        med = w.median()
        s = 1.4826 * (w - med).abs().median()
        s = s if s > 1e-3 else w.std() + 1e-3
        out[i] = (x[i].clamp(lo, hi) - med) / s * mask[i]
    return out


class NineMicron:
    """The organisers' ink_9um network and its fine-tunes in the same layout: reader-v3, argus-v3."""
    tile, passes = 192, [(0., UPRIGHT), (-2., TURNED), (2., MIRRORED)]

    def __init__(self, path, device, tta=True):
        from vesuvius.ink_detection.config import InkConfig
        from vesuvius.ink_detection.models.checkpoint import select_inference_weights
        from vesuvius.ink_detection.models.model import make_model
        d = torch.load(path, map_location="cpu", weights_only=False)
        net = make_model(InkConfig.from_mapping(d["config"]))
        _, w = select_inference_weights(d, source=str(path))
        net.load_state_dict({k.removeprefix("module.").removeprefix("_orig_mod."): v for k, v in w.items()}, strict=True)
        self.net, self.dev = net.to(device).eval(), torch.device(device)
        self.use = self.passes if tta else self.passes[:1]

    @torch.no_grad()
    def tiles(self, x):
        """Ink probability (N, H, W) of tiles that are already scaled, (N, 17, H, W)."""
        with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.dev.type == "cuda"):
            o = self.net(x[:, None])["ink"]
        o = torch.sigmoid((o[0] if isinstance(o, (list, tuple)) else o).float())
        return (F.interpolate(o, x.shape[-2:], mode="bilinear") if o.shape[-2:] != x.shape[-2:] else o)[:, 0]

    @torch.no_grad()
    def __call__(self, planes, mask):
        total = 0.
        for shift, turn in self.use:
            x = turn(robust(torch.stack([planes(-(l + shift)) for l in range(-8, 9)], 1), mask))
            r = []
            for b in x.split(12):
                with torch.autocast(self.dev.type, dtype=torch.float16, enabled=self.dev.type == "cuda"):
                    o = self.net(b[:, None])["ink"]
                o = torch.sigmoid((o[0] if isinstance(o, (list, tuple)) else o).float())
                r.append(F.interpolate(o, b.shape[-2:], mode="bilinear") if o.shape[-2:] != b.shape[-2:] else o)
            total = total + turn(torch.cat(r)[:, 0]) / len(self.use)
        return total


def blend(maps):
    """Mean of the readers' log odds."""
    p = torch.stack(maps).clamp(1e-4, 1 - 1e-4)
    return torch.sigmoid(torch.log(p / (1 - p)).mean(0))
