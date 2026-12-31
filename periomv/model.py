"""Baselines: ground-plane fusion of 1..5 radiographs by nominal projection geometry."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .config import *
from .project import project_points
ZS = np.arange(-1.0, 13.0, 1.0)

LX, LY = GX // 2, GY // 2                                     # rays are fused on a 1 mm lattice, then upsampled to 0.5 mm
def grid(views):
    X = (np.arange(LX) + .5) * 2 * CELL; Y = (np.arange(LY) + .5) * 2 * CELL - NY * VOX / 2
    P = np.stack(np.meshgrid(X, Y, ZS + Z_CEJ, indexing="ij"), -1).reshape(-1, 3); g = []
    for v in views:
        q = project_points(P, *VIEWS[v]); g.append(np.stack([2 * q[:, 0] / DET_W - 1, 2 * q[:, 1] / DET_H - 1], -1).reshape(LX * LY, len(ZS), 2))
    return torch.tensor(np.stack(g), dtype=torch.float32)

def mixstyle(f, V, mode):
    """mode 'mix': MixStyle (random pairing, Beta weight).
    mode 'xview': cross-view mixing written from the public abstract/preview of SPUMix (dissimilar-style pairing,
    entropy-scaled strength). It is an independent approximation, NOT the authors' implementation."""
    if torch.rand(1) > .5: return f
    N = len(f); mu = f.mean((2, 3), keepdim=True); sd = f.std((2, 3), keepdim=True) + 1e-5; z = (f - mu) / sd
    lam = torch.distributions.Beta(.3, .3).sample((N, 1, 1, 1)).to(f.device)
    if mode == "mix": p = torch.randperm(N)
    else:
        with torch.no_grad():
            s = torch.cat([mu, sd], 1).flatten(1); s = (s - s.mean(0)) / (s.std(0) + 1e-5); p = torch.cdist(s, s)
            p = torch.multinomial(torch.softmax(p, 1), 1)[:, 0]
            q = torch.softmax(f, 1); u = -(q * q.clamp_min(1e-8).log()).sum(1, keepdim=True)
            u = torch.sigmoid((u - u.mean()) / (u.std() + 1e-5)); lam = 1 - (1 - lam) * u     # more uncertain -> stronger mixing
    mu, sd = mu.detach(), sd.detach()
    return z * (lam * sd + (1 - lam) * sd[p]) + lam * mu + (1 - lam) * mu[p]

def cb(a, b, s=1, d=1): return nn.Sequential(nn.Conv2d(a, b, 3, s, d, d, bias=False), nn.GroupNorm(4, b), nn.ReLU(True))
class Net(nn.Module):
    def __init__(s, views=(0, 1, 2, 3, 4), style=None, c=16):
        super().__init__(); s.views, s.style = list(views), style; s.register_buffer("g", grid(s.views))
        s.e1 = nn.Sequential(cb(1, c, 2), cb(c, c)); s.e2 = nn.Sequential(cb(c, 2 * c, 2), cb(2 * c, 2 * c), cb(2 * c, 2 * c)); s.lat = nn.Conv2d(3 * c, c, 1)
        s.pre = cb(2 * c * len(ZS), 64); s.bev = nn.Sequential(cb(64, 64, 1, 2), cb(64, 64, 1, 4), cb(64, 64, 1, 2), nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), cb(64, 48)); s.out = nn.Conv2d(48, 2, 1)
        nn.init.constant_(s.out.bias, 0)
    def forward(s, x):
        x = x[:, s.views]; B, V, H, W = x.shape; f = x.reshape(B * V, 1, H, W)
        a = s.e1(f); a = mixstyle(a, V, s.style) if s.training and s.style else a
        b = s.e2(a); b = mixstyle(b, V, s.style) if s.training and s.style else b
        f = s.lat(torch.cat([a, F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False)], 1))
        q = F.grid_sample(f, s.g.repeat(B, 1, 1, 1), align_corners=False).reshape(B, V, -1, LX, LY, len(ZS))
        m = q.mean(1); v = ((q - m[:, None]) ** 2).mean(1)
        q = torch.cat([m, v], 1).permute(0, 1, 4, 2, 3).reshape(B, -1, LX, LY)
        o = s.out(s.bev(s.pre(q))); return o[:, 0] * 3 + 3, o[:, 1] - 2
