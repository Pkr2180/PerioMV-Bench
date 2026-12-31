"""CrestRay-Net: reference architecture for PerioMV-Bench. Each component can be switched off for ablation.
 norm   dual-contrast stem: raw image + locally standardised image (reduces slow shading and display-curve offsets)
 rel    reliability-weighted ray fusion: each ground-plane point weighs the available views by a learned score
 dist   crest-transition head: a probability over crest height per column, giving a map AND its uncertainty
 trace  crest tracing: features are re-sampled from every radiograph along the predicted crest surface to refine it at 0.5 mm
 aug    training-time virtual angulation error (assumed beam angles perturbed, images untouched) + generic acquisition randomisation
 drop   (optional variant) random missing views
Detection reads the predicted crest and its local depression, so defect location and depth stay coupled."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .config import *
from .model import cb, LX, LY, ZS
BINS = torch.arange(0, 13.01, .5); FULL = ("norm", "rel", "dist", "trace", "aug")

def beams(pose):
    h, v = torch.deg2rad(pose[:, 0]), torch.deg2rad(pose[:, 1]); o = torch.zeros_like(h)
    d = torch.stack([h.sin() * v.cos(), h.cos() * v.cos(), v.sin()], 1); u = torch.stack([h.cos(), -h.sin(), o], 1)
    w = torch.cross(u, d, dim=1); return d, u, w * torch.where(w[:, 2:] > 0, 1., -1.)
def project(P, fr):
    """P (B,K,3) centred mm; fr = (d,u,w) each (B,V,3) -> (B,V,K,2) normalised detector coordinates."""
    d, u, w = fr; k = (SRC_DIST + DET_DIST) / (torch.einsum("bkc,bvc->bvk", P, d) + SRC_DIST)
    return torch.stack([torch.einsum("bkc,bvc->bvk", P, u) * k * 2 / PIX / DET_W, torch.einsum("bkc,bvc->bvk", P, w) * k * 2 / PIX / DET_H], -1)
def lattice(nx, ny, c):
    return torch.meshgrid((torch.arange(nx) + .5) * c - NX * VOX / 2, (torch.arange(ny) + .5) * c - NY * VOX / 2, indexing="ij")
def box(f, k): return F.avg_pool2d(F.avg_pool2d(f, (k, 1), 1, (k // 2, 0), count_include_pad=False), (1, k), 1, (0, k // 2), count_include_pad=False)

class CrestRay(nn.Module):
    def __init__(s, parts=FULL, c=16):
        super().__init__(); s.parts = set(parts); s.c = c; s.register_buffer("bins", BINS); s.register_buffer("nominal", torch.tensor(VIEWS))
        X, Y = lattice(LX, LY, 2 * CELL); Z = torch.tensor(ZS, dtype=torch.float32) + Z_CEJ - NZ * VOX / 2
        s.register_buffer("coarse", torch.stack([X[..., None].expand(-1, -1, len(Z)), Y[..., None].expand(-1, -1, len(Z)), Z.expand(LX, LY, -1)], -1).reshape(1, -1, 3))
        s.register_buffer("fine", torch.stack(lattice(GX, GY, CELL), 0)); s.register_buffer("off", torch.tensor([-1.5, -.75, 0, .75, 1.5]))
        s.e1 = nn.Sequential(cb(2 if "norm" in s.parts else 1, c, 2), cb(c, c)); s.e2 = nn.Sequential(cb(c, 2 * c, 2), cb(2 * c, 2 * c), cb(2 * c, 2 * c)); s.lat = nn.Conv2d(3 * c, c + 1, 1)
        s.pre = cb(2 * c * len(ZS), 64); s.bev = nn.Sequential(cb(64, 64, 1, 2), cb(64, 64, 1, 4), cb(64, 64, 1, 2), nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), cb(64, 48))
        nb = len(BINS) if "dist" in s.parts else 1; s.h = nn.Conv2d(48, nb, 1)
        if "trace" in s.parts: s.r1 = nn.Sequential(cb(48 + 2 * c * 5 + 1, 64), cb(64, 48, 1, 2), cb(48, 48)); s.h2 = nn.Conv2d(48, nb, 1); nn.init.zeros_(s.h2.weight); nn.init.zeros_(s.h2.bias)
        s.det = nn.Sequential(cb(50, 32), nn.Conv2d(32, 1, 1))
    def fuse(s, f, P, fr, mask):
        B, V = fr[0].shape[:2]; K = P.shape[1]; q = F.grid_sample(f, project(P, fr).reshape(B * V, K, 1, 2), align_corners=False).reshape(B, V, -1, K); r, q = q[:, :, :1], q[:, :, 1:]
        if "rel" not in s.parts: r = r * 0
        if mask is not None: r = r - (mask < .5)[:, :, None, None] * 1e4
        w = torch.softmax(r, 1); m = (w * q).sum(1); return torch.cat([m, (w * (q - m[:, None]) ** 2).sum(1)], 1)       # B,2c,K
    def read(s, o):
        if "dist" not in s.parts: return o[:, 0] * 3 + 3, torch.zeros_like(o[:, 0])
        p = torch.softmax(o, 1); t = s.bins[None, :, None, None]; h = (p * t).sum(1); return h, ((p * (t - h[:, None]) ** 2).sum(1) + 1e-6).sqrt()
    def forward(s, x, mask=None):
        B, V, H, W = x.shape; f = x.reshape(B * V, 1, H, W)
        if "norm" in s.parts: m = box(f, 25); f = torch.cat([f, (f - m) / (box((f - m) ** 2, 25) + 1e-3).sqrt() / 3], 1)
        pose = s.nominal[None].expand(B, -1, -1)
        if s.training and "aug" in s.parts and torch.rand(1) < .6: pose = pose + torch.randn(B, V, 2, device=x.device) * 3 * torch.rand(B, 1, 1, device=x.device)
        fr = [t.reshape(B, V, 3) for t in beams(pose.reshape(-1, 2))]
        a = s.e1(f); b = s.e2(a); f = s.lat(torch.cat([a, F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False)], 1))
        q = s.fuse(f, s.coarse.expand(B, -1, -1), fr, mask).reshape(B, -1, LX, LY, len(ZS)).permute(0, 1, 4, 2, 3).reshape(B, -1, LX, LY)
        e = s.bev(s.pre(q)); o = s.h(e); hh, u = s.read(o); first = None
        if "trace" in s.parts:
            first = o; z = hh.detach()[..., None] + s.off + Z_CEJ - NZ * VOX / 2; XY = s.fine[:, None, :, :, None].expand(-1, B, -1, -1, 5)
            q = s.fuse(f, torch.stack([XY[0], XY[1], z], -1).reshape(B, -1, 3), fr, mask).reshape(B, -1, GX, GY, 5).permute(0, 1, 4, 2, 3).reshape(B, -1, GX, GY)
            e = e + s.r1(torch.cat([e, q, hh.detach()[:, None] / 5], 1)); o = o + s.h2(e); hh, u = s.read(o)
        z = hh[:, None].detach(); z = torch.cat([z / 5, (z - box(z, 15)) / 2], 1)
        return dict(H=hh, P=s.det(torch.cat([e, z], 1))[:, 0] - 2, U=u, logits=o, first=first)

def loss_fn(o, y, m, z, parts, bins=BINS):
    w = m * (1 + .5 * (y - 3).clamp(0, 4)); l = (F.smooth_l1_loss(o["H"], y, reduction="none") * w).sum() / m.sum(); bins = bins.to(y.device)[None, :, None, None]
    if "dist" in parts:
        t = torch.exp(-(bins - y[:, None]) ** 2 / (2 * .4 ** 2)); t = t / t.sum(1, keepdim=True)
        for lg, c in ((o["logits"], .3), (o["first"], .3)):
            if lg is not None: l = l + c * (-(t * F.log_softmax(lg, 1)).sum(1) * w).sum() / m.sum()
    elif o["first"] is not None: l = l + .5 * (F.smooth_l1_loss(o["first"][:, 0] * 3 + 3, y, reduction="none") * w).sum() / m.sum()
    q = torch.sigmoid(o["P"]); return l + 20 * ((q - z) ** 2 * (1 + 10 * z)).mean()
