"""Two further comparator families, added after the main test set had been scored (they are reported as such).
All settings (optimiser, schedule, loss, weight averaging, batch, threshold rule) are inherited unchanged from periomv.train; nothing was tuned.
  mv_attn   attention fusion: the views attend to one another at every 3D lattice point, then a transformer layer acts on the ground plane
  mv_vol    volume fusion: back-projected features form a 3D feature volume that is processed by a small 3D encoder-decoder
Training length is set so that training compute matches 900 steps of CrestRay-Net (python ivc/comparators.py --time).
  python ivc/comparators.py --name mv_attn --seed 0 --steps N --out ivc/preds"""
import sys, os, time; sys.path.insert(0, os.getcwd())
import torch, torch.nn as nn, torch.nn.functional as F
from periomv import train as T; from periomv.model import Net, cb, LX, LY, ZS
class Attn(Net):
    def __init__(s, views=(0, 1, 2, 3, 4), style=None, c=16):
        super().__init__(views, style, c); s.emb = nn.Parameter(torch.zeros(1, len(s.views), c)); s.n1 = nn.LayerNorm(c); s.a1 = nn.MultiheadAttention(c, 4, batch_first=True); s.n2 = nn.LayerNorm(c); s.ff = nn.Sequential(nn.Linear(c, 2 * c), nn.GELU(), nn.Linear(2 * c, c))
        s.pos = nn.Parameter(torch.zeros(1, LX * LY, 64)); nn.init.normal_(s.pos, std=.02); s.gp = nn.TransformerEncoderLayer(64, 4, 128, dropout=0., activation="gelu", batch_first=True, norm_first=True)
    def fuse(s, q):
        B, V, C = q.shape[:3]; t = q.permute(0, 3, 4, 5, 1, 2).reshape(-1, V, C) + s.emb; n = s.n1(t); t = t + s.a1(n, n, n, need_weights=False)[0]; t = t + s.ff(s.n2(t)); m = t.mean(1); v = ((t - m[:, None]) ** 2).mean(1)
        return torch.cat([m, v], 1).reshape(B, LX, LY, len(ZS), 2 * C).permute(0, 4, 3, 1, 2).reshape(B, -1, LX, LY)
    def plane(s, q): e = s.pre(q); B = len(e); return s.gp(e.flatten(2).transpose(1, 2) + s.pos).transpose(1, 2).reshape(B, 64, LX, LY)
    def forward(s, x):
        x = x[:, s.views]; B, V, H, W = x.shape; a = s.e1(x.reshape(B * V, 1, H, W)); b = s.e2(a); f = s.lat(torch.cat([a, F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False)], 1))
        q = F.grid_sample(f, s.g.repeat(B, 1, 1, 1), align_corners=False).reshape(B, V, -1, LX, LY, len(ZS)); o = s.out(s.bev(s.plane(s.fuse(q)))); return o[:, 0] * 3 + 3, o[:, 1] - 2
def c3(a, b, st=1): return nn.Sequential(nn.Conv3d(a, b, 3, st, 1, bias=False), nn.GroupNorm(4, b), nn.ReLU(True))
class Vol(Attn):
    def __init__(s, views=(0, 1, 2, 3, 4), style=None, c=16):
        Net.__init__(s, views, style, c); s.d0 = c3(2 * c, 24); s.d1 = nn.Sequential(c3(24, 48, 2), c3(48, 48)); s.d2 = nn.Sequential(c3(48, 64, 2), c3(64, 64)); s.u1 = c3(112, 48); s.u0 = c3(72, 2 * c)
    def fuse(s, q):
        m = q.mean(1); v = ((q - m[:, None]) ** 2).mean(1); a = s.d0(torch.cat([m, v], 1)); b = s.d1(a); c = s.d2(b); up = lambda t, r: F.interpolate(t, size=r.shape[2:], mode="trilinear", align_corners=False)
        o = s.u0(torch.cat([a, up(s.u1(torch.cat([b, up(c, b)], 1)), a)], 1)); return o.permute(0, 1, 4, 2, 3).reshape(len(o), -1, LX, LY)
    def plane(s, q): return s.pre(q)
M = dict(mv_attn=Attn, mv_vol=Vol)
for k in M: T.RUNS[k] = ((0, 1, 2, 3, 4), None, False, 480, False)
if __name__ == "__main__":
    if "--time" in sys.argv:
        from periomv.crest import CrestRay, FULL, loss_fn; torch.set_num_threads(int(os.environ.get("TH", 1))); x = torch.rand(8, 5, 112, 160); y = torch.rand(8, 72, 32) * 5
        nets = dict(mv=Net(), crest=CrestRay(FULL), mv_attn=Attn(), mv_vol=Vol()); tt = {k: [] for k in nets}
        for i in range(4):
            for k, n in nets.items():
                n.train(); t = time.time(); o = n(x); l = loss_fn(o, y, torch.ones_like(y), y / 5, FULL) if k == "crest" else F.smooth_l1_loss(o[0], y) + torch.sigmoid(o[1]).mean(); l.backward(); tt[k].append(time.time() - t)
        for k, n in nets.items(): print(k, "parameters", sum(p.numel() for p in n.parameters()), "seconds/step", round(sorted(tt[k])[1], 3), "steps matching crest x900", round(900 * sorted(tt["crest"])[1] / sorted(tt[k])[1]))
    else: T.Net = M[sys.argv[sys.argv.index("--name") + 1]]; T.main()
