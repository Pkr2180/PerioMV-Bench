"""A complete small example: train your own network, write a submission, score it. Replace `Tiny` with your model.
  python examples/your_own_model.py            then            python -m periomv.evaluate --pred tiny_preds.npz
It is deliberately simple (it ignores the beam geometry), so it should be easy to beat."""
import argparse, os, sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from periomv.config import DOMAINS
from periomv.data import load
class Tiny(nn.Module):                                   # input: five images as channels; output: bone loss in mm on the 72 x 32 grid
    def __init__(s):
        super().__init__(); c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.GroupNorm(8, o), nn.ReLU())
        s.enc = nn.Sequential(c(5, 32), c(32, 64), c(64, 64), nn.AdaptiveAvgPool2d((6, 18))); s.up = nn.Sequential(nn.Conv1d(64 * 6, 256, 3, 1, 1), nn.ReLU(), nn.Upsample(72), nn.Conv1d(256, 32, 3, 1, 1))
    def forward(s, x): return F.softplus(s.up(s.enc(x).flatten(1, 2))).transpose(1, 2)
def main():
    p = argparse.ArgumentParser(); p.add_argument("--steps", type=int, default=600); p.add_argument("--data", default="data"); p.add_argument("--out", default="tiny_preds.npz"); a = p.parse_args(); torch.manual_seed(0); rng = np.random.default_rng(0)
    T = load(a.data, "train"); X = torch.tensor(T["images"]).float() / 255; H = torch.tensor(T["H"]); V = torch.tensor(T["valid"]); net = Tiny(); opt = torch.optim.AdamW(net.parameters(), 1e-3)
    for k in range(a.steps):
        i = torch.tensor(rng.integers(0, len(X), 16)); l = (net(X[i]) - H[i]).abs()[V[i]].mean(); opt.zero_grad(); l.backward(); opt.step()
        if k % 100 == 0: print(k, f"training error {l.item():.2f} mm", flush=True)
    out = dict(thr=-1.0)                                 # thr = -1: this example predicts the map only; add P_<condition> heat maps and a threshold to enter detection
    with torch.no_grad():
        for d in list(DOMAINS) + ["severe"]:
            I = load(a.data, "test_severe")["images"] if d == "severe" else load(a.data, "test", d)["images"]; out["H_" + d] = torch.cat([net(torch.tensor(b).float() / 255) for b in np.array_split(I, 8)]).numpy().astype(np.float16)
    np.savez_compressed(a.out, **out); print("wrote", a.out)
if __name__ == "__main__": main()
