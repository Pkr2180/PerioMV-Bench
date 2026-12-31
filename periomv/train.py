"""python -m periomv.train --name mv --seed 0 ; writes raw predictions for every test domain"""
import argparse, copy, json, time, os, numpy as np, torch, torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from .config import *; from .data import load, heat; from .model import Net; from .metrics import *
RUNS = {  # views, style, photometric aug, labelled cases, six-site only
 "single": ((0,), None, False, 480, False), "mv3": ((0, 1, 2), None, False, 480, False), "mv": ((0, 1, 2, 3, 4), None, False, 480, False), "mv_long": ((0, 1, 2, 3, 4), None, False, 480, False),
 "mv_mixstyle": ((0, 1, 2, 3, 4), "mix", False, 480, False), "mv_xview": ((0, 1, 2, 3, 4), "xview", False, 480, False),
 "mv_photo": ((0, 1, 2, 3, 4), None, True, 480, False), "mv_n48": ((0, 1, 2, 3, 4), None, False, 48, False),
 "mv_n12": ((0, 1, 2, 3, 4), None, False, 12, False), "mv_sixsite": ((0, 1, 2, 3, 4), None, False, 480, True)}
DEV = "cuda" if torch.cuda.is_available() else "cpu"
def photo(x):
    B, V, H, W = x.shape; r = lambda a, b: torch.empty(B, V, 1, 1).uniform_(a, b).to(x.device)
    x = x.clamp(1e-4, 1) ** torch.exp(r(-.6, .6))                    # generic gamma / gain / offset / noise / blur, no use of test-domain parameters
    if torch.rand(1) < .4: k = int(torch.randint(1, 3, (1,))) * 2 + 1; x = F.avg_pool2d(x, k, 1, k // 2)
    return x * r(.7, 1.2) + r(-.15, .15) + torch.randn_like(x) * r(0, .12)
def predict(net, I, bs=16):
    net.eval(); H, P = [], []
    with torch.no_grad():
        for i in range(0, len(I), bs):
            h, p = net(torch.from_numpy(I[i:i + bs]).float().to(DEV) / 255); H.append(h.cpu().numpy()); P.append(torch.sigmoid(p).cpu().numpy())
    return np.concatenate(H), np.concatenate(P)
def score(D, H, P, thr):
    det = [peaks(p, thr) if P is not None else None for p in P] if P is not None else [None] * len(H)
    return [case_stats(D["H"][i], D["valid"][i], D["defects"][i], H[i], det[i]) for i in range(len(H))]
def main():
    a = argparse.ArgumentParser(); a.add_argument("--name"); a.add_argument("--seed", type=int); a.add_argument("--steps", type=int, default=900)
    a.add_argument("--data", default="data"); a.add_argument("--out", default="results/preds"); a.add_argument("--threads", type=int, default=1); a = a.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed); np.random.seed(a.seed); rng = np.random.default_rng(a.seed); os.makedirs(a.out, exist_ok=True)
    views, style, ph, n, six = RUNS[a.name]; T = load(a.data, "train"); Va = load(a.data, "val"); Vs = load(a.data, "val", "stress")
    sub = np.random.default_rng(100 + a.seed).permutation(480)[:n]                  # labelled subset
    HT = np.stack([heat(d) for d in T["defects"]]); net = Net(views, style).to(DEV); ema = copy.deepcopy(net); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, a.steps, pct_start=.15); t0 = time.time(); log = []
    for st in range(1, a.steps + 1):
        net.train(); b = rng.choice(sub, 8, replace=len(sub) < 8); x = torch.from_numpy(T["images"][b]).float().to(DEV) / 255
        if ph: x = photo(x)
        h, p = net(x)
        y = torch.from_numpy((T["site"] if six else T["H"])[b]).to(DEV); m = torch.from_numpy((T["site_mask"] if six else T["valid"].astype(np.float32))[b]).to(DEV)
        loss = (F.smooth_l1_loss(h, y, reduction="none") * m * (1 if six else 1 + .5 * (y - 3).clamp(0, 4))).sum() / m.sum()
        if not six:
            z = torch.from_numpy(HT[b]).to(DEV); q = torch.sigmoid(p); loss = loss + 20 * (((q - z) ** 2) * (1 + 10 * z)).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5); opt.step(); sch.step()
        with torch.no_grad():                                                        # weight averaging, identical for every model in the study
            d = min(.98, st / (st + 10))
            for p_, q_ in zip(ema.parameters(), net.parameters()): p_.mul_(d).add_(q_, alpha=1 - d)
        if st % 300 == 0:                                                            # monitoring only; the final averaged weights are used
            hv, pv = predict(ema, Va["images"])
            if six: v = float((np.abs(hv - Va["site"]) * Va["site_mask"]).sum() / Va["site_mask"].sum())   # charted sites only
            else: v = float(np.abs(hv - Va["H"])[Va["valid"]].mean())
            log.append((st, loss.item(), v)); print(a.name, a.seed, st, round(loss.item(), 3), round(v, 3), round(time.time() - t0), flush=True)
    net = ema; hv, pv = predict(net, Va["images"]); thr = None
    if not six: thr = float(max(np.arange(.2, .8, .05), key=lambda t: aggregate(score(Va, hv, pv, t))["MODA"]))
    out = dict(thr=-1 if six else thr, seconds=time.time() - t0, log=np.array(log))
    for d in ["stress"] + list(DOMAINS) + ["severe"]:
        D = load(a.data, "test_severe") if d == "severe" else Vs if d == "stress" else load(a.data, "test", d); h, p = predict(net, D["images"])
        out["H_" + d] = h.astype(np.float16); out["P_" + d] = p.astype(np.float16)
    np.savez_compressed(f"{a.out}/{a.name}_s{a.seed}.npz", **out); torch.save(net.state_dict(), f"{a.out}/{a.name}_s{a.seed}.pt")
if __name__ == "__main__": main()
