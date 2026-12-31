"""python -m periomv.train_crest --name crest --seed 0"""
import argparse, copy, time, os, numpy as np, torch, torch.nn.functional as F
from .config import *; from .data import load, heat; from .crest import CrestRay, FULL, loss_fn; from .metrics import *; from .train import photo, DEV
wo = lambda k: tuple(p for p in FULL if p != k)
RUNS = {"crest": (FULL, 480, False), **{f"crest_no_{k}": (wo(k), 480, False) for k in FULL}, "crest_drop": (FULL + ("drop",), 480, False),
        "crest_n48": (FULL, 48, False), "crest_n12": (FULL, 12, False), "crest_n48_semi": (FULL, 48, True), "crest_n12_semi": (FULL, 12, True)}
def predict(net, I, views=None, bs=16):
    net.eval(); R = {k: [] for k in "HPU"}
    with torch.no_grad():
        for i in range(0, len(I), bs):
            x = torch.from_numpy(I[i:i + bs]).float().to(DEV) / 255; mk = None
            if views is not None: mk = torch.zeros(len(x), 5, device=DEV); mk[:, list(views)] = 1
            o = net(x, mk); R["H"].append(o["H"].cpu().numpy()); R["P"].append(torch.sigmoid(o["P"]).cpu().numpy()); R["U"].append(o["U"].cpu().numpy())
    return {k: np.concatenate(v) for k, v in R.items()}
def sc(D, R, thr): return aggregate([case_stats(D["H"][i], D["valid"][i], D["defects"][i], R["H"][i], peaks(R["P"][i], thr)) for i in range(len(D["H"]))])
def main():
    a = argparse.ArgumentParser(); a.add_argument("--name"); a.add_argument("--seed", type=int); a.add_argument("--steps", type=int, default=900); a.add_argument("--data", default="data")
    a.add_argument("--out", default="results/preds"); a.add_argument("--threads", type=int, default=1); a.add_argument("--val_only", action="store_true"); a = a.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    parts, n, semi = RUNS[a.name]; T = load(a.data, "train"); Va = load(a.data, "val"); Vs = load(a.data, "val", "stress"); sub = np.random.default_rng(100 + a.seed).permutation(480)[:n]
    HT = np.stack([heat(d) for d in T["defects"]]); net = CrestRay(parts).to(DEV); ema = copy.deepcopy(net); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, a.steps, pct_start=.15); tt = lambda v: torch.from_numpy(v).to(DEV)
    def aug(x):
        if "aug" in parts and torch.rand(1) < .5: x = photo(x)
        mk = None
        if "drop" in parts and torch.rand(1) < .4: mk = (torch.rand(len(x), 5, device=DEV) > .4).float(); mk[torch.arange(len(x)), torch.randint(0, 5, (len(x),))] = 1
        return x, mk
    for st in range(1, a.steps + 1):
        net.train(); b = rng.choice(sub, 8, replace=len(sub) < 8); x, mk = aug(tt(T["images"][b]).float() / 255)
        loss = loss_fn(net(x, mk), tt(T["H"][b]), tt(T["valid"][b].astype(np.float32)), tt(HT[b]), parts)
        if semi and st > 100:                                 # view-subset agreement: a view-poor student must match the full-view teacher
            ub = rng.choice(480, 4, replace=False); xu = tt(T["images"][ub]).float() / 255; ema.eval()
            with torch.no_grad(): te = ema(xu)
            xs, _ = aug(xu); ms = (torch.rand(4, 5, device=DEV) > .4).float(); ms[torch.arange(4), torch.randint(0, 5, (4,))] = 1; so = net(xs, ms); ramp = min(1, (st - 100) / 100)
            conf = torch.exp(-te["U"]); loss = loss + ramp * ((F.smooth_l1_loss(so["H"], te["H"], reduction="none") * conf).mean() + 5 * ((torch.sigmoid(so["P"]) - torch.sigmoid(te["P"])) ** 2).mean())
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5); opt.step(); sch.step()
        with torch.no_grad():
            d = min(.98, st / (st + 10))
            for p, q in zip(ema.parameters(), net.parameters()): p.mul_(d).add_(q, alpha=1 - d)
        if st % 300 == 0: print(a.name, a.seed, st, round(loss.item(), 3), round(float(np.abs(predict(ema, Va["images"])["H"] - Va["H"])[Va["valid"]].mean()), 3), round(time.time() - t0), flush=True)
    R = predict(ema, Va["images"]); thr = float(max(np.arange(.2, .8, .05), key=lambda t: sc(Va, R, t)["MODA"])); k = ("MAE_mm", "defect_MAE_mm", "defect_bias_mm", "MODA")
    for nm, D in (("val", Va), ("stress", Vs)): r = sc(D, predict(ema, D["images"]), thr); print("FINAL", a.name, a.seed, nm, {q: round(r[q], 3) for q in k}, flush=True)
    out = dict(thr=thr, seconds=time.time() - t0); r = predict(ema, Va["images"]); out["val_H"], out["val_U"] = r["H"].astype(np.float16), r["U"].astype(np.float16)
    if not a.val_only:
        for d in list(DOMAINS) + ["severe"]:
            D = load(a.data, "test_severe") if d == "severe" else load(a.data, "test", d); r = predict(ema, D["images"])
            for q in "HPU": out[f"{q}_{d}"] = r[q].astype(np.float16)
        if a.name in ("crest", "crest_drop"):               # robustness to missing views, one trained model
            D = load(a.data, "test")
            for nm, v in dict(v1=(0,), v2=(0, 2), v3=(0, 1, 2)).items(): r = predict(ema, D["images"], v); out["H_" + nm], out["P_" + nm] = r["H"].astype(np.float16), r["P"].astype(np.float16)
    np.savez_compressed(f"{a.out}/{a.name}_s{a.seed}.npz", **out); torch.save(ema.state_dict(), f"{a.out}/{a.name}_s{a.seed}.pt")
if __name__ == "__main__": main()
