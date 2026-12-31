"""Score every finished run -> results/{leaderboard,paired_comparisons,radius_sensitivity,uncertainty,missing_views,per_seed}.csv, results/summary.json
python -m periomv.analyse [--partial]"""
import json, os, sys, numpy as np, pandas as pd
from .config import *; from .data import load; from .metrics import *; from .evaluate import ALL, dom, stats
from .train import RUNS as RB; from .train_crest import RUNS as RC
SH = [d for d in DOMAINS if d != "source"]; NB = 2000; N = 120
def idw(S, M):
    X = (np.arange(GX) + .5) * CELL; Y = (np.arange(GY) + .5) * CELL; o = []
    for s, m in zip(S, M):
        i, j = np.nonzero(m); w = 1 / ((X[:, None, None] - X[i]) ** 2 + (Y[None, :, None] - Y[j]) ** 2 + .25); o.append((w * s[i, j]).sum(-1) / w.sum(-1))
    return np.array(o)
def main():
    D = {d: dom("data", d) for d in ALL}; T = load("data", "train"); pf = lambda r, s: f"results/preds/{r}_s{s}.npz"
    mean = np.nanmean(np.where(T["valid"], T["H"], np.nan), 0); mean = np.nan_to_num(mean, nan=float(T["H"][T["valid"]].mean())); K = {}; A = {}
    def put(r, s, d, S): K[r] = list(S[0]); A[r, s, d] = np.array([[c[k] for k in K[r]] for c in S], float)
    for d in ALL: put("mean_map", 0, d, stats(D[d], np.repeat(mean[None], N, 0), None, -1)); put("chart_idw", 0, d, stats(D[d], idw(D[d]["site"], D[d]["site_mask"]), None, -1))
    runs = list(RB) + list(RC); thr = {}; unc = []
    for r in runs:
        for s in range(3):
            if not os.path.exists(pf(r, s)): print("missing", r, s); assert "--partial" in sys.argv; continue
            z = np.load(pf(r, s)); thr[r, s] = float(z["thr"])
            for d in ALL: put(r, s, d, stats(D[d], z["H_" + d].astype(np.float32), z["P_" + d].astype(np.float32), thr[r, s]))
            for v in ("v1", "v2", "v3"):
                if "H_" + v in z: put(f"{r}@{v}", s, "source", stats(D["source"], z["H_" + v].astype(np.float32), z["P_" + v].astype(np.float32), thr[r, s]))
            if r == "crest":                                              # uncertainty: interval width scaled on validation only
                V = load("data", "val"); m = V["valid"]; q = np.quantile(np.abs(z["val_H"].astype(float) - V["H"])[m] / z["val_U"].astype(float)[m], .9)
                for d in ALL:
                    m = D[d]["valid"]; e = np.abs(z["H_" + d].astype(float) - D[d]["H"])[m]; u = z["U_" + d].astype(float)[m]; o = np.argsort(u, kind="stable")
                    unc.append(dict(seed=s, domain=d, coverage90=(e <= q * u).mean(), mean_halfwidth_mm=(q * u).mean(), spearman=pd.Series(u).corr(pd.Series(e), method="spearman"), MAE_all=e.mean(), MAE_drop20=e[o[:int(.8 * len(o))]].mean(), MAE_top20=e[o[int(.8 * len(o)):]].mean()))
    seeds = lambda r: sorted({k[1] for k in A if k[0] == r})
    def agg(r, s, d, W):                                                  # W (B,120) resampling counts -> metric arrays (B,)
        M = W @ A[r, s, d]; t = {k: M[:, i] for i, k in enumerate(K[r])}
        with np.errstate(all="ignore"):
            o = dict(MAE_mm=t["ae"] / t["n"], RMSE_mm=np.sqrt(t["se"] / t["n"]), bias_mm=t["e"] / t["n"], within1mm=t["w1"] / t["n"], defect_MAE_mm=t["dae"] / t["dn"], defect_bias_mm=t["de"] / t["dn"],
                     miss3=t["s3miss"] / t["s3"], over3=t["s0over"] / t["s0"], depth_MAE_mm=t["dpe"] / t["dpn"])
            if "gt" in t:
                o.update(MODA=1 - (t["fp"] + t["fn"]) / t["gt"], MODP=t["prox"] / t["tp"], precision=t["tp"] / (t["tp"] + t["fp"]), recall=t["tp"] / t["gt"], F1=2 * t["tp"] / (2 * t["tp"] + t["fp"] + t["fn"]))
                o.update({"recall_" + w: t["tp_" + w] / t["gt_" + w] for w in WALLS})
        return o
    one = np.ones((1, N)); g = np.random.default_rng(0); W = np.vstack([one] + [np.bincount(g.integers(0, N, N), minlength=N)[None] for _ in range(NB)]); W2 = np.vstack([one] + [np.bincount(g.integers(0, N, N), minlength=N)[None] for _ in range(NB)])
    C = {}
    def bm(r, ds, k, w=0):
        ds = tuple(ds)
        if (r, ds, w) not in C:
            q = [[agg(r, s, d, W2 if w else W) for d in ds] for s in seeds(r)]; C[r, ds, w] = {m: np.mean([[x[m] for x in y] for y in q], (0, 1)) for m in q[0][0]}
        return C[r, ds, w][k]
    rows = []; ps = []
    for r in ["mean_map", "chart_idw"] + [r for r in runs if seeds(r)]:
        for name, ds in [(d, [d]) for d in ALL] + [("shift_mean", SH)]:
            Q = [{k: np.mean([agg(r, s, d, one)[k][0] for d in ds]) for k in agg(r, s, "source", one)} for s in seeds(r)]
            for k in Q[0]:
                v = [q[k] for q in Q]; b = bm(r, ds, k); rows.append((r, name, k, np.mean(v), np.std(v, ddof=1) if len(v) > 1 else np.nan, *np.nanpercentile(b[1:], [2.5, 97.5]), len(v)))
                ps += [(r, s, name, k, x) for s, x in zip(seeds(r), v)]
    L = pd.DataFrame(rows, columns=["method", "domain", "metric", "mean", "sd_seeds", "ci_lo", "ci_hi", "n_seeds"]); L.to_csv("results/leaderboard.csv", index=False)
    pd.DataFrame(ps, columns=["method", "seed", "domain", "metric", "value"]).to_csv("results/per_seed.csv", index=False)
    comp = []
    def diff(fam, name, a, da, b, db, ks, w=0):
        if not seeds(a) or not seeds(b): return
        for k in ks:
            v = bm(a, da, k) - bm(b, db, k, w); lo, hi = np.nanpercentile(v[1:], [2.5, 97.5]); comp.append(dict(family=fam, comparison=name, metric=k, diff=v[0], lo=lo, hi=hi, excludes_zero=bool(lo > 0 or hi < 0)))
    M5 = ("MAE_mm", "defect_MAE_mm", "MODA", "miss3"); S0 = ["source"]
    for b in ("mv", "mv_long", "mv_xview", "mv_photo", "mv_mixstyle"):
        for nm, ds in (("source", S0), ("mean of 6 shifts", SH), ("severe", ["severe"])): diff("architecture", f"crest minus {b}, {nm}", "crest", ds, b, ds, M5)
    for r in ("mv_mixstyle", "mv_xview", "mv_photo", "mv_long"):
        for nm, ds in (("source", S0), ("mean of 6 shifts", SH)): diff("baseline", f"{r} minus mv, {nm}", r, ds, "mv", ds, M5)
    for r in ("mv", "crest"):
        for d in SH: diff("shift", f"{r}: {d} minus source", r, [d], r, S0, M5)
        diff("shift", f"{r}: severe minus source (different cases)", r, ["severe"], r, S0, M5, 1)
    for p in ("norm", "rel", "dist", "trace", "aug"):
        for nm, ds in (("source", S0), ("mean of 6 shifts", SH)): diff("ablation", f"crest_no_{p} minus crest, {nm}", f"crest_no_{p}", ds, "crest", ds, M5)
    for r, b in (("single", "mv"), ("mv3", "mv"), ("mv_n48", "mv"), ("mv_n12", "mv"), ("crest_n48", "crest"), ("crest_n12", "crest"), ("crest_n48", "mv_n48"), ("crest_n12", "mv_n12"), ("crest_n48_semi", "crest_n48"), ("crest_n12_semi", "crest_n12"), ("crest_drop", "crest")): diff("budget", f"{r} minus {b}, source", r, S0, b, S0, M5)
    for a, b in (("mv_sixsite", "mv"), ("mv_sixsite", "chart_idw"), ("mv_sixsite", "mean_map")): diff("chart", f"{a} minus {b}, source", a, S0, b, S0, ("MAE_mm", "defect_MAE_mm", "miss3"))
    for v, b in (("v1", "single"), ("v3", "mv3"), ("v3", "crest_drop"), ("v1", "crest_drop"), ("v2", "crest_drop")):
        for r in ("crest", "crest_drop"): diff("missing views", f"{r}@{v} minus {b}, source", f"{r}@{v}", S0, b, S0, M5)
    P = pd.DataFrame(comp); P.to_csv("results/paired_comparisons.csv", index=False)
    mv = [(r, v, k, np.mean([agg(f"{r}@{v}", s, "source", one)[k][0] for s in seeds(f"{r}@{v}")])) for r in ("crest", "crest_drop") for v in ("v1", "v2", "v3") if seeds(f"{r}@{v}") for k in M5]; pd.DataFrame(mv, columns=["method", "views", "metric", "mean"]).to_csv("results/missing_views.csv", index=False)
    U = pd.DataFrame(unc); U.to_csv("results/uncertainty.csv", index=False); sw = []
    for r in ("single", "mv", "crest"):
        for s in seeds(r):
            H = np.load(pf(r, s))["P_source"].astype(np.float32)
            for R in (1., 1.5, 2., 3.):
                tp = fp = fn = 0
                for i in range(N): dt = peaks(H[i], thr[r, s]); G = D["source"]["defects"][i]; m = len(match(G, dt, R)); tp += m; fp += len(dt) - m; fn += len(G) - m
                sw.append((r, s, R, 1 - (fp + fn) / (tp + fn)))
    pd.DataFrame(sw, columns=["method", "seed", "radius_mm", "MODA"]).to_csv("results/radius_sensitivity.csv", index=False)
    near = {d: float(A["mean_map", 0, d][:, K["mean_map"].index("dn")].sum() / A["mean_map", 0, d][:, K["mean_map"].index("n")].sum()) for d in ("source", "severe")}
    n3 = {d: int(A["mean_map", 0, d][:, K["mean_map"].index("s3")].sum()) for d in ("source", "severe")}
    json.dump(dict(share_of_scored_cells_near_a_defect=near, defects_at_or_above_3mm=n3, runs=sum(len(seeds(r)) for r in runs), bootstrap=NB, uncertainty=U.groupby("domain").mean(numeric_only=True).drop(columns="seed").to_dict("index") if len(U) else {}), open("results/summary.json", "w"), indent=1)
    pd.set_option("display.width", 250); print(L[L.metric.isin(list(M5) + ["over3"])].pivot_table(index=["metric", "method"], columns="domain", values="mean").round(3).to_string()); print(P.round(3).to_string()); print(U.groupby("domain").mean().round(3)); print(pd.DataFrame(mv).round(3).to_string()); print(near, n3)
if __name__ == "__main__": main()
