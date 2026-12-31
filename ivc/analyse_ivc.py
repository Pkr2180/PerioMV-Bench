"""Added analyses for the journal version. Reads predictions of all models (folders given on the command line); writes only to ivc/results.
1 reproduction of results/leaderboard.csv from the released weights   2 threshold-free depth discrimination (AUROC) and operating-point control
3 bootstrap over cases AND seeds, Holm correction   4 agreement between average error and missed defects across models   5 cut-off sensitivity   6 paired shift effects
python ivc/analyse_ivc.py PRED_DIR [PRED_DIR2]"""
import sys, os, json; sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd; from scipy.stats import kendalltau, rankdata; from concurrent.futures import ProcessPoolExecutor
from periomv.config import *; from periomv.data import load; from periomv.metrics import *; from periomv.evaluate import ALL, dom, stats
SH = [d for d in DOMAINS if d != "source"]; DIRS = sys.argv[1:]; NB = 10000; N = 120
FULL5 = ["mv", "mv_long", "mv_mixstyle", "mv_xview", "mv_photo", "crest", "crest_no_norm", "crest_no_rel", "crest_no_dist", "crest_no_trace", "crest_no_aug"]
def find(r, s): return next((f"{d}/{r}_s{s}.npz" for d in DIRS if os.path.exists(f"{d}/{r}_s{s}.npz")), None)
def one(a):
    r, s = a; z = np.load(find(r, s)); thr = float(z["thr"]); o = {}
    for d in ALL + ["val"]:
        kH = "H_" + d if "H_" + d in z else "val_H"                     # stored CrestRay-Net files name the validation maps val_H
        if kH not in z or (d != "val" and kH == "val_H"): continue
        D = load("data", "val") if d == "val" else dom("data", d); H = z[kH].astype(np.float32); S = stats(D, H, z["P_" + d].astype(np.float32) if "P_" + d in z else None, thr if "P_" + d in z else -1); K = list(S[0]); A = np.array([[c[k] for k in K] for c in S], float)
        q = [(i, intrabony(D["H"][i], D["valid"][i], x, y), intrabony(H[i], D["valid"][i], x, y)) for i in range(len(H)) for x, y, *_ in D["defects"][i]]; q = np.array(q); o[d] = (K, A, q[np.isfinite(q).all(1)])
    return r, s, o
def m5(K, M):
    t = {k: M[..., i] for i, k in enumerate(K)}
    with np.errstate(all="ignore"): return dict(MAE_mm=t["ae"] / t["n"], defect_MAE_mm=t["dae"] / t["dn"], MODA=1 - (t["fp"] + t["fn"]) / t["gt"] if "gt" in t else t["n"] * np.nan, miss3=t["s3miss"] / t["s3"], over3=t["s0over"] / t["s0"], depth_MAE_mm=t["dpe"] / t["dpn"])
def auc(p, y, w):
    """Weighted AUROC for B weight vectors w (B, n); ties count one half."""
    o = np.argsort(p, kind="stable"); p, y, w = p[o], y[o], w[:, o]; u, g = np.unique(p, return_inverse=True); P = np.zeros((len(w), len(u))); Q = P.copy()
    for j in range(len(g)): (P if y[j] else Q)[:, g[j]] += w[:, j]
    return ((np.cumsum(Q, 1) - Q / 2) * P).sum(1) / (P.sum(1) * Q.sum(1))
if __name__ == "__main__":
    names = sorted({f[:-7] for d in DIRS for f in os.listdir(d) if f.endswith(".npz")}); J = [(r, s) for r in names for s in range(3) if find(r, s)]; os.makedirs("ivc/results", exist_ok=True); R = {}
    with ProcessPoolExecutor(int(os.environ.get('JOBS', 3))) as ex:
        for r, s, o in ex.map(one, J): R[r, s] = o
    sd = lambda r: [s for s in range(3) if (r, s) in R]; g = np.random.default_rng(1); W = np.vstack([np.ones((1, N))] + [np.bincount(g.integers(0, N, N), minlength=N)[None] for _ in range(NB)]); SD = np.vstack([np.ones((1, 3))] + [np.bincount(g.integers(0, 3, 3), minlength=3)[None] for _ in range(NB)]) / 3
    # B x seed arrays for every metric, averaged over domains
    cache = {}
    def bs(r, ds):
        ds = tuple(ds)
        if (r, ds) not in cache:
            o = {}
            for s in sd(r):
                q = []
                for d in ds:
                    K, A, D = R[r, s][d]; x = m5(K, W @ A); x["AUROC"] = auc(D[:, 2], D[:, 1] >= SURGICAL_MM, W[:, D[:, 0].astype(int)]); q.append(x)
                for k in q[0]: o.setdefault(k, []).append(np.mean([x[k] for x in q], 0))
            cache[r, ds] = {k: np.array(v).T for k, v in o.items()}
        return cache[r, ds]
    DS = dict(source=["source"], shift_mean=SH, severe=["severe"]); T = []
    # 1 reproduction
    L = pd.read_csv("results/leaderboard.csv"); rep = []
    for r in names:
        for d in ALL:
            for k in ("MAE_mm", "defect_MAE_mm", "MODA", "miss3"):
                q = L[(L.method == r) & (L.domain == d) & (L.metric == k)]
                if len(q) and len(sd(r)) == 3: rep.append((r, d, k, q["mean"].iloc[0], bs(r, [d])[k][0].mean()))
    rep = pd.DataFrame(rep, columns=["method", "domain", "metric", "published", "reproduced"]); rep["abs_diff"] = (rep.published - rep.reproduced).abs(); rep.to_csv("ivc/results/reproduction.csv", index=False); print(rep.groupby("metric").abs_diff.agg(["max", "mean", "count"]))
    # 2 all models, with AUROC
    for r in names:
        for n, ds in DS.items():
            for k, v in bs(r, ds).items(): m = v.mean(1); T.append((r, n, k, m[0], v[0].std(ddof=1) if v.shape[1] > 1 else np.nan, *np.nanpercentile(m[1:], [2.5, 97.5]), v.shape[1]))
    T = pd.DataFrame(T, columns=["method", "domain", "metric", "mean", "sd_seeds", "ci_lo", "ci_hi", "n_seeds"]); T.to_csv("ivc/results/all_models.csv", index=False)
    # 3 paired differences: case bootstrap, and case + seed bootstrap; Holm over the primary family (CrestRay-Net minus compute-matched baseline: four scores, three test settings)
    C = []
    for b in [x for x in ("mv", "mv_long", "mv_mixstyle", "mv_xview", "mv_photo", "mv_attn", "mv_vol") if len(sd(x)) == 3]:
        for n, ds in DS.items():
            for k in ("MAE_mm", "defect_MAE_mm", "MODA", "miss3", "over3", "AUROC"):
                a, c = bs("crest", ds)[k], bs(b, ds)[k]; v = a.mean(1) - c.mean(1); h = (a * SD).sum(1) - (c * SD[np.r_[0, g.permutation(NB) + 1]]).sum(1); p = min(1, 2 * min((1 + (v[1:] <= 0).sum()) / (NB + 1), (1 + (v[1:] >= 0).sum()) / (NB + 1))); ph = min(1, 2 * min((1 + (h[1:] <= 0).sum()) / (NB + 1), (1 + (h[1:] >= 0).sum()) / (NB + 1)))
                C.append((b, n, k, v[0], *np.percentile(v[1:], [2.5, 97.5]), *np.percentile(h[1:], [2.5, 97.5]), p, ph, int((np.sign(a[0] - c[0]) == np.sign(v[0])).sum())))
    C = pd.DataFrame(C, columns=["crest_minus", "domain", "metric", "diff", "lo_case", "hi_case", "lo_case_seed", "hi_case_seed", "p_case", "p_case_seed", "seeds_same_sign"])
    pr = (C.crest_minus == "mv_long") & C.metric.isin(["MAE_mm", "defect_MAE_mm", "miss3", "AUROC"])
    for k in ("p_case", "p_case_seed"):
        p = C.loc[pr, k].values; o = np.argsort(p); q = np.empty(len(p)); q[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p))))); C.loc[pr, "holm_" + k] = q
    C.to_csv("ivc/results/paired_all.csv", index=False)
    # 4 does average error rank models as missed defects do?
    A = []
    fam = [r for r in FULL5 + ["mv_attn", "mv_vol"] if len(sd(r)) == 3]
    for n, ds in DS.items():
        X = {k: np.array([bs(r, ds)[k].mean(1) for r in fam]) for k in ("MAE_mm", "defect_MAE_mm", "miss3", "AUROC")}
        for a, b in (("MAE_mm", "miss3"), ("defect_MAE_mm", "miss3"), ("MAE_mm", "AUROC"), ("defect_MAE_mm", "AUROC")):
            sg = -1 if b == "AUROC" else 1; t = [kendalltau(X[a][:, i], sg * X[b][:, i])[0] for i in range(1001)]; dis = sum((X[a][i, 0] - X[a][j, 0]) * sg * (X[b][i, 0] - X[b][j, 0]) < 0 for i in range(len(fam)) for j in range(i)); A.append((n, a, b, len(fam), t[0], *np.nanpercentile(t[1:], [2.5, 97.5]), dis, len(fam) * (len(fam) - 1) // 2))
    pd.DataFrame(A, columns=["domain", "average", "clinical", "models", "kendall_tau", "lo", "hi", "discordant_pairs", "pairs"]).to_csv("ivc/results/rank_agreement.csv", index=False)
    # 5 cut-off sensitivity (true and predicted cut-off moved together), and miss rate when the predicted cut-off is set on validation so that 80% of deep validation defects are found
    Z = []
    for r in [x for x in ("mv", "mv_long", "mv_photo", "mv_attn", "mv_vol", "crest") if sd(x)]:
        for n, ds in DS.items():
            for c in (2., 2.5, 3., 3.5, 4.):
                q = [((D[D[:, 1] >= c, 2] < c).mean(), (D[D[:, 1] < c, 2] >= c).mean()) for s in sd(r) for d in ds for D in [R[r, s][d][2]]]; Z.append((r, n, "clinical cut-off", c, *np.mean(q, 0)))
            if all("val" in R[r, s] for s in sd(r)):
                q = []; cs = []
                for s in sd(r):
                    V = R[r, s]["val"][2]; c = np.quantile(V[V[:, 1] >= 3, 2], .2, method="lower"); cs.append(c); q += [((D[D[:, 1] >= 3, 2] < c).mean(), (D[D[:, 1] < 3, 2] >= c).mean()) for d in ds for D in [R[r, s][d][2]]]
                Z.append((r, n, "reading cut-off set on validation", np.mean(cs), *np.mean(q, 0)))
    pd.DataFrame(Z, columns=["method", "domain", "analysis", "cutoff_mm", "miss", "false_alarm"]).to_csv("ivc/results/cutoffs.csv", index=False)
    roc = []
    for r in ("mv_long", "crest"):
        for n, ds in DS.items():
            for c in np.arange(-1, 9.01, .1): q = [((D[D[:, 1] >= 3, 2] >= c).mean(), (D[D[:, 1] < 3, 2] >= c).mean()) for s in sd(r) for d in ds for D in [R[r, s][d][2]]]; roc.append((r, n, c, *np.mean(q, 0)))
    pd.DataFrame(roc, columns=["method", "domain", "cutoff_mm", "sensitivity", "false_alarm"]).to_csv("ivc/results/roc.csv", index=False)
    # 6 paired effect of each shift on the same cases
    Q = []
    for r in [x for x in ("mv", "mv_long", "mv_photo", "mv_attn", "mv_vol", "crest") if sd(x)]:
        for d in SH:
            for k in ("MAE_mm", "defect_MAE_mm", "MODA", "miss3", "AUROC"): v = bs(r, [d])[k].mean(1) - bs(r, ["source"])[k].mean(1); Q.append((r, d, k, v[0], *np.percentile(v[1:], [2.5, 97.5])))
    pd.DataFrame(Q, columns=["method", "domain", "metric", "change", "lo", "hi"]).to_csv("ivc/results/shift_effects.csv", index=False); print("done", len(J), "runs")
