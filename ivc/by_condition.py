"""Scores of five networks in every single imaging condition, for Fig. 6. Uses the functions and bootstrap weights of analyse_ivc.py.
python ivc/by_condition.py PRED_DIR [...] -> ivc/results/by_condition.csv and roc_five.csv (operating curves of the same networks, for Fig. 7)"""
import sys, os; sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, pandas as pd; from concurrent.futures import ProcessPoolExecutor
from analyse_ivc import one, m5, auc, NB, N, ALL, SURGICAL_MM
M = ["mv_long", "mv_photo", "mv_attn", "mv_vol", "crest"]
if __name__ == "__main__":
    g = np.random.default_rng(1); W = np.vstack([np.ones((1, N))] + [np.bincount(g.integers(0, N, N), minlength=N)[None] for _ in range(NB)]); R = {}; T = []
    with ProcessPoolExecutor(4) as ex:
        for r, s, o in ex.map(one, [(r, s) for r in M for s in range(3)]): R[r, s] = o
    for r in M:
        for d in ALL:
            q = []
            for s in range(3):
                K, A, D = R[r, s][d]; x = m5(K, W @ A); x["AUROC"] = auc(D[:, 2], D[:, 1] >= SURGICAL_MM, W[:, D[:, 0].astype(int)]); q.append(x)
            for k in q[0]: v = np.mean([x[k] for x in q], 0); T.append((r, d, k, v[0], *np.nanpercentile(v[1:], [2.5, 97.5])))
    T = pd.DataFrame(T, columns=["method", "domain", "metric", "mean", "ci_lo", "ci_hi"]); T.to_csv("ivc/results/by_condition.csv", index=False)
    SH = [d for d in ALL if d not in ("source", "severe")]; roc = []
    for r in M:
        for n, ds in (("source", ["source"]), ("shift_mean", SH), ("severe", ["severe"])):
            Z = [R[r, s][d][2] for s in range(3) for d in ds]
            for c in np.arange(-1, 9.01, .1): roc.append((r, n, c, *np.mean([((z[z[:, 1] >= 3, 2] >= c).mean(), (z[z[:, 1] < 3, 2] >= c).mean()) for z in Z], 0)))
    roc = pd.DataFrame(roc, columns=["method", "domain", "cutoff_mm", "sensitivity", "false_alarm"]); roc.to_csv("ivc/results/roc_five.csv", index=False)
    x = pd.read_csv("ivc/results/roc.csv").merge(roc, on=["method", "domain", "cutoff_mm"]); print("largest difference from roc.csv", abs(x.sensitivity_x - x.sensitivity_y).max(), len(x))
    A = pd.read_csv("ivc/results/all_models.csv").merge(T, on=["method", "domain", "metric"]); print("largest difference from all_models.csv", abs(A.mean_x - A.mean_y).max(), len(A))
    L = pd.read_csv("results/leaderboard.csv").merge(T, on=["method", "domain", "metric"]); print("largest difference from leaderboard.csv", abs(L.mean_x - L.mean_y).max(), len(L))
