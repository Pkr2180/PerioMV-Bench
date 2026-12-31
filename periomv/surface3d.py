"""3D scores of the reconstructed bone surface. Each map is lifted to a surface (x, y, bone height) and compared in 3D with the true one.
  python -m periomv.surface3d      -> results/surface3d.csv, results/surface3d_paired.csv
Added after the main test had been scored; it reads stored predictions and changes no model.
ASSD: average symmetric surface distance (mm). HD95: 95th percentile of surface distances (mm). dice05: share of both surfaces within 0.5 mm of the other.
defASSD: ASSD within 3 mm of a true defect centre. volume: bone missing from a defect (mm3), below the shoulder level used by the 3 mm rule."""
import numpy as np, pandas as pd, glob
from multiprocessing import Pool
from scipy.spatial import cKDTree
from .config import *; from .data import load
X = (np.arange(GX) + .5) * CELL; Y = (np.arange(GY) + .5) * CELL - NY * VOX / 2; XX, YY = np.meshgrid(X, Y, indexing="ij"); M = ["ASSD", "HD95", "dice05", "defASSD", "vol_abs", "vol_true", "vol_pred"]
def points(H, V):
    """Surface points every 0.25 mm: cell centres and midpoints between valid neighbours."""
    P = [np.c_[XX[V], YY[V], H[V]]]
    for a, b in (((slice(0, -1), slice(None)), (slice(1, None), slice(None))), ((slice(None), slice(0, -1)), (slice(None), slice(1, None))), ((slice(0, -1), slice(0, -1)), (slice(1, None), slice(1, None)))):
        k = V[a] & V[b]; P.append(np.c_[(XX[a][k] + XX[b][k]) / 2, (YY[a][k] + YY[b][k]) / 2, (H[a][k] + H[b][k]) / 2])
    return np.concatenate(P)
def volume(H, V, x, y):
    r = np.hypot(XX - x, YY - y); ring = V & (r >= 3) & (r <= 5); k = V & (r < 3)
    return float(np.clip(H[k] - np.percentile(H[ring], 25), 0, None).sum() * CELL ** 2) if ring.sum() > 4 and k.any() else np.nan
def case(T, P, V, defects):
    a, b = points(T, V), points(P, V); da, db = cKDTree(b).query(a)[0], cKDTree(a).query(b)[0]; d = np.r_[da, db]; o = [d.mean(), np.percentile(d, 95), (d <= .5).mean()]
    near = lambda q: np.any([np.hypot(q[:, 0] - x, q[:, 1] - y) <= 3 for x, y, *_ in defects], 0) if defects else np.zeros(len(q), bool)
    e = np.r_[da[near(a)], db[near(b)]]; vt = np.array([volume(T, V, x, y) for x, y, *_ in defects]); vp = np.array([volume(P, V, x, y) for x, y, *_ in defects]); k = ~np.isnan(vt)
    return o + [e.mean() if len(e) else np.nan, np.abs(vt - vp)[k].mean() if k.any() else np.nan, vt[k].mean() if k.any() else np.nan, vp[k].mean() if k.any() else np.nan]
def job(a):
    n, s, d = a; D = load("data", "test_severe") if d == "severe" else load("data", "test", "source"); H = np.load(f"results/preds/{n}_s{s}.npz")["H_" + d].astype(float)
    return n, s, d, np.array([case(D["H"][i].astype(float), H[i], D["valid"][i], D["defects"][i]) for i in range(len(H))])
def main():
    J = [(n, s, d) for n in ("single", "mv3", "mv", "mv_long", "crest") for s in range(3) for d in list(DOMAINS) + ["severe"]]
    with Pool(2) as p: R = {r[:3]: r[3] for r in p.map(job, J)}
    rng = np.random.default_rng(0); B = rng.integers(0, 120, (2000, 120)); S = [d for d in DOMAINS if d != "source"]; T, Q = [], []
    def get(n, dom): ds = S if dom == "shift_mean" else [dom]; return np.mean([[R[n, s, d] for s in range(3)] for d in ds], (0, 1))      # case x metric
    for dom in ["source", "shift_mean", "severe"]:
        for n in ("single", "mv3", "mv", "mv_long", "crest"):
            g = get(n, dom); b = np.nanmean(g[B], 1)
            for j, m in enumerate(M): T.append((n, dom, m, np.nanmean(g[:, j]), *np.percentile(b[:, j], [2.5, 97.5])))
        for a, c in (("single", "mv"), ("mv3", "mv"), ("crest", "mv"), ("crest", "mv_long")):
            g = get(a, dom) - get(c, dom); b = np.nanmean(g[B], 1)
            for j, m in enumerate(M[:5]): Q.append((f"{a} minus {c}", dom, m, np.nanmean(g[:, j]), *np.percentile(b[:, j], [2.5, 97.5])))
    pd.DataFrame(T, columns=["method", "domain", "metric", "mean", "ci_lo", "ci_hi"]).to_csv("results/surface3d.csv", index=False); pd.DataFrame(Q, columns=["comparison", "domain", "metric", "diff", "lo", "hi"]).to_csv("results/surface3d_paired.csv", index=False)
if __name__ == "__main__": main()
