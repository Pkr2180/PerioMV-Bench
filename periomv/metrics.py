"""Official scoring. Predictions: H_pred (n,72,32) in mm; detections: list per case of (x_mm, y_mm, score)."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from .config import *
from .data import cell

def peaks(h, thr, nms=MATCH_MM):
    out = []; h = h.copy()
    X = (np.arange(GX) + .5) * CELL; Y = (np.arange(GY) + .5) * CELL - NY * VOX / 2
    while len(out) < 12:
        i, j = np.unravel_index(h.argmax(), h.shape)
        if h[i, j] < thr: break
        out.append((X[i], Y[j], float(h[i, j]))); h[((X[:, None] - X[i]) ** 2 + (Y[None] - Y[j]) ** 2) < nms ** 2] = -1
    return out

def match(gt, det, r=MATCH_MM):
    if not gt or not det: return []
    D = np.array([[np.hypot(g[0] - d[0], g[1] - d[1]) for d in det] for g in gt])
    a, b = linear_sum_assignment(np.where(D < r, D, 1e4))
    return [(i, j, D[i, j]) for i, j in zip(a, b) if D[i, j] < r]

def intrabony(H, V, x, y):
    """Vertical depth of the pocket in the crest at (x, y): deepest value within 1 mm minus the shoulder level (25th percentile, 3-5 mm away).
    The same rule reads the true and the predicted map, so a perfect map scores perfectly."""
    X = (np.arange(GX) + .5) * CELL; Y = (np.arange(GY) + .5) * CELL - NY * VOX / 2; r = np.hypot(X[:, None] - x, Y[None] - y)
    a, b = V & (r <= 1), V & (r >= 3) & (r <= 5)
    return float(H[a].max() - np.percentile(H[b], 25)) if a.any() and b.sum() >= 3 else float("nan")

def case_stats(H, V, G, Hp, det):
    """Per-case sufficient statistics, so any aggregate can be bootstrapped over cases."""
    X = (np.arange(GX) + .5) * CELL; Y = (np.arange(GY) + .5) * CELL - NY * VOX / 2
    e = (Hp - H)[V]; near = np.zeros_like(V)
    for x, y, *_ in G: near |= ((X[:, None] - x) ** 2 + (Y[None] - y) ** 2) < MATCH_MM ** 2
    near &= V; en = (Hp - H)[near]
    s = dict(ae=np.abs(e).sum(), se=(e ** 2).sum(), e=e.sum(), w1=(np.abs(e) <= 1).sum(), n=e.size,
             dae=np.abs(en).sum(), de=en.sum(), dn=en.size)
    q = np.array([(intrabony(H, V, x, y), intrabony(Hp, V, x, y)) for x, y, *_ in G]).reshape(-1, 2); q = q[np.isfinite(q).all(1)]; dp = q[:, 0] >= SURGICAL_MM
    s.update(s3=dp.sum(), s3miss=(q[dp, 1] < SURGICAL_MM).sum(), s0=(~dp).sum(), s0over=(q[~dp, 1] >= SURGICAL_MM).sum(), dpe=np.abs(q[:, 1] - q[:, 0]).sum(), dpn=len(q))
    if det is not None:
        m = match(G, det); s.update(gt=len(G), tp=len(m), fp=len(det) - len(m), fn=len(G) - len(m), prox=sum(1 - d / MATCH_MM for *_, d in m))
        hit = {i for i, *_ in m}
        for w in WALLS:
            idx = [i for i, g in enumerate(G) if g[3] == w]; s["gt_" + w] = len(idx); s["tp_" + w] = len(hit & set(idx))
    return s

def aggregate(S):
    t = {k: float(sum(s[k] for s in S)) for k in S[0]}; d = lambda a, b: a / b if b else float("nan")
    r = dict(MAE_mm=d(t["ae"], t["n"]), RMSE_mm=d(t["se"], t["n"]) ** .5, bias_mm=d(t["e"], t["n"]), within1mm=d(t["w1"], t["n"]),
             defect_MAE_mm=d(t["dae"], t["dn"]), defect_bias_mm=d(t["de"], t["dn"]))
    r.update(miss3=d(t["s3miss"], t["s3"]), over3=d(t["s0over"], t["s0"]), depth_MAE_mm=d(t["dpe"], t["dpn"]))
    if "gt" in t:
        p, q = d(t["tp"], t["tp"] + t["fp"]), d(t["tp"], t["gt"])
        r.update(MODA=1 - d(t["fp"] + t["fn"], t["gt"]), MODP=d(t["prox"], t["tp"]), precision=p, recall=q, F1=d(2 * t["tp"], 2 * t["tp"] + t["fp"] + t["fn"]))
        r.update({"recall_" + w: d(t["tp_" + w], t["gt_" + w]) for w in WALLS})
    return r
