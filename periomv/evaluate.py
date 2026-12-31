"""Official scorer.  python -m periomv.evaluate --pred my_preds.npz --data data --out my_scores.json
Submission npz: for every domain d in {source, low_dose, plate, vendor_lut, angulation, metal, compound, severe}
  H_<d>  float (120,72,32)  predicted bone loss in mm below the CEJ plane
  P_<d>  float (120,72,32)  defect heatmap in [0,1]   (omit all P_ arrays, or set thr=-1, to skip detection)
  thr    float              detection threshold, chosen on the validation split"""
import argparse, json, numpy as np
from .config import *; from .data import load; from .metrics import *
ALL = list(DOMAINS) + ["severe"]
def dom(root, d): return load(root, "test_severe") if d == "severe" else load(root, "test", d)
def stats(D, H, P, thr):
    use = P is not None and thr >= 0
    return [case_stats(D["H"][i], D["valid"][i], D["defects"][i], H[i], peaks(P[i], thr) if use else None) for i in range(len(H))]
def boot(S, n=1000, seed=0):
    g = np.random.default_rng(seed); K = list(S[0]); A = np.array([[s[k] for k in K] for s in S], float)
    out = [aggregate([dict(zip(K, A[g.integers(0, len(A), len(A))].sum(0)))]) for _ in range(n)]
    return {k: [float(np.nanpercentile([o[k] for o in out], q)) for q in (2.5, 97.5)] for k in out[0]}
def main():
    a = argparse.ArgumentParser(); a.add_argument("--pred"); a.add_argument("--data", default="data"); a.add_argument("--out", default="scores.json"); a = a.parse_args()
    z = np.load(a.pred); thr = float(z["thr"]) if "thr" in z else -1.; R = {}
    for d in ALL:
        H = z["H_" + d].astype(np.float32); D = dom(a.data, d); assert H.shape == D["H"].shape and np.isfinite(H).all(), f"bad H_{d}"
        P = z["P_" + d].astype(np.float32) if "P_" + d in z else None
        S = stats(D, H, P, thr); R[d] = dict(score=aggregate(S), ci95=boot(S))
        print(d.ljust(11), " ".join(f"{k}={v:.3f}" for k, v in R[d]["score"].items() if k in ("MAE_mm", "defect_MAE_mm", "MODA", "MODP", "precision", "recall")))
    sh = [d for d in ALL if d not in ("source", "severe")]
    R["shift_mean"] = {k: float(np.mean([R[d]["score"][k] for d in sh])) for k in R["source"]["score"]}
    json.dump(R, open(a.out, "w"), indent=1)
if __name__ == "__main__": main()
