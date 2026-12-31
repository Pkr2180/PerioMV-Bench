"""Numbers of Section 5.8 from the stored realism measurements. python ivc/realism_numbers.py"""
import json, numpy as np, pandas as pd
D = "docs/realism/"; J = {k: np.array(v, float) for k, v in json.load(open(D + "rbl2.json")).items()}; o = []
for k, x in J.items(): o += [(k, "median_loss", np.median(x)), (k, "below15", 100 * (x < 15).mean()), (k, "third_or_more", 100 * (x >= 33.3).mean()), (k, "sites", len(x))]
def ks(a, b): g = np.sort(np.r_[a, b]); return np.abs(np.searchsorted(np.sort(a), g, "right") / len(a) - np.searchsorted(np.sort(b), g, "right") / len(b)).max()
o += [("test_vs_held", "ks", ks(J["test"], J["held"])), ("fit_vs_held", "ks", ks(J["fit"], J["held"]))]
S = pd.read_csv(D + "sim2_roi.csv"); S = S[S.dom == "source"]
for n, q in (("denpar", pd.read_csv(D + "denpar_roi3.csv")), ("clinic", pd.read_csv(D + "rvg_roi.csv")), ("sim", S)):
    q = q.dropna(subset=["bone"]); o += [(n, "bone", q.bone.median()), (n, "bone_min", q.bone.min()), (n, "bone_max", q.bone.max()), (n, "texture", q.texture.median()), (n, "root", q.root.median()), (n, "films", len(q))]
r = pd.DataFrame(o, columns=["set", "measure", "value"]); r.to_csv("ivc/results/realism.csv", index=False); print(r.round(3).to_string())
