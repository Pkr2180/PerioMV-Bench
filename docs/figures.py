"""All paper figures, drawn from results/*.csv and results/preds. python docs/figures.py"""
import sys; sys.path.insert(0, '.')
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from periomv.config import *; from periomv.data import load
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"], "font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 250})
DN = dict(source="Standard", low_dose="Low dose", plate="Phosphor plate", vendor_lut="Vendor processing", angulation="Angle error", metal="Metal", compound="Compound", severe="Severe disease")
BL, OR, GR, AQ = "#2a78d6", "#eb6834", "#6b6b6b", "#1baf7a"
L = pd.read_csv("results/leaderboard.csv"); P = pd.read_csv("results/paired_comparisons.csv"); g = lambda r, d, k: L[(L.method == r) & (L.domain == d) & (L.metric == k)].iloc[0]
T = load("data", "test", "source", native=True); c = int(np.argmax([len(d) >= 3 and len({x[3] for x in d}) >= 3 for d in T["defects"]])); ext = [0, 36, 8, -8]
save = lambda f, n: (f.savefig(f"docs/fig/{n}.png", bbox_inches="tight", facecolor="white"), plt.close(f))
# 1 overview
f, a = plt.subplots(figsize=(12, 6.3)); a.set_xlim(0, 120); a.set_ylim(0, 63); a.axis("off")
def box(x, y, w, h, t, s, e=GR): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1", fc="white", ec=e, lw=1.6)); a.text(x + w / 2, y + h - 2.6, t, ha="center", va="center", fontsize=12.5, weight="bold"); a.text(x + w / 2, y + (h - 4.4) / 2, s, ha="center", va="center", fontsize=11.5, linespacing=1.25)
def arr(x0, y0, x1, y1): a.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.5))
a.text(0, 61, "a  Benchmark", fontsize=14, weight="bold"); a.text(0, 29, "b  CrestRay-Net", fontsize=14, weight="bold")
top = [("3D phantom", "Teeth, bone,\nintrabony defects,\n0.125 mm voxels"), ("X-ray physics", "Cone beam, 5 angles,\nblur, scatter, noise,\nseven conditions"), ("Five radiographs", "Same patient,\ndifferent angles,\n0.125 mm pixels"), ("Exact answers", "Bone-loss map,\ndefect positions,\nsix-site chart"), ("Scoring", "Whole map,\ninside defects,\n3 mm threshold")]
for i, (t, s) in enumerate(top):
    box(1 + i * 24, 37, 20, 18, t, s)
    if i < 4: arr(21.8 + i * 24, 46, 24.4 + i * 24, 46)
bot = [("Dual-contrast\nstem", "Raw and locally\nnormalised\nimage"), ("Weighted\nray fusion", "Every map point\nreads all five\nradiographs"), ("Height\ndistribution", "Probability of\ncrest height;\nuncertainty"), ("Crest tracing", "Re-reads images\nalong predicted\ncrest"), ("Coupled\noutputs", "Bone-loss map\nand defect\npositions")]
for i, (t, s) in enumerate(bot):
    x = 1 + i * 24; a.add_patch(FancyBboxPatch((x, 5), 20, 20, boxstyle="round,pad=0.3,rounding_size=1", fc="white", ec=OR, lw=1.6)); a.text(x + 10, 20.6, t, ha="center", va="center", fontsize=12.5, weight="bold"); a.text(x + 10, 10.6, s, ha="center", va="center", fontsize=11.5, linespacing=1.25)
    if i < 4: arr(x + 20.8, 15, x + 23.4, 15)
a.text(60, 1, "Training only: assumed beam angles are perturbed and image appearance is randomised", ha="center", fontsize=11.5, style="italic"); save(f, "fig1")
# 2 one case
f = plt.figure(figsize=(12, 7.4)); G = f.add_gridspec(3, 20, height_ratios=[1.45, 1, 1], hspace=.42, wspace=.6)
for k in range(5): a = f.add_subplot(G[0, 4 * k:4 * k + 4]); a.imshow(T["images"][c, k], cmap="gray"); a.axis("off"); a.set_title(f"View {k+1} ({VIEWS[k][0]:.0f}°, {VIEWS[k][1]:.0f}°)", fontsize=12)
Z = {r: np.load(f"results/preds/{r}_s0.npz")["H_source"][c].astype(float) for r in ("single", "mv_long", "crest")}
for k, (h, t) in enumerate([(T["H"][c], "Exact answer"), (Z["single"], "1 view"), (Z["mv_long"], "5 views, compute-matched baseline"), (Z["crest"], "5 views, CrestRay-Net")]):
    a = f.add_subplot(G[1 + k // 2, 9 * (k % 2):9 * (k % 2) + 8]); im = a.imshow(np.where(T["valid"][c], h, np.nan).T, extent=ext, cmap="viridis", vmin=0, vmax=10, interpolation="nearest"); a.set_title(t, fontsize=12)
    for x, y, *_ in T["defects"][c]: a.plot(x, y, "o", mfc="none", color="white", ms=13, mew=2.6); a.plot(x, y, "o", mfc="none", color="#d03b3b", ms=13, mew=1.4)
    if k % 2 == 0: a.set_ylabel("Buccolingual (mm)")
    if k > 1: a.set_xlabel("Mesiodistal (mm)")
f.colorbar(im, cax=f.add_axes([.85, .14, .013, .38]), label="Bone loss (mm)"); save(f, "fig2")
# 3 conditions
f, ax = plt.subplots(2, 4, figsize=(12, 4.9))
for a, d in zip(ax.flat, list(DOMAINS) + ["severe"]):
    I = load("data", "test_severe", native=True)["images"][c] if d == "severe" else load("data", "test", d, native=True)["images"][c]; a.imshow(I[0], cmap="gray"); a.set_title(DN[d]); a.axis("off")
f.tight_layout(); save(f, "fig3")
# 4 performance by condition
SR = [("mv", "Baseline", GR, "o"), ("mv_long", "Baseline, compute-matched", BL, "s"), ("mv_photo", "Baseline + appearance augmentation", AQ, "^"), ("crest", "CrestRay-Net", OR, "D")]
f, ax = plt.subplots(1, 3, figsize=(12.5, 5.4), sharey=True); dl = list(DN)
for a, k, t, m in zip(ax, ("MAE_mm", "defect_MAE_mm", "miss3"), ("Whole-map error (mm)", "Error inside defects (mm)", "Surgical-depth defects missed (%)"), (1, 1, 100)):
    for j, (r, n, col, mk) in enumerate(SR):
        q = [g(r, d, k) for d in dl]; a.errorbar([x["mean"] * m for x in q], np.arange(8) + (j - 1.5) * .18, xerr=[[(x["mean"] - x.ci_lo) * m for x in q], [(x.ci_hi - x["mean"]) * m for x in q]], fmt=mk, color=col, ms=6.5, lw=1.3, label=n)
    a.set_yticks(range(8), [DN[d] for d in dl]); a.set_xlabel(t); a.grid(axis="x", alpha=.25); a.set_xlim(0); a.axhline(6.5, color="#999999", lw=.8, ls=":")
ax[0].invert_yaxis(); h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, ncol=4, loc="lower center", frameon=False, bbox_to_anchor=(.5, -.05)); f.tight_layout(); save(f, "fig6")
# 5 average map score against missed defects
f, a = plt.subplots(figsize=(8.6, 5.2)); full = {"mv": "Baseline", "mv_long": "Baseline, compute-matched", "mv_photo": "Baseline + appearance aug.", "mv_mixstyle": "Baseline + MixStyle", "mv_xview": "Baseline + cross-view mixing", "crest": "CrestRay-Net", "crest_no_aug": "CrestRay-Net without augmentation", "crest_no_norm": "", "crest_no_rel": "", "crest_no_dist": "", "crest_no_trace": "CrestRay-Net without tracing"}
off = {"mv": (8, -4), "mv_long": (8, 4), "mv_photo": (-8, -14), "mv_mixstyle": (8, 4), "mv_xview": (8, -12), "crest": (8, 4), "crest_no_aug": (8, -10), "crest_no_trace": (8, -4)}
for r, n in full.items():
    x, y = g(r, "shift_mean", "MAE_mm")["mean"], 100 * g(r, "shift_mean", "miss3")["mean"]; cr = r.startswith("crest"); a.plot(x, y, "D" if cr else "o", color=OR if cr else GR, ms=9, mec="white", mew=1)
    if n: a.annotate(n, (x, y), xytext=off[r], textcoords="offset points", fontsize=11, ha="right" if r in ("mv_photo",) else "left")
a.set_xlim(.27, .46); a.set_ylim(0, 50); a.set_xlabel("Whole-map error, mean of six shifts (mm)"); a.set_ylabel("Surgical-depth defects missed (%)"); a.grid(alpha=.25); f.tight_layout(); save(f, "fig5")
# 6 ablation
f, ax = plt.subplots(1, 3, figsize=(12.5, 4.1), sharey=True); nm = [("trace", "Crest tracing"), ("aug", "Training augmentation"), ("norm", "Dual-contrast stem"), ("dist", "Height distribution"), ("rel", "Learned view weights")]
for a, k, t, m in zip(ax, ("MAE_mm", "defect_MAE_mm", "miss3"), ("Change in whole-map error (mm)", "Change in error inside defects (mm)", "Change in missed defects (points)"), (1, 1, 100)):
    for j, (dn, col, mk, lb) in enumerate([("source", BL, "o", "Standard images"), ("mean of 6 shifts", OR, "D", "Mean of six shifts")]):
        q = [P[(P.comparison == f"crest_no_{p} minus crest, {dn}") & (P.metric == k)].iloc[0] for p, _ in nm]; a.errorbar([x["diff"] * m for x in q], np.arange(5) + (j - .5) * .26, xerr=[[(x["diff"] - x.lo) * m for x in q], [(x.hi - x["diff"]) * m for x in q]], fmt=mk, color=col, ms=7, lw=1.4, label=lb)
    a.axvline(0, color="#333333", lw=1); a.set_yticks(range(5), ["Without " + n[0].lower() + n[1:] for _, n in nm]); a.set_xlabel(t); a.grid(axis="x", alpha=.25)
ax[0].invert_yaxis(); h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, ncol=2, loc="lower center", frameon=False, bbox_to_anchor=(.5, -.07)); f.tight_layout(); save(f, "fig7")
# 7 budgets
f, ax = plt.subplots(1, 2, figsize=(11.5, 4.2)); S = [("Baseline", GR, "o", ["mv_n12", "mv_n48", "mv"]), ("CrestRay-Net", OR, "D", ["crest_n12", "crest_n48", "crest"]), ("CrestRay-Net + unlabelled images", BL, "s", ["crest_n12_semi", "crest_n48_semi"])]
def ln(a, rs, col, mk, lb): q = [g(r, "source", "defect_MAE_mm") for r in rs]; a.errorbar(range(len(q)), [x["mean"] for x in q], yerr=[[x["mean"] - x.ci_lo for x in q], [x.ci_hi - x["mean"] for x in q]], fmt=mk + "-", color=col, lw=1.8, ms=7, label=lb)
ln(ax[0], ["single", "mv3", "mv"], GR, "o", "Baseline"); ax[0].set_xticks(range(3), ["1", "3", "5"]); ax[0].set_xlabel("X-ray angles used")
for lb, col, mk, rs in S: ln(ax[1], rs, col, mk, lb)
ax[1].set_xticks(range(3), ["12", "48", "480"]); ax[1].set_xlabel("Labelled training cases"); ax[1].legend(frameon=False)
for a in ax: a.set_ylim(0); a.set_ylabel("Error inside defects (mm)"); a.grid(axis="y", alpha=.25)
f.tight_layout(); save(f, "fig8")
