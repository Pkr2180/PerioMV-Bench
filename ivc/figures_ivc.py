"""Figures of the journal version, drawn from result files and stored predictions. python ivc/figures_ivc.py [numbers]"""
import sys, os, shutil; sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.patches import FancyBboxPatch
from periomv.config import *; from periomv.data import load
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif"], "mathtext.fontset": "stix", "font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
O = "ivc/fig"; want = [int(a) for a in sys.argv[1:]] or list(range(1, 11)); DN = dict(source="Standard", low_dose="Low dose", plate="Phosphor plate", vendor_lut="Vendor processing", angulation="Angle error", metal="Metal", compound="Compound", severe="Severe disease")
BL, OR, GR, AQ, PU, YE = "#2a78d6", "#eb6834", "#6b6b6b", "#1baf7a", "#7a4fc0", "#b58900"
def save(f, n): f.savefig(f"{O}/Figure_{n}.png", dpi=300, bbox_inches="tight", facecolor="white"); f.savefig(f"{O}/Figure_{n}.pdf", dpi=300, bbox_inches="tight", facecolor="white"); plt.close(f); print("figure", n, flush=True)
A = pd.concat([pd.read_csv("ivc/results/all_models.csv"), pd.read_csv("ivc/results/by_condition.csv")]); P = pd.read_csv("results/paired_comparisons.csv"); L = pd.read_csv("results/leaderboard.csv")
def g(r, d, k):
    """published table first; added models, AUROC and nothing else from the added table"""
    q = L[(L.method == r) & (L.domain == d) & (L.metric == k)]; q = q if len(q) else A[(A.method == r) & (A.domain == d) & (A.metric == k)]; return q.iloc[0]
S = ("source", "test"); T = None
def case():
    global T
    if T is None: T = load("data", "test", "source", native=True)
    return int(np.argmax([len(d) >= 3 and len({x[3] for x in d}) >= 3 for d in T["defects"]]))
if 1 in want:
    c = case(); f, a = plt.subplots(figsize=(13, 8.6)); a.set_xlim(0, 130); a.set_ylim(0, 86); a.axis("off")
    def box(x, y, w, h, t, s, e=GR, fs=10.5, low=True): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.8", fc="white", ec=e, lw=1.5)); a.text(x + w / 2, y + h - 1.6, t, ha="center", va="top", fontsize=11.5, weight="bold", linespacing=1.1); a.text(x + w / 2, y + 1.3 if low else y + (h - 5) / 2, s, ha="center", va="bottom" if low else "center", fontsize=fs, linespacing=1.35)
    def arr(x0, y0, x1, y1, col="#333333", ls="-"): a.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.5, ls=ls, shrinkA=0, shrinkB=0))
    def img(I, x, y, w, h, **k): a.imshow(I, extent=(x, x + w, y, y + h), aspect="auto", zorder=3, **k)
    a.text(0, 84, "(a) PerioMV-Bench", fontsize=13.5, weight="bold"); a.text(0, 42.5, "(b) CrestRay-Net", fontsize=13.5, weight="bold")
    box(1, 50, 24, 30, "Voxel phantom", "attenuation field $\\mu(\\mathbf{r})$\n$384\\times128\\times256$, 0.125 mm\nteeth, bone, defects of 4 types")
    from periomv.phantom import make_phantom; from periomv.generate import SPLITS
    ph = make_phantom(np.random.default_rng(SPLITS["test"][1] + c), False); img(np.clip(ph["mu"][48:336, 64, 24:216].T, 0, 2.4), 4, 61.5, 18, 12, cmap="gray", origin="upper")
    box(31, 50, 25, 30, "Image formation", "Eqs. (2)–(4): five beams,\nseven conditions; dose, blur,\nscatter, display, angle, metal")
    for k in range(5): img(T["images"][c, k], 32.3 + 3.1 * k, 70.2 - 2.1 * k, 10.5, 6.2, cmap="gray", origin="upper"); a.add_patch(plt.Rectangle((32.3 + 3.1 * k, 70.2 - 2.1 * k), 10.5, 6.2, fill=False, ec="white", lw=.8, zorder=4))
    box(62, 50, 27, 30, "Exact reference", "crest map $H$ ($72\\times32$, 0.5 mm),\ndefect list with wall type,\nsix-site chart"); img(np.where(T["valid"][c], T["H"][c], np.nan).T, 64, 62, 23, 11.5, cmap="viridis", vmin=0, vmax=10, origin="upper")
    box(95, 50, 34, 30, "Scoring", "whole map: MAE, RMSE\nnear defects: MAE within 2 mm\ndetection: MODA, MODP at 2 mm\n3D surface: ASSD, HD95, volume\n3 mm rule: miss rate, false-alarm\nrate and AUROC of depth", fs=11.5, low=False)
    arr(25.4, 65, 30.6, 65); a.annotate("", (75.5, 80.3), (13, 80.3), arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.3, connectionstyle="arc3,rad=-0.05")); arr(89.4, 65, 94.6, 65)
    X = [(0.5, 19.5, "Dual-contrast\nstem", "$I_v$ and locally\nstandardised $\\tilde I_v$,\nshared encoder,\n17 channels"), (24.5, 23, "Weighted ray fusion", "lattice $36\\times16\\times14$,\n1 mm; softmax weights\n$w_v$; weighted mean\nand variance, Eqs. (7), (8)"), (52, 22, "Ground-plane\ndecoder and head", "dilated convolutions;\n$p_k(x,y)$ over 27\nheights, Eq. (9)"), (78.5, 24.5, "Crest tracing", "re-sample all views at\n$z=\\hat H+\\Delta$, 0.5 mm grid,\nresidual update of $p_k$,\nEq. (10)"), (107.5, 22, "Coupled outputs", "$\\hat H$, uncertainty $\\hat\\sigma$,\ndefect heat map from\n$\\hat H$ and its local\ndepression")]
    for x, w, t, s in X: box(x, 17, w, 21, t, s, OR, 11, False)
    for (x, w, *_), (x2, *_) in zip(X, X[1:]): arr(x + w + .4, 27, x2 - .4, 27)
    a.plot([10, 10, 90], [16.6, 11, 11], color=OR, lw=1.5, ls="--"); arr(90, 11, 90, 16.5, OR, "--"); a.text(50, 11.8, "image features read a second time along the predicted crest", ha="center", fontsize=11, style="italic"); a.text(65, 6, "Training only: assumed beam angles perturbed, image appearance randomised", ha="center", fontsize=11)
    a.set_xlim(0, 130); a.set_ylim(4, 86); save(f, 1)
if 2 in want:
    c = case(); f = plt.figure(figsize=(12, 7.4)); G = f.add_gridspec(3, 20, height_ratios=[1.45, 1, 1], hspace=.42, wspace=.6)
    for k in range(5): a = f.add_subplot(G[0, 4 * k:4 * k + 4]); a.imshow(T["images"][c, k], cmap="gray"); a.axis("off"); a.set_title(f"View {k+1} ({VIEWS[k][0]:.0f}°, {VIEWS[k][1]:.0f}°)", fontsize=12)
    Z = {r: np.load(f"results/preds/{r}_s0.npz")["H_source"][c].astype(float) for r in ("single", "mv_long", "crest")}
    for k, (h, t) in enumerate([(T["H"][c], "Reference"), (Z["single"], "Baseline, 1 view"), (Z["mv_long"], "Baseline, 5 views, compute-matched"), (Z["crest"], "CrestRay-Net, 5 views")]):
        a = f.add_subplot(G[1 + k // 2, 9 * (k % 2):9 * (k % 2) + 8]); im = a.imshow(np.where(T["valid"][c], h, np.nan).T, extent=[0, 36, 8, -8], cmap="viridis", vmin=0, vmax=10, interpolation="nearest"); a.set_title(t, fontsize=12)
        for x, y, *_ in T["defects"][c]: a.plot(x, y, "o", mfc="none", color="white", ms=13, mew=2.6); a.plot(x, y, "o", mfc="none", color="#d03b3b", ms=13, mew=1.4)
        if k % 2 == 0: a.set_ylabel("Buccolingual (mm)")
        if k > 1: a.set_xlabel("Mesiodistal (mm)")
    f.colorbar(im, cax=f.add_axes([.85, .14, .013, .38]), label="Bone loss (mm)"); save(f, 2)
if 3 in want:
    c = case(); f, ax = plt.subplots(2, 4, figsize=(12, 4.9))
    for a, d in zip(ax.flat, list(DOMAINS) + ["severe"]): I = load("data", "test_severe", native=True)["images"][c] if d == "severe" else load("data", "test", d, native=True)["images"][c]; a.imshow(I[0], cmap="gray"); a.set_title(DN[d]); a.axis("off")
    f.tight_layout(); save(f, 3)
if 4 in want: shutil.copy("docs/fig/fig4.png", f"{O}/Figure_4.png")
NM = [("mv_long", "Baseline, compute-matched", BL, "s"), ("mv_photo", "Baseline + appearance augmentation", AQ, "^"), ("mv_attn", "Attention fusion", PU, "v"), ("mv_vol", "Volume fusion", YE, "P"), ("crest", "CrestRay-Net", OR, "D")]
if 5 in want:
    f, ax = plt.subplots(1, 2, figsize=(13, 5.4)); full = {"mv": "Baseline", "mv_long": "Compute-matched", "mv_photo": "Appearance aug.", "mv_mixstyle": "MixStyle", "mv_xview": "Cross-view mixing", "mv_attn": "Attention fusion", "mv_vol": "Volume fusion", "crest": "CrestRay-Net", "crest_no_aug": "− augmentation", "crest_no_norm": "− stem", "crest_no_rel": "− view weights", "crest_no_dist": "− distribution", "crest_no_trace": "− tracing"}
    for a, k, yl, m in zip(ax, ("miss3", "AUROC"), ("Deep defects missed (%)", "AUROC of predicted depth"), (100, 1)):
        q = [(g(r, "shift_mean", "MAE_mm")["mean"], m * g(r, "shift_mean", k)["mean"], n, r) for r, n in full.items() if len(A[(A.method == r) & (A.metric == "AUROC")])]; used = []
        for x, y, n, r in q: a.plot(x, y, "D" if r.startswith("crest") else "v" if r in ("mv_attn", "mv_vol") else "o", color=OR if r.startswith("crest") else PU if r in ("mv_attn", "mv_vol") else GR, ms=8, mec="white", mew=1)
        a.margins(.16); f.canvas.draw(); boxes = [a.transData.transform((x, y)) for x, y, *_ in q]
        for i, (x, y, n, r) in enumerate(q):
            px, py = boxes[i]; w = len(n) * 6.0; best = None                         # place each label where it overlaps least
            for dx, dy, ha in ((8, -4, "left"), (-8, -4, "right"), (0, 9, "center"), (0, -17, "center"), (8, 9, "left"), (-8, 9, "right"), (8, -17, "left"), (-8, -17, "right"), (14, 20, "left"), (-14, -28, "right"), (14, -28, "left"), (-14, 20, "right")):
                X0_ = px + dx - (0 if ha == "left" else w if ha == "right" else w / 2); R = (X0_, py + dy - 3, X0_ + w, py + dy + 11); bad = sum(max(0, min(R[2], u[2]) - max(R[0], u[0])) * max(0, min(R[3], u[3]) - max(R[1], u[1])) for u in used + [(bx - 6, by - 6, bx + 6, by + 6) for j, (bx, by) in enumerate(boxes) if j != i]) + .02 * (abs(dx) + abs(dy)); bad += 1e4 * (R[2] > a.bbox.x1 + 60 or R[0] < a.bbox.x0)
                if best is None or bad < best[0]: best = (bad, dx, dy, ha, R)
            fix = {("− distribution", "miss3"): (0, -17, "center"), ("− stem", "miss3"): (-4, 9, "center"), ("CrestRay-Net", "miss3"): (6, -16, "left"), ("− view weights", "miss3"): (10, -4, "left"), ("− distribution", "AUROC"): (-6, 9, "center"), ("− stem", "AUROC"): (-2, -17, "center"), ("CrestRay-Net", "AUROC"): (9, 3, "left"), ("− view weights", "AUROC"): (10, -2, "left"), ("− augmentation", "AUROC"): (10, -8, "left")}.get((n, "AUROC" if "AUROC" in yl else "miss3"))   # crowded cluster, set by hand
            if fix: best = (0, *fix, best[4])
            used.append(best[4]); a.annotate(n, (x, y), xytext=best[1:3], textcoords="offset points", fontsize=10, ha=best[3])
        a.set_xlabel("Whole-map error, mean of six shifts (mm)"); a.set_ylabel(yl); a.grid(alpha=.25)
    ax[0].set_title("(a)", loc="left", weight="bold"); ax[1].set_title("(b)", loc="left", weight="bold"); f.tight_layout(); save(f, 5)
if 6 in want:
    f, ax = plt.subplots(1, 4, figsize=(14.5, 6), sharey=True); dl = list(DN)
    for a, k, t, m in zip(ax, ("MAE_mm", "defect_MAE_mm", "miss3", "AUROC"), ("Whole-map error (mm)", "Error inside defects (mm)", "Deep defects missed (%)", "AUROC of predicted depth"), (1, 1, 100, 1)):
        for j, (r, n, col, mk) in enumerate(NM): q = [g(r, d, k) for d in dl]; a.errorbar([x["mean"] * m for x in q], np.arange(8) + (j - 2) * .15, xerr=[[(x["mean"] - x.ci_lo) * m for x in q], [(x.ci_hi - x["mean"]) * m for x in q]], fmt=mk, color=col, ms=5.5, lw=1.2, label=n)
        a.set_yticks(range(8), [DN[d] for d in dl]); a.set_xlabel(t); a.grid(axis="x", alpha=.25); a.axhline(6.5, color="#999999", lw=.8, ls=":")
        a.set_xlim(*((.4, 1) if k == "AUROC" else (0, None)))
    ax[0].invert_yaxis(); h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, ncol=5, loc="lower center", frameon=False, bbox_to_anchor=(.5, -.045), fontsize=11); f.tight_layout(); save(f, 6)
if 7 in want:
    Q = pd.read_csv("ivc/results/roc_five.csv"); f, ax = plt.subplots(1, 3, figsize=(12.5, 4.5), sharey=True)
    for a, (d, t) in zip(ax, (("source", "(a) Standard"), ("shift_mean", "(b) Mean of six shifts"), ("severe", "(c) Severe disease"))):
        a.plot([0, 100], [0, 100], color="#bbbbbb", lw=1, ls=":")
        for r, n, col, mk, ls, ty in (("mv_long", "Baseline, compute-matched", BL, "s", "--", 4), ("mv_vol", "Volume fusion", YE, "P", "-.", 12), ("crest", "CrestRay-Net", OR, "D", "-", 20)): q = Q[(Q.method == r) & (Q.domain == d)]; p = q[np.isclose(q.cutoff_mm, 3)].iloc[0]; a.plot(100 * q.false_alarm, 100 * q.sensitivity, color=col, lw=2, ls=ls, label=f"{n}"); a.plot(100 * p.false_alarm, 100 * p.sensitivity, mk, color=col, ms=10, mec="white", mew=1.2); a.text(97, ty, f"AUROC {g(r, d, 'AUROC')['mean']:.2f}", color=col, ha="right", fontsize=12)
        a.set_title(t, loc="left", fontsize=12.5, weight="bold"); a.set_xlabel("Shallow defects read as deep (%)"); a.grid(alpha=.25); a.set_xlim(0, 100); a.set_ylim(0, 101)
    ax[0].set_ylabel("Deep defects read as deep (%)"); h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, ncol=3, loc="lower center", frameon=False, bbox_to_anchor=(.5, -.06)); f.tight_layout(); save(f, 7)
if 8 in want:
    f, ax = plt.subplots(1, 4, figsize=(14.5, 4.1), sharey=True); nm = [("trace", "crest tracing"), ("aug", "training augmentation"), ("norm", "dual-contrast stem"), ("dist", "height distribution"), ("rel", "learned view weights")]
    for a, k, t, m in zip(ax, ("MAE_mm", "defect_MAE_mm", "MODA", "miss3"), ("Whole-map error (mm)", "Error inside defects (mm)", "MODA", "Deep defects missed (points)"), (1, 1, 1, 100)):
        for j, (dn, col, mk, lb) in enumerate([("source", BL, "o", "Standard images"), ("mean of 6 shifts", OR, "D", "Mean of six shifts")]): q = [P[(P.comparison == f"crest_no_{p} minus crest, {dn}") & (P.metric == k)].iloc[0] for p, _ in nm]; a.errorbar([x["diff"] * m for x in q], np.arange(5) + (j - .5) * .26, xerr=[[(x["diff"] - x.lo) * m for x in q], [(x.hi - x["diff"]) * m for x in q]], fmt=mk, color=col, ms=7, lw=1.4, label=lb)
        a.axvline(0, color="#333333", lw=1); a.set_yticks(range(5), ["Without " + n for _, n in nm]); a.set_xlabel("Change in " + (t if t == "MODA" else t[0].lower() + t[1:])); a.grid(axis="x", alpha=.25)
    ax[0].invert_yaxis(); h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, ncol=2, loc="lower center", frameon=False, bbox_to_anchor=(.5, -.07)); f.tight_layout(); save(f, 8)
if 9 in want:
    f, ax = plt.subplots(1, 2, figsize=(11.5, 4.2)); SS = [("Baseline", GR, "o", ["mv_n12", "mv_n48", "mv"]), ("CrestRay-Net", OR, "D", ["crest_n12", "crest_n48", "crest"]), ("CrestRay-Net + unlabelled images", BL, "s", ["crest_n12_semi", "crest_n48_semi"])]
    def ln(a, rs, col, mk, lb): q = [g(r, "source", "defect_MAE_mm") for r in rs]; a.errorbar(range(len(q)), [x["mean"] for x in q], yerr=[[x["mean"] - x.ci_lo for x in q], [x.ci_hi - x["mean"] for x in q]], fmt=mk + "-", color=col, lw=1.8, ms=7, label=lb)
    ln(ax[0], ["single", "mv3", "mv"], GR, "o", "Baseline"); ax[0].set_xticks(range(3), ["1", "3", "5"]); ax[0].set_xlabel("Projection angles used")
    for lb, col, mk, rs in SS: ln(ax[1], rs, col, mk, lb)
    ax[1].axhline(g("mv_sixsite", "source", "defect_MAE_mm")["mean"], color="#444444", lw=1.2, ls=":", label="Baseline, charts only"); ax[1].set_xticks(range(3), ["12", "48", "480"]); ax[1].set_xlabel("Labelled training cases"); ax[1].legend(frameon=False, fontsize=11)
    for a, t in zip(ax, ("(a)", "(b)")): a.set_ylim(0); a.set_ylabel("Error inside defects (mm)"); a.grid(axis="y", alpha=.25); a.set_title(t, loc="left", weight="bold")
    f.tight_layout(); save(f, 9)
if 10 in want: shutil.copy("docs/fig/fig9.png", f"{O}/Figure_10.png")
