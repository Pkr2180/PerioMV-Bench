"""Three-dimensional view of one reconstruction, from stored predictions. python docs/figure3d.py  (needs pyvista)
Bone height comes from the exact map or from a model. Teeth and the outer jaw outline are the simulator's own and are drawn for orientation; no model predicts them."""
import sys; sys.path.insert(0, '.')
import numpy as np, pandas as pd, pyvista as pv, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, Normalize, LinearSegmentedColormap; from matplotlib.cm import ScalarMappable
from scipy.ndimage import distance_transform_edt, map_coordinates, gaussian_filter
from periomv.config import *; from periomv.data import load; from periomv.phantom import make_phantom, _tooth
from periomv.generate import SPLITS
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman"], "font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
T = load("data", "test", "source"); c = int(np.argmax([len(d) >= 3 and len({x[3] for x in d}) >= 3 for d in T["defects"]]))   # same fixed rule as Figure 2
ph = make_phantom(np.random.default_rng(SPLITS["test"][1] + c), False); assert np.allclose(ph["H"], T["H"][c], atol=.02)
P = {n: np.load(f"results/preds/{n}_s0.npz")["H_source"][c].astype(float) for n in ("single", "mv3", "mv_long", "crest")}
V = T["valid"][c]; TR = T["H"][c].astype(float); cases = [("Exact answer", TR), ("1 angle", P["single"]), ("3 angles", P["mv3"]), ("5 angles, baseline*", P["mv_long"]), ("5 angles, CrestRay-Net", P["crest"])]
x = X0 + (np.arange(FX) + .5) * VF; y = (np.arange(FY) + .5) * VF - FY * VF / 2; z = Z0 + (np.arange(FZ) + .5) * VF
vol = np.zeros((FX, FY, FZ), bool); a, b = np.zeros_like(vol), np.zeros_like(vol)
for t in ph["teeth"]: _tooth(t, x, y, z, vol, a, b)
i0 = int(-X0 / VF); s = 2; sl = (slice(i0, i0 + int(NX * VOX / VF), s), slice(0, FY, s), slice(0, FZ, s)); tooth = vol[sl]; xs, ys, zs = x[sl[0]], y[sl[1]], z[sl[2]] - Z_CEJ
BOT = 13.0; h = VF * s
def mesh(field, level=0.):
    f = np.pad(field, 1, constant_values=-1.); g = pv.ImageData(dimensions=f.shape, spacing=(h, h, h), origin=(xs[0] - h, ys[0] - h, zs[0] - h)); g["f"] = f.ravel(order="F"); return g.contour([level], scalars="f")
def fill(M): i = distance_transform_edt(~V, return_distances=False, return_indices=True); return M[tuple(i)]
def at(M, px, py): return map_coordinates(fill(M), [np.clip(px / CELL - .5, 0, GX - 1), np.clip((py + NY * VOX / 2) / CELL - .5, 0, GY - 1)], order=1)
def bone(M):
    Hh = at(M, *np.meshgrid(xs, ys, indexing="ij")); Z = zs[None, None, :]; q = np.minimum(np.clip(Z - Hh[..., None], -1, 1), np.clip(BOT - Z, -1, 1)); q = np.minimum(q, np.clip(ph["half"] - np.abs(ys), -1, 1)[None, :, None])
    return mesh(np.minimum(q, np.clip(gaussian_filter(np.where(tooth, -1., 1.), .7) + .25, -1, 1)))
teeth = mesh(gaussian_filter(np.where(tooth, 1., -1.), .8)); teeth.points[:, 2] *= -1
CB = np.array([.93, .88, .78]); ER = LinearSegmentedColormap.from_list("e", ["#1f5fb4", "#8db8ea", "#ede3cf", "#f0a07e", "#b8321f"]); en = TwoSlopeNorm(0, -3, 3); LOSS = plt.get_cmap("viridis"); ln = Normalize(0, 10)
def shot(M, mode, w=900, hh=620):
    m = bone(M); p = m.points.copy(); top = np.abs(p[:, 2] - at(M, p[:, 0], p[:, 1])) < .45; col = np.tile(CB, (len(p), 1)); v = at(M, p[:, 0], p[:, 1]); col[top] = (LOSS(ln(v)) if mode == "loss" else ER(en(v - at(TR, p[:, 0], p[:, 1]))))[top, :3]
    m.points[:, 2] *= -1; m["c"] = (col * 255).astype(np.uint8); m = m.compute_normals(auto_orient_normals=True, consistent_normals=True, split_vertices=False); pl = pv.Plotter(off_screen=True, window_size=(w, hh)); pl.set_background("white")
    pl.add_mesh(m, scalars="c", rgb=True, smooth_shading=True, ambient=.35, diffuse=.7, specular=.05)
    if mode == "loss": pl.add_mesh(teeth, color="#f4f1ea", opacity=.38, smooth_shading=True, ambient=.3)
    k = np.array([18., 0, -4.5]) if mode == "loss" else np.array([18., 0, -7.]); d = np.array([-.28, -1., .62]) if mode == "loss" else np.array([-.22, -.8, 1.05]); pl.camera_position = [tuple(k + d / np.linalg.norm(d) * 80), tuple(k), (0, 0, 1)]; pl.camera.parallel_projection = True; pl.camera.parallel_scale = 12.6 if mode == "loss" else 11.4; pl.enable_anti_aliasing("ssaa"); im = pl.screenshot(return_img=True); pl.close(); k = np.where((im < 250).any((1, 2)))[0]; return im[max(0, k[0] - 6):k[-1] + 6]
if __name__ == "__main__":
    f = plt.figure(figsize=(15, 9.6)); G = f.add_gridspec(3, 60, height_ratios=[.8, .85, 1.05], hspace=.3, left=.045, right=.985, top=.96, bottom=.13)
    for k, (n, M) in enumerate(cases):
        for r, mode in enumerate(("loss", "err")):
            ax = f.add_subplot(G[r, 12 * k:12 * k + 12]); ax.axis("off")
            if r == 0: ax.set_title(n, fontsize=14)
            if r == 1 and k == 0: 
                for u, (nm, q, cm, tk) in enumerate([("Bone loss (mm)", ln, LOSS, [0, 5, 10]), ("Error (mm): blue = bone too high,\nred = bone too low", en, ER, [-3, 0, 3])]): cb = f.colorbar(ScalarMappable(q, cm), cax=ax.inset_axes([.08, .72 - .47 * u, .8, .09]), orientation="horizontal", ticks=tk); cb.set_label(nm, fontsize=12)
                continue
            ax.imshow(shot(M, mode))
    f.text(.01, .965, "a", fontsize=17, weight="bold"); f.text(.215, .675, "b", fontsize=17, weight="bold")
    # c: section through the deepest defect; d: distances
    ST = [("Exact answer", TR, "#111111", "-", 2.6), ("1 angle", P["single"], "#8a8a8a", ":", 2.2), ("3 angles", P["mv3"], "#1baf7a", "-.", 2.0), ("5 angles, baseline*", P["mv_long"], "#2a78d6", "--", 2.0), ("5 angles, CrestRay-Net", P["crest"], "#eb6834", "-", 2.2)]
    dd = max(T["defects"][c], key=lambda q: q[2]); j = int((dd[1] + NY * VOX / 2) / CELL); ax = f.add_subplot(G[2, 1:27]); cx = (np.arange(GX) + .5) * CELL
    for n, M, col, l, w in ST: ax.plot(cx, np.where(V[:, j], M[:, j], np.nan), l, color=col, lw=w, label=n)
    jj = int(np.argmin(np.abs(ys - (j + .5) * CELL + NY * VOX / 2))); ax.contourf(xs, zs, tooth[:, jj].T, levels=[.5, 1.5], colors=["#e4e0d6"]); ax.set_ylim(10, -1); ax.set_xlim(0, 36); ax.set_xlabel("Mesiodistal position (mm)"); ax.set_ylabel("Below reference plane (mm)"); ax.legend(frameon=False, fontsize=11, loc="lower center", ncol=3, bbox_to_anchor=(.5, -.5)); ax.set_title(f"Section through the deepest defect", fontsize=13)
    D = pd.read_csv("results/surface3d.csv"); N = [("single", 1), ("mv3", 2), ("mv", 3), ("mv_long", 4), ("crest", 5)]
    for q, (m, t) in enumerate([("ASSD", "3D surface distance,\nwhole crest (mm)"), ("defASSD", "3D surface distance,\nnear defects (mm)")]):
        ax2 = f.add_subplot(G[2, 32 + 15 * q:45 + 15 * q])
        for u, (d, n, col, mk) in enumerate([("source", "Standard", "#2a78d6", "o"), ("shift_mean", "Six shifts", "#eb6834", "D"), ("severe", "Severe disease", "#6b6b6b", "s")]):
            R = [D[(D.method == n2) & (D.domain == d) & (D.metric == m)].iloc[0] for n2, _ in N]; ax2.errorbar(np.arange(5) + (u - 1) * .2, [r["mean"] for r in R], yerr=[[r["mean"] - r.ci_lo for r in R], [r.ci_hi - r["mean"] for r in R]], fmt=mk, color=col, ms=6, lw=1.3, label=n)
        ax2.set_xticks(range(5), ["1", "3", "5", "5*", "5\nCrest"]); ax2.set_ylim(0); ax2.grid(axis="y", alpha=.25); ax2.set_title(t, fontsize=13); ax2.set_xlabel("Number of angles")
        if q == 0: ax2.legend(frameon=False, fontsize=11, loc="lower center", ncol=3, bbox_to_anchor=(1.1, -.5))
    f.text(.01, .425, "c", fontsize=17, weight="bold"); f.text(.51, .425, "d", fontsize=17, weight="bold")
    f.savefig("docs/fig/fig4.png", dpi=200, facecolor="white"); print("case", c, "defect", dd, {n: round(float(np.abs(M - TR)[V].mean()), 3) for n, M in cases})
