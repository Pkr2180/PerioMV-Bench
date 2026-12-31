"""Computational verification of the reference standard: closed-form checks of the projector, detector noise, geometry and map-to-surface rule.
python ivc/validate_simulator.py -> ivc/results/simulator_checks.csv. No trained model is involved."""
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
from periomv.config import *; from periomv.project import *; from periomv.data import load; from periomv.metrics import intrabony
R = []; add = lambda c, m, v, u: (R.append((c, m, v, u)), print(c, "|", m, round(float(v), 5), u, flush=True))
# 1 line integrals through an ellipsoid with a known chord length, all five beams, native detector resolution
a = np.array([5.0, 4.0, 6.0]); c = np.array([1.0, 0.5, -1.0]); mu0 = 1.3
gx = X0 + (np.arange(FX) + .5) * VF - C[0]; gy = (np.arange(FY) + .5) * VF - NY * VOX / 2; gz = Z0 + (np.arange(FZ) + .5) * VF - C[2]
off = (np.arange(4) - 1.5) * VF / 4; m = np.zeros((FX, FY, FZ), np.float32)                      # partial-volume voxelisation, 4 x 4 x 4 samples per voxel
qx, qy, qz = [((g[:, None] + off - c[k]) / a[k]) ** 2 for k, g in enumerate((gx, gy, gz))]
for i in range(4):
    for j in range(4):
        s = qx[:, i][:, None, None] + qy[:, j][None, :, None]
        for k in range(4): m += (s + qz[:, k][None, None, :] < 1)
m *= mu0 / 64; E = []; P = []
for h, v in VIEWS:
    L = line_integral(m, h, v, HR); d, u, w = frame(h, v); p = PIX / HR; us = (np.arange(DET_W * HR) + .5 - DET_W * HR / 2) * p; ws = (np.arange(DET_H * HR) + .5 - DET_H * HR / 2) * p; U, W = np.meshgrid(us, ws)
    S = -SRC_DIST * d; r = DET_DIST * d + U[..., None] * u + W[..., None] * w - S; r /= np.linalg.norm(r, axis=-1, keepdims=True); o = (S - c) / a; q = r / a
    A, B, K = (q ** 2).sum(-1), (q * o).sum(-1), (o ** 2).sum() - 1; D = B ** 2 - A * K; chord = np.where(D > 0, 2 * np.sqrt(np.clip(D, 0, None)) / A, 0) * mu0 / 10
    k = chord > .1 * chord.max(); E.append((L - chord)[k] / chord.max()); P.append(abs(L.sum() / chord.sum() - 1))
E = np.concatenate(E); add("Ellipsoid, five beams", "mean absolute error of line integral, % of peak", 100 * np.abs(E).mean(), "%"); add("Ellipsoid, five beams", "95th percentile error, % of peak", 100 * np.percentile(np.abs(E), 95), "%"); add("Ellipsoid, five beams", "largest error of total attenuation", 100 * max(P), "%")
# 2 projection of points: analytic model against the ray-marched centroid of a small bead
rng = np.random.default_rng(0); D = []; b = np.zeros((FX, FY, FZ), np.float32)
for _ in range(12):
    ix = np.array([rng.integers(80, FX - 80), rng.integers(30, FY - 30), rng.integers(70, FZ - 70)]); b[:] = 0; b[ix[0]-1:ix[0]+2, ix[1]-1:ix[1]+2, ix[2]-1:ix[2]+2] = 50
    pt = np.array([[X0 + (ix[0] + .5) * VF, (ix[1] + .5) * VF - NY * VOX / 2, Z0 + (ix[2] + .5) * VF]])
    for v in VIEWS:
        L = line_integral(b, *v, HR); r, cc = np.indices(L.shape); D.append(np.hypot(*((np.array([(cc * L).sum(), (r * L).sum()]) / L.sum() + .5) / HR - project_points(pt, *v)[0])) * PIX)
add("Bead, five beams", "mean reprojection error", np.mean(D), "mm"); add("Bead, five beams", "maximum reprojection error", np.max(D), "mm")
# 3 photon noise: variance of the log signal against 1/(T n0)
for n0, lab in ((10000, "standard dose"), (150, "low dose")):
    n = n0 / HR ** 2; T = .3; g = -np.log(np.maximum(rng.poisson(T * n, 400000), .5) / n); add(f"Photon noise, {lab}", "ratio of simulated to first-order variance", g.var() * T * n, "ratio")
# 4 the 3 mm rule: agreement with generator depth, every split; stability to the reading radii
import csv
for sp in ("train", "val", "test", "test_severe"):
    Lb = np.load(f"data/{sp}_labels.npz"); H, V = Lb["H"].astype(float), Lb["valid"]; q = np.array([(intrabony(H[int(r["case"])], V[int(r["case"])], float(r["x_mm"]), float(r["y_mm"])), float(r["depth_mm"])) for r in csv.DictReader(open(f"data/{sp}_defects.csv"))]); q = q[np.isfinite(q).all(1)]
    add(f"3 mm rule, {sp}", "correlation with generator depth", np.corrcoef(q.T)[0, 1], "r"); add(f"3 mm rule, {sp}", "mean absolute difference", np.abs(q[:, 0] - q[:, 1]).mean(), "mm")
os.makedirs("ivc/results", exist_ok=True); pd.DataFrame(R, columns=["check", "measure", "value", "unit"]).to_csv("ivc/results/simulator_checks.csv", index=False)
