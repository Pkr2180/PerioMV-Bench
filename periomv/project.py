"""Cone-beam Beer-Lambert projector and detector model."""
import numpy as np, numba
from scipy.ndimage import gaussian_filter, zoom
from .config import *

def frame(h, v):
    """Unit beam direction d and detector axes (u: mesiodistal, w: apical) for horizontal/vertical angulation in degrees."""
    h, v = np.deg2rad(h), np.deg2rad(v)
    d = np.array([np.sin(h) * np.cos(v), np.cos(h) * np.cos(v), np.sin(v)])
    u = np.array([np.cos(h), -np.sin(h), 0.]); w = np.cross(u, d); w = w if w[2] > 0 else -w
    return d, u, w
C = np.array([NX, NY, NZ]) * VOX / 2

def project_points(P, h, v):
    """Map world points (N,3) in mm (x from 0, y centred, z from 0) to detector pixel coordinates (col,row)."""
    d, u, w = frame(h, v); Q = P - np.array([C[0], 0, C[2]]); S = -SRC_DIST * d
    r = Q - S; k = (SRC_DIST + DET_DIST) / (r @ d); D = S + r * k[:, None]
    return np.stack([D @ u / PIX + DET_W / 2, D @ w / PIX + DET_H / 2], 1)

@numba.njit(fastmath=True, cache=True)
def _march(mu, S, D0, u, w, us, ws, s0, s1, step, org, vox, out):
    nx, ny, nz = mu.shape
    for r in range(len(ws)):
        for c in range(len(us)):
            px, py, pz = D0[0] + us[c] * u[0] + ws[r] * w[0] - S[0], D0[1] + us[c] * u[1] + ws[r] * w[1] - S[1], D0[2] + us[c] * u[2] + ws[r] * w[2] - S[2]
            L = np.sqrt(px * px + py * py + pz * pz); px /= L; py /= L; pz /= L; t = 0.0; q = s0
            while q < s1:
                X = (S[0] + px * q - org[0]) / vox - .5; Y = (S[1] + py * q - org[1]) / vox - .5; Z = (S[2] + pz * q - org[2]) / vox - .5; q += step
                if X < 0 or Y < 0 or Z < 0 or X >= nx - 1 or Y >= ny - 1 or Z >= nz - 1: continue
                i, j, k = int(X), int(Y), int(Z); a, b, d = X - i, Y - j, Z - k
                t += (1 - a) * ((1 - b) * ((1 - d) * mu[i, j, k] + d * mu[i, j, k + 1]) + b * ((1 - d) * mu[i, j + 1, k] + d * mu[i, j + 1, k + 1])) + a * ((1 - b) * ((1 - d) * mu[i + 1, j, k] + d * mu[i + 1, j, k + 1]) + b * ((1 - d) * mu[i + 1, j + 1, k] + d * mu[i + 1, j + 1, k + 1]))
            out[r, c] = t * step / 10.0
def line_integral(mu, h, v, hr=1):
    """Cone-beam line integrals (mu in 1/cm). Accepts the fine phantom grid or a coarse NX x NY x NZ volume."""
    fine = mu.shape == (FX, FY, FZ); vox = VF if fine else VOX; org = np.array([X0 - C[0], -NY * VOX / 2, (Z0 if fine else 0.) - C[2]]) if fine else np.array([-C[0], -NY * VOX / 2, -C[2]])
    d, u, w = frame(h, v); p = PIX / hr; us = (np.arange(DET_W * hr) + .5 - DET_W * hr / 2) * p; ws = (np.arange(DET_H * hr) + .5 - DET_H * hr / 2) * p
    out = np.zeros((DET_H * hr, DET_W * hr), np.float32); _march(mu, -SRC_DIST * d, DET_DIST * d, u, w, us, ws, SRC_DIST - 13., SRC_DIST + 13., vox * 1.2, org, vox, out); return out
def random_domain(rng):
    """Stress-validation acquisition: parameters drawn at random per case, so no fixed test shift is reproduced."""
    return dict(n0=float(np.exp(rng.uniform(np.log(250), np.log(10000)))), blur=rng.uniform(.5, 1.3), gamma=rng.uniform(.7, 1.5), scatter=rng.uniform(.05, .2),
                jit=rng.uniform(1, 3), metal=bool(rng.random() < .5), sharp=rng.uniform(0, 1))
def _dust(rng, T):
    """Bright scratches and specks, as on worn phosphor plates."""
    import cv2
    m = np.zeros(T.shape, np.float32)
    for _ in range(rng.integers(3, 10)):
        x, y = rng.integers(0, T.shape[1]), rng.integers(0, T.shape[0]); a = rng.uniform(0, np.pi); n = rng.uniform(4, 26); cv2.line(m, (int(x), int(y)), (int(x + n * np.cos(a)), int(y + n * np.sin(a))), float(rng.uniform(.3, 1)), 1, cv2.LINE_AA)
    return T * np.exp(-1.2 * m)
def render(ph, dom, rng):
    """Five 320 x 224 images at 0.125 mm. Blur and noise are defined per 0.25 mm pixel, so the averaged 160 x 112 images match the table in the paper."""
    c = random_domain(rng) if dom == "stress" else DOMAINS[dom]; mu = ph["mu"]
    if c["metal"]: mu = mu.copy(); mu[ph["metal"]] = MU["metal"]
    ims, poses = [], []; sh = (DET_H * HR, DET_W * HR); low = lambda a, s: zoom(gaussian_filter(zoom(a, .25, order=1), s / 4), 4, order=1)
    for h0, v0 in VIEWS:
        h, v = h0 + rng.normal(0, c["jit"]), v0 + rng.normal(0, c["jit"]); ov = gaussian_filter(rng.standard_normal((sh[0] // 4, sh[1] // 4)), 7); ov = zoom(.12 * ov / ov.std(), 4, order=1)
        T = np.exp(-line_integral(mu, h, v, HR) - np.clip(ov + .3, 0, None)); T = gaussian_filter(T, c["blur"] * HR); T = (1 - c["scatter"]) * T + c["scatter"] * low(T, 18 * HR)
        if c.get("dust"): T = _dust(rng, T)
        n0 = c["n0"] / HR ** 2; g = -np.log(np.maximum(rng.poisson(T * n0), .5) / n0)
        if c["sharp"]: g = g + c["sharp"] * (g - gaussian_filter(g, 2.5 * HR))
        lo, hi = np.percentile(g, [1, 99]); g = np.clip((g - lo) / (hi - lo + 1e-6), 0, 1) ** c["gamma"]
        ims.append((g * 255).round().astype(np.uint8)); poses.append((h, v))
    return np.stack(ims), np.array(poses, np.float32)
