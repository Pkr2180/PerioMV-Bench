"""3D voxel phantom of a tooth segment with exact bone-loss labels (version 2: continuous jaw, anatomical teeth, trabecular bone)."""
import numpy as np
from scipy.ndimage import gaussian_filter, binary_dilation, zoom
from .config import *

def _grf(rng, shape, sigma, sub=1):
    """Unit-variance smooth random field; `sub` builds it on a coarser grid for speed."""
    sh = tuple(int(np.ceil(n / sub)) + 1 for n in shape); g = gaussian_filter(rng.standard_normal(sh, dtype=np.float32), np.asarray(sigma) / sub, mode="wrap")
    if sub > 1: g = zoom(g, sub, order=1)
    g = g[tuple(slice(0, n) for n in shape)]
    return (g - g.mean()) / g.std()

def _tooth(t, x, y, z, vol, en, pulp):
    """Paint one tooth into the volumes. Depth d is measured from the CEJ; crown d<0, root d>0."""
    lo = max(0, int((t["cx"] - t["w"] * .75 - 2.5 - X0) / VF)); hi = min(FX, int((t["cx"] + t["w"] * .75 + 2.5 - X0) / VF))
    if hi - lo < 4: return
    X, Y = np.meshgrid(x[lo:hi], y, indexing="ij"); w2, b2, L, hc = t["w"] / 2, t["bl"] / 2, t["root"], t["crown"]
    for k, zz in enumerate(z):
        d = zz - Z_CEJ
        if d < -hc or d > L: continue
        A, B = X - t["cx"] - t["tx"] * d, Y - t["cy"] - t["ty"] * d
        if d < 0:                                                   # crown: contact point about 4 mm above the CEJ, cusps on top
            s = .74 + .26 * np.sin(np.pi / 2 * min(1, -d / 4.2)); s *= 1 - .10 * max(0, (-d - 4.2) / (hc - 4.2)) ** 2
            r = (np.abs(A / (w2 * s)) ** 2.6 + np.abs(B / (b2 * s)) ** 2.6) ** (1 / 2.6); u, v = A / w2, B / b2
            top = -hc + 1.5 * np.clip(r, 0, 1) ** 5 + (.5 * (1 + np.cos(2 * np.pi * u)) if t["molar"] else 2.0 * u ** 2) + .4 * (1 + np.cos(2 * np.pi * v))
            m = (r < 1) & (d > top); th = 1.15 * min(1, -d / 3) ** .8
            inner = (np.abs(A / max(w2 * s - th, .1)) ** 2.6 + np.abs(B / max(b2 * s - th, .1)) ** 2.6 < 1) & (d > top + 1.5)
            vol[lo:hi, :, k] |= m; en[lo:hi, :, k] |= m & ~inner
            h = max(0., 1 - (d / (.5 * hc)) ** 2) ** .5; pulp[lo:hi, :, k] |= (A / (.16 * t["w"] * h + .05)) ** 2 + (B / (1.4 * h + .05)) ** 2 < 1
        else:
            q = d / L; tip = np.sqrt(max(0., 1 - q ** 7)); A = A - t["curve"] * q ** 2
            if t["molar"]:
                off = t["w"] * (.17 + .11 * q); a = t["w"] * .20 * (1 - .45 * q) * tip + 1e-3; b = b2 * .74 * (1 - .4 * q) * tip + 1e-3; m = np.zeros(A.shape, bool)
                for sg in (-1, 1):
                    m |= ((A - sg * off) / a) ** 2 + (B / b) ** 2 < 1; pulp[lo:hi, :, k] |= ((A - sg * off) / (.38 - .22 * q)) ** 2 + (B / (.8 - .4 * q)) ** 2 < 1
                m |= (np.abs(A) < off) & (np.abs(B) < b * .9) & (d < t["furc"] + 2.6 * (np.abs(A) / off) ** 1.7)
                if d < t["furc"] - 1.0: h = (1 - (d / (t["furc"] - 1.0)) ** 2) ** .5; pulp[lo:hi, :, k] |= (A / (.16 * t["w"] * h + .05)) ** 2 + (B / (1.3 * h + .05)) ** 2 < 1
            else:
                s = .74 * (1 - .5 * q ** 1.2) * tip + 1e-3; m = (A / (w2 * s)) ** 2 + (B / (b2 * s)) ** 2 < 1
                pulp[lo:hi, :, k] |= (A / (.55 - .38 * q)) ** 2 + (B / (.9 - .5 * q)) ** 2 < 1
            vol[lo:hi, :, k] |= m

def make_phantom(rng, severe=False):
    x = X0 + (np.arange(FX) + .5) * VF; y = (np.arange(FY) + .5) * VF - FY * VF / 2; z = Z0 + (np.arange(FZ) + .5) * VF; X, Y = np.meshgrid(x, y, indexing="ij")
    # --- three labelled teeth and one neighbour on each side
    widths = rng.uniform(7.0, 11.0, 3) if not severe else rng.uniform(6.5, 9.0, 3); xl = NX * VOX / 2 - widths.sum() / 2 + rng.uniform(-1, 1)
    def tooth(cx, w): return dict(cx=float(cx), cy=rng.uniform(-.5, .5), w=float(w), bl=float(rng.uniform(7.5, 9.5)), root=float(rng.uniform(11, 14.5)), crown=float(rng.uniform(6.4, 7.8)), molar=bool(w > 9.0),
                                  furc=float(rng.uniform(3, 4.5)), curve=float(rng.normal(0, .7)), tx=float(np.tan(np.deg2rad(rng.normal(0, 5)))), ty=float(np.tan(np.deg2rad(rng.normal(0, 5)))))
    teeth = []; e = xl
    for w in widths: teeth.append(tooth(e + w / 2, w)); e += w
    wl, wr = rng.uniform(7, 11, 2); neighbours = [tooth(xl - wl / 2, wl), tooth(e + wr / 2, wr)]
    vol = np.zeros((FX, FY, FZ), bool); en = np.zeros_like(vol); pulp = np.zeros_like(vol)
    for t in teeth + neighbours: _tooth(t, x, y, z, vol, en, pulp)
    # --- crest height field: bone loss in mm below the CEJ
    half = rng.uniform(5.6, 6.8); base = float(np.clip(LOSS_MED * np.exp(LOSS_SD * rng.standard_normal()), .05, 9.0)) if not severe else rng.uniform(4.0, 6.5)
    H = base + rng.uniform(.3, .8) * _grf(rng, (FX, FY), 20, 2) + rng.uniform(-.08, .08) * (X - NX * VOX / 2) + rng.uniform(-.12, .12) * Y + 1.0 * (np.abs(Y) / half) ** 6
    H = np.clip(H, .1, 9.5); H0 = H.copy(); defects = []; p = .4 if not severe else .6
    for a, b in [(None, 0), (0, 1), (1, 2), (2, None)]:              # at most one defect per interproximal space
        if rng.random() > p: continue
        wall = WALLS[rng.integers(4)] if (a is not None and b is not None) else WALLS[rng.integers(3)]
        right = (a is not None) and (b is None or rng.random() < .5); t = teeth[a] if right else teeth[b]; sg = 1 if right else -1
        depth = rng.uniform(1.5, 6.5); wx = rng.uniform(1.0, 2.2); cx = t["cx"] + sg * (t["w"] / 2 * .74 + .7)
        if wall == "three_wall": wy = rng.uniform(1.4, 2.2); cy = rng.uniform(-1.2, 1.2)
        elif wall == "two_wall": wy = rng.uniform(2.6, 3.4); cy = rng.choice([-1, 1]) * (half - rng.uniform(.8, 1.6))
        elif wall == "one_wall": wy = half * rng.uniform(1.4, 1.8); cy = rng.uniform(-.5, .5)
        else: wy = rng.uniform(2.0, 3.0); cy = rng.uniform(-.6, .6); wx = rng.uniform(1.8, 2.6); cx = teeth[a]["cx"] + teeth[a]["w"] / 2
        if not 1.0 < cx < NX * VOX - 1.0: continue
        q = ((X - cx) / wx) ** 2 + ((Y - cy) / wy) ** 2; H = np.maximum(H, H0 + depth * np.exp(-q ** 1.5 * .7))
        defects.append(dict(x=float(cx), y=float(cy), depth=float(depth), wx=float(wx), wy=float(wy), wall=wall))
    H = np.clip(H, .1, 12.5)
    # --- tissues
    zz = (z - Z_CEJ)[None, None, :]; k0 = int((Z_CEJ - Z0) / VF); near = vol.copy(); near[:, :, k0 - 4:] = binary_dilation(vol[:, :, k0 - 4:], iterations=2)
    lamina = binary_dilation(near[:, :, k0 - 4:], iterations=2); depth_in = zz - H[..., None]; bone = (np.abs(Y) < half)[..., None] & (depth_in > 0) & ~near
    sc = rng.uniform(*TRAB_VOX); g = _grf(rng, (FX, FY, FZ), np.array([1., ELONG, 1.]) * sc); g2 = _grf(rng, (FX, FY, FZ), np.array([.6, ELONG * .6, .6]) * sc); tau = TAU * np.clip(1 + .35 * _grf(rng, (FX, FY, FZ), 14, 4), .3, 1.9)
    for _ in range(rng.integers(0, 7)):                              # decoys: marrow spaces inside intact bone, not defects
        c = (rng.uniform(0, NX * VOX), rng.uniform(-3.5, 3.5)); h0 = H[int((c[0] - X0) / VF), int((c[1] + 8) / VF)] + rng.uniform(2.5, 7); q = rng.uniform(.7, 1.9, 3)
        tau[((X - c[0]) / q[0])[..., None] ** 2 + ((Y - c[1]) / q[1])[..., None] ** 2 + ((zz - h0) / q[2]) ** 2 < 1] = .02
    mu = np.zeros((FX, FY, FZ), np.float32); mu[np.broadcast_to((np.abs(Y) < half + 1.2)[..., None] & (zz > -1.0), mu.shape)] = MU["soft"]
    tb = tau[bone]; amp = rng.uniform(.8, 1.7) * np.clip(1 + .45 * _grf(rng, (FX, FY, FZ), 8, 4)[bone], .1, 2); mu[bone] = (MU["marrow"] + MU["trab"] * amp * (np.exp(-(g[bone] / tb) ** 2) + .6 * np.exp(-(g2[bone] / (.8 * tb)) ** 2))).astype(np.float32)
    plate = (np.abs(Y) > half - rng.uniform(.7, 1.3))[..., None]; mu[bone & (plate | (depth_in < .4))] = MU["cort"]
    lam = np.zeros_like(bone); lam[:, :, k0 - 4:] = lamina; mu[bone & lam] = np.maximum(mu[bone & lam], MU["lamina"])
    mu[vol] = MU["dentin"]; mu[en] = MU["enamel"]; mu[pulp & vol & ~en] = MU["pulp"]
    for t in teeth:                                                  # calculus spurs on the root surface near the CEJ
        for _ in range(rng.integers(0, 3)):
            c = (t["cx"] + rng.choice([-1, 1]) * t["w"] / 2 * .76, t["cy"] + rng.uniform(-2.5, 2.5), rng.uniform(0, 1.8)); q = rng.uniform(.3, .7)
            m = (X - c[0])[..., None] ** 2 + (Y - c[1])[..., None] ** 2 + (zz - c[2]) ** 2 < q ** 2; mu[m & ~bone & ~vol] = 1.4
    metal = np.zeros_like(vol)                                       # occlusal restorations, applied by the metal conditions
    for t in teeth:
        if rng.random() < .6:
            r = rng.uniform(1.5, 3.0); dp = rng.uniform(1.8, 3.2); m = (np.abs((X - t["cx"]) / r) ** 3 + np.abs((Y - t["cy"]) / (r * 1.1)) ** 3 < 1)[..., None] & (zz < -t["crown"] + 1.0 + dp); metal |= m & vol
    # --- ground-plane labels at CELL resolution
    i0 = int(-X0 / VF); n = int(NX * VOX / VF); f = int(CELL / VF); pool = lambda a: a[i0:i0 + n].reshape(GX, f, GY, f).mean((1, 3))
    Hmap = pool(H).astype(np.float32); valid = pool(((np.abs(Y) < half) & ~near[:, :, k0 + 8:k0 + 24].any(2)).astype(float)) > .5
    sites = []                                                       # six-site chart: probing error sd 0.8 mm, rounded to 1 mm
    for ti, t in enumerate(teeth):
        rx, ry = t["w"] / 2 * .74 + .9, t["bl"] / 2 * .74 + .9
        for nm, ux, uy in [("MB", -.75, -.75), ("B", 0, -1), ("DB", .75, -.75), ("ML", -.75, .75), ("L", 0, 1), ("DL", .75, .75)]:
            sx, sy = t["cx"] + ux * rx, t["cy"] + uy * ry; i = int(np.clip((sx - X0) / VF, 0, FX - 1)); j = int(np.clip((sy + 8) / VF, 0, FY - 1)); tr = float(H[i, j])
            sites.append((ti, nm, float(sx), float(sy), tr, float(max(0, round(tr + rng.normal(0, .8)))), t["root"]))
    st = int(VOX / VF); return dict(mu=mu, metal=metal, H=Hmap, valid=valid, defects=defects, sites=sites, half=half, H0=H0[i0:i0 + n:st, ::st], H_full=H[i0:i0 + n:st, ::st], teeth=teeth)
