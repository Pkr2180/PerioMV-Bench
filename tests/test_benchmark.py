import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from periomv.config import *; from periomv.phantom import make_phantom; from periomv.project import *; from periomv.metrics import *; from periomv.data import load, heat
def test_geometry():
    m = np.zeros((NX, NY, NZ), np.float32); m[30, 50, 70] = 50
    for v in VIEWS:
        L = line_integral(m, *v); a = np.array(np.unravel_index(L.argmax(), L.shape))[::-1] + .5
        assert np.abs(a - project_points(np.array([[30.5 * VOX, 50.5 * VOX - 8, 70.5 * VOX]]), *v)[0]).max() < 1
def test_beer_lambert_slab():
    m = np.zeros((NX, NY, NZ), np.float32); m[:, 16:48] = .5            # 8 mm slab, mu 0.5/cm -> 0.4
    assert abs(line_integral(m, 0, 0)[56, 80] - .4) < .02
def test_deterministic():
    a, b = (make_phantom(np.random.default_rng(5)) for _ in range(2)); assert (a["mu"] == b["mu"]).all() and (a["H"] == b["H"]).all()
def test_released_labels_regenerate():
    L = np.load("data/test_labels.npz"); p = make_phantom(np.random.default_rng(23_000_007)); assert np.allclose(L["H"][7], p["H"].astype(np.float16)) and (L["valid"][7] == p["valid"]).all()
def test_wall_labels():
    y = (np.arange(NY) + .5) * VOX - 8; want = dict(three_wall=0, crater=0, two_wall=1, one_wall=2)
    for i in range(60):
        p = make_phantom(np.random.default_rng(i))
        for d in p["defects"]:
            e = (p["H_full"] - p["H0"])[int(d["x"] / VOX)]; n = sum(e[np.abs(y - s * (p["half"] - .3)).argmin()] > .4 * d["depth"] for s in (-1, 1))
            if d["depth"] > 2.5: assert n == want[d["wall"]], (i, d)
def test_perfect_and_empty_scores():
    D = load("data", "test", "source"); S = [case_stats(D["H"][i], D["valid"][i], D["defects"][i], D["H"][i], peaks(heat(D["defects"][i]), .5)) for i in range(120)]
    r = aggregate(S); assert r["MAE_mm"] == 0 and r["MODA"] > .97
    r = aggregate([case_stats(D["H"][i], D["valid"][i], D["defects"][i], D["H"][i], []) for i in range(120)]); assert r["MODA"] == 0 and r["recall"] == 0
def test_no_duplicate_cases():
    H = np.concatenate([np.load(f"data/{s}_labels.npz")["H"].reshape(-1, GX * GY) for s in ("train", "val", "test", "test_severe")]); assert len(np.unique(H, axis=0)) == 800
def test_paired_anatomy():
    a, b = np.load("data/test__source_images.npz")["images"], np.load("data/test__low_dose_images.npz")["images"]
    c = lambda x, y: np.corrcoef(x.ravel(), y.ravel())[0, 1]; assert c(a[3, 0], b[3, 0]) > c(a[3, 0], b[4, 0])
def test_surgical_threshold_rule():
    D = load("data", "val"); S = [case_stats(D["H"][i], D["valid"][i], D["defects"][i], D["H"][i], None) for i in range(80)]; r = aggregate(S); assert r["miss3"] == 0 and r["over3"] == 0
    flat = np.full((GX, GY), 2., np.float32); S = [case_stats(D["H"][i], D["valid"][i], D["defects"][i], flat, None) for i in range(80)]; assert aggregate(S)["miss3"] == 1
def test_crest_uses_the_same_geometry():
    import torch; from periomv.crest import beams, project
    P = np.array([[3., 1., 9.], [20., -4., 15.]]); fr = [t[None] for t in beams(torch.tensor(VIEWS))]; q = project(torch.tensor(P - np.array([NX * VOX / 2, 0, NZ * VOX / 2]), dtype=torch.float32)[None], fr)[0].numpy()
    for k, v in enumerate(VIEWS): p = project_points(P, *v); assert np.abs(np.stack([(q[k, :, 0] + 1) * DET_W / 2, (q[k, :, 1] + 1) * DET_H / 2], 1) - p).max() < 1e-2


def test_surface3d_known_answers():
    import numpy as np
    from periomv.surface3d import case, volume, XX, YY
    H = np.full(XX.shape, 3.0); V = np.ones(XX.shape, bool); D = [(18.0, 0.0, 4.0, "three_wall")]
    assert np.allclose(case(H, H, V, D)[:4], [0, 0, 1, 0])                      # identical surfaces
    a = case(H, H + 0.4, V, D); assert abs(a[0] - 0.4) < 1e-6 and a[2] == 1.0    # flat surface shifted by 0.4 mm
    B = H + 2.0 * (np.hypot(XX - 18, YY) < 2); assert abs(volume(B, V, 18.0, 0.0) - 2 * np.pi * 4) < 2.5   # cylinder, 2 mm deep, radius 2 mm
