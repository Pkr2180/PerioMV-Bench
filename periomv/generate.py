"""python -m periomv.generate --out data   (deterministic: every case has its own seed)"""
import argparse, json, os, numpy as np, csv, torch
from multiprocessing import Pool
from .config import *; from .phantom import make_phantom; from .project import render
SPLITS = {"train": (480, 21_000_000, False), "val": (80, 22_000_000, False), "test": (120, 23_000_000, False), "test_severe": (120, 24_000_000, True)}

def one(a):
    torch.set_num_threads(1); split, i, s0, severe, doms = a
    ph = make_phantom(np.random.default_rng(s0 + i), severe)
    out = {}
    for d in doms:
        out[d] = render(ph, d, np.random.default_rng([s0 + i, 99 if d == "stress" else list(DOMAINS).index(d)]))
    return i, ph["H"], ph["valid"], ph["defects"], ph["sites"], out

def main():
    p = argparse.ArgumentParser(); p.add_argument("--out", default="data"); p.add_argument("--workers", type=int, default=2)
    p.add_argument("--only", default=""); p.add_argument("--scale", type=float, default=1.0); a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
    for sp, (n, s0, sev) in SPLITS.items():
        if a.only and sp != a.only: continue
        n = max(2, int(n * a.scale)); doms = list(DOMAINS) if sp == "test" else ["source", "stress"] if sp == "val" else ["source"]
        with Pool(a.workers) as pool: R = pool.map(one, [(sp, i, s0, sev, doms) for i in range(n)], chunksize=4)
        np.savez_compressed(f"{a.out}/{sp}_labels.npz", H=np.stack([r[1] for r in R]).astype(np.float16), valid=np.stack([r[2] for r in R]))
        for d in doms:
            nm = f"{sp}__{d}" if sp == "test" or d == "stress" else sp
            np.savez_compressed(f"{a.out}/{nm}_images.npz", images=np.stack([r[5][d][0] for r in R]), true_pose=np.stack([r[5][d][1] for r in R]))
        with open(f"{a.out}/{sp}_defects.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["case", "x_mm", "y_mm", "depth_mm", "half_width_x_mm", "half_width_y_mm", "wall"])
            for r in R:
                for d in r[3]: w.writerow([r[0]] + [round(d[k], 3) for k in ("x", "y", "depth", "wx", "wy")] + [d["wall"]])
        with open(f"{a.out}/{sp}_sites.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["case", "tooth", "site", "x_mm", "y_mm", "true_loss_mm", "charted_loss_mm", "root_mm"])
            for r in R:
                for s in r[4]: w.writerow([r[0], s[0], s[1], round(s[2], 3), round(s[3], 3), round(s[4], 3), s[5], round(s[6], 2)])
        print(sp, n, "defects", sum(len(r[3]) for r in R), flush=True)
if __name__ == "__main__": main()
