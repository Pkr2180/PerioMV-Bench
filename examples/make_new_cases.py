"""Make new cases with your own settings: change the disease or the X-ray machine and keep the exact answer.
  python examples/make_new_cases.py --n 4 --photons 600 --blur 1.0 --out new_cases.npz
Use seeds of your own (default 90,000,000 and up). Do not present new cases as the official test set."""
import argparse, os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from periomv.config import DOMAINS
from periomv.phantom import make_phantom
from periomv.project import render
def main():
    p = argparse.ArgumentParser(); p.add_argument("--n", type=int, default=4); p.add_argument("--photons", type=float, default=10000); p.add_argument("--blur", type=float, default=.5); p.add_argument("--severe", action="store_true"); p.add_argument("--seed", type=int, default=90_000_000); p.add_argument("--out", default="new_cases.npz"); a = p.parse_args()
    DOMAINS["mine"] = {**DOMAINS["source"], "n0": a.photons, "blur": a.blur}; I, H, V, D = [], [], [], []
    for k in range(a.n):
        rng = np.random.default_rng(a.seed + k); ph = make_phantom(rng, a.severe); I.append(render(ph, "mine", rng)[0]); H.append(ph["H"]); V.append(ph["valid"]); D += [(k, d["x"], d["y"], d["depth"]) for d in ph["defects"]]
    np.savez_compressed(a.out, images=np.stack(I), H=np.stack(H), valid=np.stack(V), defects=np.array(D, np.float32)); print(a.n, "cases,", len(D), "defects ->", a.out)
if __name__ == "__main__": main()
