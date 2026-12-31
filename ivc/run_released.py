"""Run a released attention-fusion or volume-fusion model (the other models: python -m periomv.pretrained).
  python ivc/run_released.py --name mv_vol --seed 0 --out my_preds.npz      then      python -m periomv.evaluate --pred my_preds.npz
  from ivc.run_released import load_model, run                                # own images: uint8 (N, 5, 112, 160), same five views as the benchmark
The weights and the detection threshold are in ivc/preds (PerioMV-Bench_comparators.zip)."""
import argparse, os, sys; sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, torch; from comparators import M, T; from periomv.config import DOMAINS; from periomv.data import load
def load_model(name="mv_vol", seed=0, folder="ivc/preds"):
    net = M[name](); net.load_state_dict(torch.load(f"{folder}/{name}_s{seed}.pt", map_location="cpu", weights_only=True)); return net.to(T.DEV).eval(), float(np.load(f"{folder}/{name}_s{seed}.npz")["thr"])
def run(net, images):
    """-> H bone loss in mm (N, 72, 32), P defect heat map (N, 72, 32)"""
    return T.predict(net, images)
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--name", default="mv_vol", choices=list(M)); a.add_argument("--seed", type=int, default=0); a.add_argument("--data", default="data"); a.add_argument("--out", default="my_preds.npz"); a.add_argument("--only", default="", help="one condition, for a quick check"); a = a.parse_args()
    net, thr = load_model(a.name, a.seed); out = dict(thr=thr)
    for d in [a.only] if a.only else list(DOMAINS) + ["severe"]:
        D = load(a.data, "test_severe") if d == "severe" else load(a.data, "test", d); h, p = run(net, D["images"]); out["H_" + d], out["P_" + d] = h.astype(np.float16), p.astype(np.float16)
    np.savez_compressed(a.out, **out); print("wrote", a.out)
