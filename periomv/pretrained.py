"""Run a released model.
  python -m periomv.pretrained --name crest --seed 0 --out my_preds.npz          # all test domains, ready for periomv.evaluate
  from periomv.pretrained import load_model, run                                  # own images: uint8 array (N, 5, H, W), same views and size as the benchmark
Weights are in weights/<name>_s<seed>.pt, detection thresholds (chosen on validation) in weights/thresholds.json."""
import argparse, json, os, numpy as np, torch
from .config import *; from .data import load
from . import train as TB, train_crest as TC
from .model import Net; from .crest import CrestRay
def load_model(name="crest", seed=0, weights="weights"):
    net = CrestRay(TC.RUNS[name][0]) if name in TC.RUNS else Net(*TB.RUNS[name][:2])
    net.load_state_dict(torch.load(f"{weights}/{name}_s{seed}.pt", map_location="cpu", weights_only=True)); net = net.to(TB.DEV).eval()
    return net, json.load(open(f"{weights}/thresholds.json"))[f"{name}_s{seed}"]
def run(net, images):
    """-> H bone loss in mm (N,72,32), P defect heat map (N,72,32)"""
    if isinstance(net, CrestRay): r = TC.predict(net, images); return r["H"], r["P"]
    return TB.predict(net, images)
def main():
    a = argparse.ArgumentParser(); a.add_argument("--name", default="crest"); a.add_argument("--seed", type=int, default=0); a.add_argument("--data", default="data"); a.add_argument("--weights", default="weights"); a.add_argument("--out", default="my_preds.npz"); a = a.parse_args()
    net, thr = load_model(a.name, a.seed, a.weights); out = dict(thr=thr)
    for d in list(DOMAINS) + ["severe"]:
        D = load(a.data, "test_severe") if d == "severe" else load(a.data, "test", d); h, p = run(net, D["images"]); out["H_" + d], out["P_" + d] = h.astype(np.float16), p.astype(np.float16)
    np.savez_compressed(a.out, **out); print("wrote", a.out)
if __name__ == "__main__": main()
