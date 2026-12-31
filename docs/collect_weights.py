"""Copy trained weights and thresholds into weights/ and check that each file reproduces its stored validation predictions."""
import glob, json, os, shutil, sys, numpy as np
sys.path.insert(0, "."); from periomv.data import load; from periomv.pretrained import load_model, run
os.makedirs("weights", exist_ok=True); T = {}; F = sorted(glob.glob("results/preds/*.npz"))
for f in F: k = os.path.basename(f)[:-4]; T[k] = float(np.load(f)["thr"]); shutil.copy(f[:-4] + ".pt", f"weights/{k}.pt")
json.dump(T, open("weights/thresholds.json", "w"), indent=1); V = {"val_H": load("data", "val"), "H_stress": load("data", "val", "stress")}; worst = 0
for f in F:
    k = os.path.basename(f)[:-4]; n, s = k.rsplit("_s", 1); z = np.load(f); q = "val_H" if "val_H" in z else "H_stress"
    e = float(np.abs(run(load_model(n, int(s))[0], V[q]["images"])[0].astype(np.float16).astype(float) - z[q]).max()); worst = max(worst, e); print(k, q, f"max diff {e:.4f} mm", flush=True)
    assert e < .05, k
print(len(F), "weight files reproduce their stored predictions; worst difference", worst, "mm")
