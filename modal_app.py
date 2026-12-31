"""Run the benchmark on Modal (GPU). From this folder, on a machine already logged in to your Modal workspace:

    modal run --detach modal_app.py                 # reproduce: same data, all 63 runs, released step counts
    modal run --detach modal_app.py --scale 6       # six times longer training (report separately from the released v1.0 table)
    modal volume get periomv-bench / ./modal_out     # fetch results

This script was written alongside the CPU study but had NOT been executed on Modal when v1.0 was packaged.
"""
import modal
app = modal.App("periomv-bench")
vol = modal.Volume.from_name("periomv-bench", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12").pip_install("numpy", "scipy", "pandas", "torch").add_local_python_source("periomv"))

@app.function(image=image, volumes={"/v": vol}, cpu=16, timeout=7200)
def generate():
    import os, subprocess
    if not os.path.exists("/v/data/test_severe_labels.npz"):
        subprocess.run(["python", "-m", "periomv.generate", "--out", "/v/data", "--workers", "16"], check=True); vol.commit()

@app.function(image=image, volumes={"/v": vol}, cpu=4, gpu="T4", timeout=14400)
def train(name, seed, steps, scale):
    import subprocess
    mod = "periomv.train_crest" if name.startswith("crest") else "periomv.train"
    subprocess.run(["python", "-m", mod, "--name", name, "--seed", str(seed), "--steps", str(steps), "--threads", "4",
                    "--data", "/v/data", "--out", f"/v/preds_x{scale}"], check=True); vol.commit()

@app.local_entrypoint()
def main(scale: int = 1):
    runs = ["single", "mv3", "mv", "mv_long", "mv_mixstyle", "mv_xview", "mv_photo", "mv_n48", "mv_n12", "mv_sixsite", "crest", "crest_drop", "crest_n48", "crest_n12",
            "crest_n48_semi", "crest_n12_semi", "crest_no_norm", "crest_no_rel", "crest_no_dist", "crest_no_trace", "crest_no_aug"]
    st = lambda r: scale * (1800 if r == "mv_long" else 450 if "n48" in r or "n12" in r else 900)
    generate.remote(); list(train.starmap([(r, s, st(r), scale) for r in runs for s in range(3)]))
