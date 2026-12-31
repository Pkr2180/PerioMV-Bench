"""Train the two further comparators on Modal, one GPU per run, three seeds each; settings as in run_comparators.sh.
(Git Bash: export MSYS_NO_PATHCONV=1) modal volume put periomv-bench data /data ; modal run --detach ivc/modal_comparators.py ; modal volume get periomv-bench ivc_preds ivc/preds"""
import modal
app = modal.App("periomv-ivc-comparators"); vol = modal.Volume.from_name("periomv-bench", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").pip_install("numpy==2.2.5", "scipy==1.15.2", "pandas", "numba", "torch==2.8.0").add_local_dir("periomv", "/w/periomv", ignore=["**/__pycache__"]).add_local_file("ivc/comparators.py", "/w/ivc/comparators.py")
@app.function(image=image, volumes={"/v": vol}, cpu=4, memory=8192, gpu="T4", timeout=5400)
def train(name, seed):
    import subprocess, os
    o = "/v/ivc_preds"; os.makedirs(o, exist_ok=True); f = f"{o}/{name}_s{seed}"
    if not os.path.exists(f + ".npz"):
        with open(f + ".log", "w") as g:
            p = subprocess.Popen(["python", "-u", "ivc/comparators.py", "--name", name, "--seed", str(seed), "--steps", "900", "--threads", "4", "--data", "/v/data", "--out", o], cwd="/w", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for l in p.stdout: print(l, end="", flush=True); g.write(l)
        assert p.wait() == 0; vol.commit()
    return name, seed
@app.local_entrypoint()
def main():
    for r in train.starmap([(n, s) for s in range(3) for n in ("mv_attn", "mv_vol")]): print("done", r, flush=True)
