"""Load one case, inspect it, and write a valid (deliberately naive) submission."""
import numpy as np
from periomv.config import DOMAINS
from periomv.data import load
D = load("data", "test", "source")
print("images", D["images"].shape, "| bone-loss maps", D["H"].shape, "| defects in case 0:", D["defects"][0])
T = load("data", "train"); mean = np.nan_to_num(np.nanmean(np.where(T["valid"], T["H"], np.nan), 0), nan=3.0)
np.savez_compressed("example_submission.npz", thr=-1.0, **{"H_" + d: np.repeat(mean[None], 120, 0).astype(np.float16) for d in list(DOMAINS) + ["severe"]})
print("wrote example_submission.npz  ->  python -m periomv.evaluate --pred example_submission.npz")
