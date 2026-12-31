import csv, numpy as np, torch
from .config import *
def load(root, split, dom="source", native=False):
    """native=True returns the released 320 x 224 images; otherwise 2 x 2 averages (160 x 112), the input of the reference models."""
    im = f"{root}/{split}__{dom}_images.npz" if split == "test" or dom == "stress" else f"{root}/{split}_images.npz"
    I = np.load(im)["images"]; I = I if native else half(I); L = np.load(f"{root}/{split}_labels.npz"); n = len(I)
    D = [[] for _ in range(n)]
    for r in csv.DictReader(open(f"{root}/{split}_defects.csv")):
        D[int(r["case"])].append((float(r["x_mm"]), float(r["y_mm"]), float(r["depth_mm"]), r["wall"]))
    S = np.zeros((n, GX, GY), np.float32); M = np.zeros((n, GX, GY), np.float32)   # charted six-site values
    for r in csv.DictReader(open(f"{root}/{split}_sites.csv")):
        i, j = cell(float(r["x_mm"]), float(r["y_mm"])); c = int(r["case"])
        S[c, i, j] = float(r["charted_loss_mm"]); M[c, i, j] = 1
    return dict(images=I, H=L["H"].astype(np.float32), valid=L["valid"], defects=D, site=S, site_mask=M)
def half(I):
    n, v, h, w = I.shape; return np.stack([(i.reshape(v, h // 2, 2, w // 2, 2).astype(np.uint16).sum((2, 4)) + 2) // 4 for i in I]).astype(np.uint8)
def cell(x, y):
    return int(np.clip(x / CELL, 0, GX - 1)), int(np.clip((y + NY * VOX / 2) / CELL, 0, GY - 1))
def heat(defects, sigma=1.0):
    X = (np.arange(GX) + .5) * CELL; Y = (np.arange(GY) + .5) * CELL - NY * VOX / 2
    h = np.zeros((GX, GY), np.float32)
    for x, y, *_ in defects:
        h = np.maximum(h, np.exp(-((X[:, None] - x) ** 2 + (Y[None] - y) ** 2) / (2 * sigma ** 2)))
    return h
