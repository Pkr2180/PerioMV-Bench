"""Export ordinary PNG images and one spreadsheet, for users who do not work with Python arrays.
  python examples/export_simple.py --split train --out simple_train            (splits: train, val, test, test_severe)
  python examples/export_simple.py --split test --condition low_dose --out simple_test_low_dose
Each case gives five PNG files (case_view.png) and one row in cases.csv; defects.csv lists every defect."""
import argparse, csv, os, sys, cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from periomv.data import load
from periomv.metrics import intrabony
def main():
    p = argparse.ArgumentParser(); p.add_argument("--split", default="train"); p.add_argument("--condition", default="source"); p.add_argument("--data", default="data"); p.add_argument("--out", default="simple_export"); p.add_argument("--limit", type=int, default=0); a = p.parse_args()
    D = load(a.data, a.split, a.condition, native=True); n = a.limit or len(D["images"]); os.makedirs(a.out + "/images", exist_ok=True); C, F = [], []
    for i in range(n):
        for v in range(5): cv2.imwrite(f"{a.out}/images/{i:04d}_view{v + 1}.png", D["images"][i, v])
        h = D["H"][i][D["valid"][i]]; dep = [intrabony(D["H"][i], D["valid"][i], x, y) for x, y, *_ in D["defects"][i]]
        C.append([i, len(dep), int(any(d >= 3 for d in dep)), round(float(h.mean()), 2), round(float(h.max()), 2)])
        F += [[i, x, y, round(float(d), 2), w] for (x, y, _, w), d in zip(D["defects"][i], dep)]
    for name, head, rows in (("cases", ["case", "n_defects", "has_defect_3mm_or_more", "mean_bone_loss_mm", "max_bone_loss_mm"], C), ("defects", ["case", "mesiodistal_mm", "buccolingual_mm", "intrabony_depth_mm", "wall_type"], F)):
        with open(f"{a.out}/{name}.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(head); w.writerows(rows)
    print(f"{n} cases, {5 * n} images, {len(F)} defects -> {a.out}")
if __name__ == "__main__": main()
