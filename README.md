# PerioMV-Bench v1.0
**A physics-simulated, multi-angle intraoral radiograph benchmark for 3D periodontal bone-defect mapping.**

> Fully synthetic. No patient data. Scores here do not establish clinical accuracy. Not for diagnosis.

**Question.** How well can AI map bone defects in 3D from a few ordinary dental X-rays?

**Answer.** This free benchmark gives simulated X-rays with exact answers, so any method can be tested fairly. Five angles beat one: the average 3D surface error fell from 0.461 mm to 0.259 mm. No model was best on every measure.

![Three-dimensional bone surfaces: the exact answer beside reconstructions from one, three and five X-ray angles, with error maps and a section through the deepest defect](docs/fig/fig4.png)

*Exact bone surface beside reconstructions from one, three and five X-ray angles. All images are simulated.*

[Project page](https://pkr2180.github.io/projects/PerioMV-Bench/) · [How to cite](CITATION.cff) · [More projects](https://pkr2180.github.io/projects/)

**Free for everyone.** Use it for research, teaching, theses, competitions or products. No application or approval is needed. The one condition is that you credit the source (see *Please cite*).

## Use it in your own research
| Your interest | What you can study | Start with |
|---|---|---|
| Periodontology and dentistry, no programming | Browse cases, build teaching sets or reader studies, use a spreadsheet of defects | `docs/GUIDE_FOR_DENTAL_RESEARCHERS.md`, then `examples/export_simple.py` (PNG images + CSV) |
| Image classification or regression | Is there a defect of 3 mm or more? How much bone is lost? | `examples/export_simple.py`, `cases.csv` |
| Detection and 3D reconstruction | Find defects and rebuild the bone surface from few X-rays | `examples/your_own_model.py` |
| Robust and trustworthy AI | Change of machine, dose or angle on the same patients; uncertainty | Track B, `results/uncertainty.csv` |
| Learning from few or weak labels | 12 or 48 labelled cases, unlabelled images, six-site charts | Tracks C and D |
| Pretraining for clinical images | Does simulated data reduce the real labels you need? (open question) | `weights/`, `periomv/pretrained.py` |
| Imaging physics | New doses, blur, disease patterns, with exact answers | `examples/make_new_cases.py` |

**What to download.** Unzip the files into the same place; they share one `PerioMV-Bench` folder.

| File | Contents | Needed for |
|---|---|---|
| `PerioMV-Bench_code.zip` | Code, documents, result tables | Everything |
| `PerioMV-Bench_data_1_train.zip` | Training and validation cases | Training, browsing |
| `PerioMV-Bench_data_2_test.zip`, `_3_test`, `_4_test` | Test cases in seven conditions, severe set, `val__stress` | Scoring |
| `PerioMV-Bench_weights.zip` | 63 trained models | Using the models without training |
| `PerioMV-Bench_comparators.zip` | 6 further models (attention and volume fusion) with predictions | Same, for these two |
| `PerioMV-Bench_predictions.zip` | Stored predictions of five models | Redrawing figures, 3D scores |

Check a download with `sha256sum -c SHA256SUMS` and `sha256sum -c ivc/SHA256SUMS`.

**First ten minutes**
```bash
pip install -r requirements.txt
python examples/export_simple.py --split train --limit 20 --out simple_train   # look at the images
python examples/your_own_model.py                                              # train a small model
python -m periomv.evaluate --pred tiny_preds.npz                               # official score
```
**Compare with the published models.** Score your predictions with `periomv.evaluate` and set them beside `results/leaderboard.csv`. To have a result listed, open an issue in the repository with your `scores.json`, the track, the number of seeds, any extra data, and a link to your paper or code.

**Task.** Given 5 radiographs of one three-tooth segment (nominal angles below), predict (a) a bone-loss map in mm on the
mesiodistal x buccolingual plane and (b) the location of each intrabony defect.

| Split | Cases | Defects | Imaging |
|---|---|---|---|
| train | 480 | 745 | source |
| val | 80 | 118 | source + `val__stress` (random mild acquisition per case, for design choices only) |
| test | 120 | 191 | source + 6 shifts, same patients re-imaged |
| test_severe | 120 | 289 | source imaging, advanced disease |

Shifts: `low_dose`, `plate`, `vendor_lut`, `angulation`, `metal`, `compound`. Parameters: `periomv/config.py`.

## Reference models
| Name | What it is |
|---|---|
| `single`, `mv3`, `mv` | Ground-plane fusion of 1, 3 or 5 views |
| `mv_long` | `mv` trained twice as long: the compute-matched control for CrestRay-Net |
| `mv_mixstyle`, `mv_xview`, `mv_photo` | `mv` + MixStyle, cross-view style mixing, photometric augmentation |
| `mv_n48`, `mv_n12`, `mv_sixsite` | `mv` with 48 or 12 labelled cases, or six-site charts only |
| `mv_attn`, `mv_vol` | Attention fusion and volume fusion, 900 steps (`ivc/comparators.py`); results in `ivc/results/all_models.csv` |
| `crest` | CrestRay-Net (`periomv/crest.py`); also outputs a per-cell uncertainty |
| `crest_no_*` | CrestRay-Net with one part removed |
| `crest_drop`, `crest_n48/n12`, `*_semi` | trained for missing views; few labels; few labels plus unlabelled images |

## Tracks
| Track | Train on | Report |
|---|---|---|
| A Full supervision | 480 dense labels | source |
| B Shift generalisation | source images only | 6 shifts, their mean, severe |
| C Few labels | 48 or 12 labelled cases (the other training images may be used unlabelled) | source |
| D Six-site charting | `train_sites.csv` `charted_loss_mm` only | source, map error only |
| E View budget | 1, 3 or 5 views | source |

Always report the whole-map error **and** the error inside defects **and** the surgical-threshold miss rate; the first alone hides failure where disease is.

Rules: choose models and thresholds on `val` only (all 80 labelled validation cases are allowed in Track C; say so); never tune on any `test*` file; declare extra data; report at least 3 seeds.

## Files (`data/`)
- `*_images.npz`: `images` uint8 (N, 5, 224, 320), 0.125 mm pixels; `true_pose` (N, 5, 2) degrees. **true_pose is for analysis only; models may use only the nominal angles.**
- `*_labels.npz`: `H` (N, 72, 32) bone loss in mm below the CEJ plane, 0.5 mm cells; `valid` scoring mask
- `*_defects.csv`: centre, depth, half-widths, wall class. `*_sites.csv`: true and simulated charted loss at six sites per tooth, and root length
- Nominal (horizontal, vertical) angles: (0,0), (-15,0), (15,0), (0,-12), (0,12)
- `x_mm` runs 0 to 36; `y_mm` is centred, -8 to 8. Cell (i, j) centre = (0.5(i+0.5), 0.5(j+0.5) - 8)

## Use
```bash
pip install -r requirements.txt
python -m pytest -q tests                                  # integrity checks
python -m periomv.train --name mv --seed 0 --steps 900     # a baseline
python -m periomv.train_crest --name crest --seed 0 --steps 900   # CrestRay-Net, the reference model
bash run_all.sh 2                                          # all 63 runs in the paper (resumable)
python -m periomv.analyse                                  # all result tables
python -m periomv.evaluate --pred my_preds.npz             # official scorer; format in the file header
python -m periomv.generate --out data                      # regenerate from seeds
python ivc/run_released.py --name mv_vol --seed 0          # run a released attention- or volume-fusion model
modal run --detach modal_app.py                            # optional GPU run of the main study on Modal (this script was never executed by the authors)
```
Headline results (mean of 3 seeds, mean of the six shifts unless stated):

| Model | Map error (mm) | Error inside defects (mm) | MODA | Missed, 3 mm rule | False alarm | Missed, severe set | False alarm, severe set |
|---|---|---|---|---|---|---|---|
| `mv_long` | 0.349 | 1.336 | 0.584 | 43.9% | **31.2%** | 30.9% | 39.3% |
| `mv_photo` | 0.367 | 1.242 | 0.630 | 34.3% | 46.6% | 62.1% | 17.9% |
| `mv_attn` | 0.377 | 1.193 | 0.606 | 32.2% | 44.9% | 32.4% | 26.2% |
| `mv_vol` | 0.358 | 1.185 | 0.636 | 29.3% | 51.6% | **25.0%** | 35.3% |
| `crest` | **0.299** | **1.075** | **0.661** | **25.9%** | 39.0% | 37.6% | **10.7%** |

No model is best throughout. On the standard images `mv_vol` missed 16% of deep defects and `crest` 21%; `mv_vol` raised more false alarms. Always read the missed and false-alarm rates together. `mv_attn` and `mv_vol` were added after the test set had been scored and were not tuned on it.

Open problems: severe disease, learning from few or no labels, and missing views. In our ablation only crest tracing clearly helped; a simpler network may do better.

### 3D reconstruction
Each bone map is a surface in 3D. `python -m periomv.surface3d` scores it (surface distance, share within 0.5 mm, defect volume) and writes `results/surface3d.csv` and `surface3d_paired.csv`; `python docs/figure3d.py` draws it (needs `pip install pyvista`). For your own maps, call `periomv.surface3d.case(true_map, your_map, valid, defects)`; it returns the values in the order of `surface3d.M`.

| Angles | Surface distance (mm) | Within 0.5 mm | Near defects (mm) |
|---|---|---|---|
| 1 | 0.461 | 66% | 0.860 |
| 3 | 0.381 | 74% | 0.646 |
| 5 | 0.259 | 88% | 0.539 |
| 5, `mv_long` | 0.220 | 92% | 0.530 |
| 5, `crest` | 0.217 | 92% | 0.481 |

Standard test images, mean of three seeds.

Results: `results/leaderboard.csv` (mean, SD over seeds, bootstrap 95% CI over cases), `per_seed.csv`, `uncertainty.csv`, `missing_views.csv`, `radius_sensitivity.csv`, `results/paired_comparisons.csv` (paired bootstrap 95% CI).
The released baselines were trained on CPU. Regenerated labels match exactly; image pixels and trained weights may differ slightly across hardware and library versions.

## What is new, and what is not
Multi-angle simulated periapicals already exist (PhysioNet multimodal dental dataset, Sci Data 2024;11:1291: three views per tooth from real scans, controlled access, no bone-loss or defect labels described). Closest datasets are compared in Table 1 of the paper. PerioMV-Bench combines ten features: five angles with an exact 3D bone map; detection scores adapted to defects; physics-based images; wall types; the same patients under every condition; six shifts; a severe-disease set; 12/48/480 labels; six-site charts; one/three/five angles.

## Image size
Released images are 320 x 224 (0.125 mm). `load(...)` returns 2 x 2 averages (160 x 112), the input of the reference models; `load(..., native=True)` returns full resolution. Say which you used.

## Trained weights
`weights/` holds the final weights of the 63 runs of the main study (`<name>_s<seed>.pt`, seeds 0-2) and `thresholds.json`. No training is needed to reproduce the scores or to compare a new method:
```bash
python -m periomv.pretrained --name crest --seed 0 --out my_preds.npz
python -m periomv.evaluate --pred my_preds.npz
```
To use a model as a starting point: `from periomv.pretrained import load_model, run; net, thr = load_model("crest", 0)`. If you fine-tune released weights, say so and name the file.
The six attention- and volume-fusion models are in `ivc/preds/` and are run with `ivc/run_released.py`.
The weights were trained on simulated images only. They have not been tested on real radiographs and must not be used on patients.

## Metrics
Map: MAE, RMSE, bias, fraction within 1 mm, and MAE within 2 mm of a defect centre. Detection: one-to-one matching within 2 mm;
**Surgical-threshold miss rate** (`miss3`): among defects whose true intrabony depth is 3 mm or more, the share predicted below 3 mm; `over3` is the reverse error. The same rule reads the true and predicted maps (`metrics.intrabony`).
MODA = 1 - (FP+FN)/GT; MODP = mean of (1 - distance/2 mm) over matches; precision, recall, F1, recall by wall class.

`mv_xview` is our own approximation, written from the public abstract and preview of SPUMix (doi:10.1016/j.imavis.2026.106334). It is not the authors' code and must not be cited as SPUMix's performance.

## Licence
Free to use, share and adapt, including commercially, **provided you credit the source**.
- Data, trained weights and documentation: Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/
- Code: MIT (see `LICENSE`)
- A few figures in `docs/fig` and `ivc/fig` show real films for comparison. They come from DenPAR (doi:10.5281/zenodo.16645076) and the Dental RVG X-ray set (doi:10.17632/7pz9rrrr9n.1), both CC BY 4.0; credit those sources if you reuse them. The dataset itself contains no real films.

This repository holds the code, documents and result tables. Images, dense labels, weights and predictions are in the Zenodo record.

## Please cite
Cite both the article and the dataset; see `CITATION.cff`. Dataset DOI: https://doi.org/10.5281/zenodo.25825347.
