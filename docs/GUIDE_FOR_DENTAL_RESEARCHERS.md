# Guide for periodontal and dental researchers
You do not need to train a model to use this dataset. All images are simulated. Nothing here may be used to diagnose or treat patients.

## Get pictures and a spreadsheet
1. Unzip the code and the data zip files into the same place, so that they share one `PerioMV-Bench` folder.
2. Install Python, open a terminal in that folder and run `pip install -r requirements.txt`.
3. Run `python examples/export_simple.py --split train --limit 20 --out simple_train`. Leave out `--limit 20` for all cases.

You get five PNG images per case, `cases.csv` and `defects.csv`, which open in any image viewer and in Excel.

## What one case is
Three neighbouring teeth, imaged from five angles as periapical films: straight, 15 degrees from either side, and 12 degrees from above or below. The true bone level is known everywhere around the teeth because the images were made from it.

| Column | Meaning |
|---|---|
| `case` | Case number. Image `0007_view3.png` is case 7, third angle |
| `has_defect_3mm_or_more` | 1 if any intrabony defect is at least 3 mm deep |
| `mean_bone_loss_mm`, `max_bone_loss_mm` | Distance from the cemento-enamel junction to the bone |
| `mesiodistal_mm`, `buccolingual_mm` | Position of the defect centre |
| `intrabony_depth_mm` | Depth of the defect below the surrounding bone. Use this one for clinical questions |
| `wall_type` | One-wall, two-wall, three-wall or crater |

In the original file `data/*_defects.csv`, `depth_mm` is the depth given to the simulator. It differs slightly from `intrabony_depth_mm`, which is measured on the finished bone surface. `data/*_sites.csv` has six sites per tooth with the true loss, a charted loss with simulated probing error, and the root length.

## Questions you could study
- How well do clinicians judge defect depth from one film, and does a second or third angle help?
- Which wall types are missed most often?
- How much do low dose, a wrong beam angle or image processing change a reading of the same patient?
- How much of a defect does a six-site chart capture?
- Can students improve when they are shown the true surface after each case?

A reader study needs your own ethics approval if your institution requires it, because the readers are participants.

## What the images lack
Implants, crowns, root canal treatment, periapical lesions and furcation defects are not included. Teeth are more regular and bone is smoother than in real films. Defects are more common than in patients, so do not estimate prevalence from this dataset. No model here has been tested on real radiographs.

## Words used in the result tables
| Term | Meaning |
|---|---|
| Map error (MAE) | Average difference from the true bone level, in mm |
| Error inside defects | The same, within 2 mm of a defect centre |
| Missed (`miss3`) | Share of defects of 3 mm or more that the model reads as shallower than 3 mm |
| False alarm (`over3`) | Share of shallower defects that the model reads as 3 mm or more |
| MODA | Detection score: 1 is perfect; missed and false detections lower it |
| AUROC | How well predicted depth separates deep from shallow defects: 0.5 is chance, 1 is perfect |
