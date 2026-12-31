# Realism check
Targets (DenPAR, CC BY 4.0, doi:10.5281/zenodo.16645076): bone levels of 200 images from https://github.com/Pkr2180/opengeotrust-periosam-denpar (100 for tuning, 100 for checking) and nine films for brightness and texture.
Held out until the simulator was fixed: clinic films, doi:10.17632/7pz9rrrr9n.1 (16 chosen, 15 scorable); regions were placed before scoring.
`mix.py` disease mix; `calib.py` brightness and texture; `heldout.py` clinic films; `check2.py` final comparison; `fig2.py` Figure 9. These are the working scripts of the study: they expect the two sources as `own/` and `ext_Dental-RVG-a/` in this folder. The measured values are in the csv and json files.
`build_set.py` and `machine_check.py`: can a simple classifier tell real from simulated? Yes (texture 48 of 48).
