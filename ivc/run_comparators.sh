#!/bin/bash
# Resumable: python ivc/comparators.py for both families, three seeds, 900 steps (the length used for every full-supervision model except mv_long).
cd "$(dirname "$0")/.."
for s in 0 1 2; do for n in mv_attn mv_vol; do [ -f ivc/preds/${n}_s$s.npz ] || nice -n 10 python ivc/comparators.py --name $n --seed $s --steps 900 --threads 3 --out ivc/preds > ivc/logs/${n}_s$s.log 2>&1; done; done
