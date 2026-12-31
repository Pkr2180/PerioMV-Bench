# Analyses added for the journal version
Added after the test set had been scored. No released model was changed.

| File | Purpose |
|---|---|
| `validate_simulator.py` | Projector and noise against closed-form solutions; depth rule against the generator |
| `comparators.py`, `modal_comparators.py`, `run_comparators.sh` | Attention fusion and volume fusion, three seeds each, settings inherited from the main study. The reported runs used Modal (one NVIDIA T4 per run). One processor run (attention fusion, seed 0) had been started before the move; it was set aside without being scored |
| `analyse_ivc.py` | AUROC, paired differences with case and seed resampling, Holm correction, threshold checks, effects of each shift |
| `by_condition.py` | Scores in each imaging condition and operating curves for five networks (Figs. 6 and 7) |
| `realism_numbers.py` | Numbers for the comparison with real radiographs |
| `figures_ivc.py` | Figures of the article |
| `results/` | Output tables |

Run from the repository root with the data and weights from Zenodo unpacked beside the code. Predictions are not stored in the repository.
