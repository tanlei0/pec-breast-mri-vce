# Sanitized training traces

This directory contains aggregate diagnostics exported from the final PEC
endpoint-predictor run. They are provided to make convergence and checkpoint
selection inspectable; they are not additional test results.

- `pec_predictor_history.csv` retains epoch, train/validation loss, Q99.99
  endpoint MAE, validation correlation, and learning rate.
- `pec_predictor_training_curves.png` visualizes the same aggregate history.
- The released predictor checkpoint was selected at epoch 16 by the held-out
  Yunnan validation Q99.99 upper-endpoint MAE (`0.3288`).

No patient identifiers, image paths, per-case predictions, or raw experiment
logs are included. The generator archive records checkpoint steps but does not
contain a trustworthy epoch-level loss history, so a synthetic generator curve
is deliberately not published.
