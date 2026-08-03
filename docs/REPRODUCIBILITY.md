# Reproducibility record

## Paper configuration

- Backbone: FLUX.2 [klein] Base 9B
- Adapter: condition-token-only rank-128 LoRA, alpha 128
- Reference attention: causal, with per-layer reference K/V caching
- Canvas: 512×512
- Training: 20 epochs, AdamW, learning rate 1e-4, BF16
- Training seed: 20260522
- ROI loss: lambda 4 with mean-normalized weights
- Sampling: at most eight axial tumour-positive slices per patient
- Inference: 30 steps, guidance 3.0, seed 20260627
- Prompt: `synthetic post-contrast breast DCE-MRI slice, same anatomy, z-score normalized`
- PEC: pre-contrast finite minimum and source-predicted target Q99.99, gamma 2.2

The full machine-readable settings are in `configs/`.

## Recorded software environment

The camera-ready experiments used Python 3.11, PyTorch 2.10.0,
torchvision 0.25.0, Accelerate 1.13.0, a FLUX.2-capable development snapshot of
Diffusers commit `ed0711878cfed79aba2e4cf0712b2fcd8bead577` (reported as
0.39.0.dev0), Transformers 5.9.0, SimpleITK 2.5.5, and NumPy 2.4.6.

Because FLUX.2 support was developed rapidly, record `pip freeze`, GPU model,
CUDA version, Git commit, and artifact hashes for every reproduced run.

## Evaluation

Use the official MAMA-SYNTH evaluator at commit
`25f8e6e06f84be3c7a0d61bbbc853165dc14b5a8`. The compact values reported in the
paper are in `results/mama100_metrics.csv`; paired PEC-versus-fixed-wide
bootstrap intervals are in
`results/pec_vs_fixedwide_bootstrap_mama100.json`.

MAMA100 was the fixed development cohort used throughout the project. It is not
the challenge's hidden final test set.
