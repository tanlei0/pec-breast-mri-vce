# Reproducibility record

## Paper configuration

- Backbone: FLUX.2 [klein] Base 9B
- Adapter: condition-token-only rank-128 LoRA, alpha 128
- Reference attention: causal, with per-layer reference K/V caching
- Canvas: 512×512
- Training: 20 epochs, AdamW, learning rate 1e-4, BF16; 6 processes × 6 samples
  per GPU = global batch 36
- Training seed: 20260522
- ROI loss: lambda 4 with mean-normalized weights
- Sampling: at most eight axial tumour-positive slices per patient
- Inference: 30 steps, seed 20260627. The archived command requested guidance
  3.0, but the FLUX.2 Klein K/V pipeline API does not expose classifier-free
  guidance; the public runner emits a warning and does not apply that value.
- Prompt conditioning: released fixed BF16 embedding
  `prompt/prompt_da_peakpost_bf16.pt` (512 tokens, text layers 9/18/27)
- PEC: pre-contrast finite minimum and source-predicted target Q99.99, gamma 2.2

The full machine-readable settings are in `configs/`.

Exact generator launch:

```bash
NUM_PROCESSES=6 PER_GPU_BATCH=6 bash recipes/train_generator.sh
```

## Recorded software environment

The reported experiments used Python 3.11, PyTorch 2.10.0,
torchvision 0.25.0, Accelerate 1.13.0, a FLUX.2-capable development snapshot of
Diffusers commit `ed0711878cfed79aba2e4cf0712b2fcd8bead577` (reported as
0.39.0.dev0), Transformers 5.9.0, SimpleITK 2.5.5, and NumPy 2.4.6.
[`requirements-repro.txt`](../requirements-repro.txt) pins the critical
reproduction environment; `pyproject.toml` provides supported dependency
ranges for normal installation. TensorBoard is declared because it is the
default Accelerate logging backend.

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
