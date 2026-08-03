# Predictive Enhancement Calibration for Breast MRI VCE

Official implementation of **Predictive Enhancement Calibration (PEC)** for
latent breast MRI virtual contrast enhancement, accepted as an oral paper at
the MICCAI 2026 MAMA-SYNTH Challenge.

[Paper (OpenReview)](https://openreview.net/forum?id=6UhQ7kz6i8) ·
[Data guide](docs/DATA.md) · [Model guide](docs/MODELS.md) ·
[Reproducibility record](docs/REPRODUCIBILITY.md)

![PEC–FLUX.2 architecture](assets/architecture.png)

PEC treats MRI-to-codec intensity mapping as part of the learned interface. It
predicts a target enhancement endpoint from the pre-contrast image and uses the
same case-adaptive coordinate for source encoding and output decoding. The VCE
generator adapts a frozen FLUX.2 [klein] Base 9B model with a rank-128
reference-conditioning LoRA and an ROI-weighted flow loss.

## Results

Near-matched final-epoch synthesis on MAMA100:

| Coordinate | MSE ↓ | LPIPS ↓ | SSIM tumour ↑ | FRD ↓ | AUROC contrast ↑ | AUROC ROI ↑ | Dice ↑ | HD95 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Separate source/target | .9096 | .1079 | .4837 | 4.8870 | .8962 | .4395 | .5845 | 92.07 |
| Shared fixed-wide | .8116 | .1042 | .4749 | 4.8381 | .9006 | .4237 | .5473 | 96.70 |
| **Shared PEC** | **.7493** | **.1017** | **.4859** | **4.4295** | **.9110** | **.4496** | **.5882** | **90.75** |

MSE and LPIPS improvements over the matched fixed-wide generator have paired
95% bootstrap intervals that exclude zero. FRD and AUROCs are cohort-level
point estimates. See `results/` for machine-readable values.

![Qualitative MAMA100 comparison](assets/qualitative.png)

## Quick start

### 1. Install

```bash
git clone https://github.com/tanlei0/pec-breast-mri-vce.git
cd pec-breast-mri-vce
conda env create -f environment.yml
conda activate pec-vce
```

FLUX.2 support requires a compatible development/release version of Diffusers.
The exact recorded environment is listed in
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

### 2. Obtain models and data

- Accept the license for
  [FLUX.2 [klein] Base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B).
- Follow [docs/DATA.md](docs/DATA.md) to obtain MAMA-MIA and reproduce the
  top-eight training data and MAMA100 split.
- The original challenge adapter and PEC predictor will be published on Hugging
  Face after their model card and checksums are finalized. Quantized copies of
  the base model will not be uploaded.

### 3. Train the endpoint predictor

```bash
python scripts/build_predictor_cache.py --config configs/pec_predictor.yaml
python scripts/train_predictor.py --config configs/pec_predictor.yaml
python scripts/evaluate_predictor.py --config configs/pec_predictor.yaml
```

### 4. Train the generator

```bash
NUM_PROCESSES=8 PER_GPU_BATCH=4 bash recipes/train_generator.sh
```

Adjust per-GPU batch size to available memory. The paper used a global batch of
36 for PEC; the optimizer and epoch budget are unchanged by the convenience
recipe.

### 5. Inference

After downloading the released challenge artifacts:

```bash
bash recipes/infer_mama100.sh
```

Standard inference loads the base model in BF16. To recreate the challenge's
FP8 base-transformer runtime, see [docs/MODELS.md](docs/MODELS.md).

## Repository layout

```text
assets/      Paper figures
configs/     Paper configuration records
docs/        Data, model, and reproducibility guides
recipes/     Reproduction entry points
results/     Published MAMA100 summaries
scripts/     Data preparation, training, inference, and conversion
splits/      Public case-ID manifests
src/         PEC predictor and FLUX.2 reference-conditioning implementation
```

## Data and intended use

This is research code for image synthesis experiments, not a medical device or
a tool for clinical decision-making. No patient images are redistributed.
Please follow the licenses and data-use agreements of MAMA-MIA, Yunnan, and
FLUX.2. See [MODEL_LICENSE.md](MODEL_LICENSE.md) for the release boundary.

## Citation

Camera-ready citation metadata will be added after the proceedings record is
finalized.

## License

Repository-authored code is released under Apache-2.0. External models and data
retain their original licenses.
