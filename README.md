<div align="center">

# Predictive Enhancement Calibration for Latent Breast MRI VCE

**Official implementation of our MAMA-SYNTH Challenge oral paper at MICCAI 2026 and Top-3 submission**

Source-predictive, shared intensity calibration for adapting latent
natural-image generators to breast MRI virtual contrast enhancement.

<p>
  <a href="https://arxiv.org/abs/2608.03612"><img alt="arXiv paper" src="https://img.shields.io/badge/arXiv-2608.03612-B31B1B?style=flat-square&logo=arxiv&logoColor=white"></a>
  <a href="https://huggingface.co/QinLei086/pec-breast-mri-vce"><img alt="Hugging Face model weights" src="https://img.shields.io/badge/Models-Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black"></a>
  <a href="https://huggingface.co/spaces/QinLei086/pec-breast-mri-vce"><img alt="Interactive Hugging Face Space" src="https://img.shields.io/badge/Demo-Hugging%20Face%20Space-FFD21E?style=flat-square&logo=huggingface&logoColor=black"></a>
  <img alt="MICCAI 2026 MAMA-SYNTH Challenge oral" src="https://img.shields.io/badge/MICCAI%202026-Challenge%20Oral-6C5CE7?style=flat-square">
  <a href="https://www.ub.edu/mama-synth/mama-synth.html#final-rankings"><img alt="MAMA-SYNTH Top-3 submission" src="https://img.shields.io/badge/MAMA--SYNTH-Top--3%20Submission-00B8D9?style=flat-square"></a>
</p>

<p>
  <a href="./LICENSE"><img alt="Apache 2.0 license" src="https://img.shields.io/badge/License-Apache--2.0-2EA44F?style=flat-square&logo=apache&logoColor=white"></a>
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="PyTorch 2.10" src="https://img.shields.io/badge/PyTorch-2.10-EE4C2C?style=flat-square&logo=pytorch&logoColor=white">
</p>

<p><a href="https://arxiv.org/abs/2608.03612">Paper</a> · <a href="https://huggingface.co/spaces/QinLei086/pec-breast-mri-vce">Demo</a> · <a href="docs/DATA.md">Data</a> · <a href="docs/MODELS.md">Models</a> · <a href="docs/REPRODUCIBILITY.md">Reproducibility</a> · <a href="results/">Results</a> · <a href="#citation">Citation</a></p>

</div>

> **TL;DR.** MRI has no canonical intensity scale, while pretrained
> natural-image autoencoders expect a bounded input. PEC predicts an enhancement
> endpoint from the pre-contrast image and uses one case-adaptive coordinate for
> source encoding and output decoding.

## Abstract

Virtual contrast enhancement (VCE) synthesizes enhanced breast MR images from
pre-contrast acquisitions. Modern latent generators offer strong image priors,
but their bounded natural-image autoencoders conflict with the non-canonical
intensity scale of MRI. We show that the upper bound can alter radiomic fidelity
before generation, while scaling source and target independently creates a
coordinate inconsistency. We propose Predictive Enhancement Calibration (PEC),
which represents each pair in a shared, case-adaptive coordinate during training
and predicts its unavailable upper endpoint from the pre-contrast image at
inference. We integrate PEC with a pretrained FLUX latent flow transformer via
parameter-efficient reference conditioning. Target round trips first isolate
representation loss before generation; near-matched conditional models then
compare PEC with fixed-wide and separate coordinates under comparable training
budgets and backbone settings. On the fixed internal MAMA100 development cohort,
PEC improves all eight point estimates in this source-only VCE setting, with
paired evidence strongest for MSE and LPIPS.

## Challenge objective

<p align="center">
  <a href="https://mamasynth.grand-challenge.org/">
    <img src="assets/mama_synth_challenge_objective.png" width="100%" alt="MAMA-SYNTH challenge objective: synthesize peak-enhancement breast MRI from a pre-contrast acquisition">
  </a>
</p>
<p align="center"><em>
The MAMA-SYNTH task synthesizes peak-enhancement breast MRI from a pre-contrast
acquisition. Image courtesy of the challenge organizers.
</em></p>

## 🗞️ News

- **2026-08-08:** The interactive [Hugging Face Space](https://huggingface.co/spaces/QinLei086/pec-breast-mri-vce)
  is available with paper-compatible float MRI inputs and public Yunnan examples.
- **2026-08-04:** The verified original challenge weights are available on
  [Hugging Face](https://huggingface.co/QinLei086/pec-breast-mri-vce).
- **2026-08-01:** Accepted for an **oral presentation** at the MICCAI 2026
  MAMA-SYNTH Challenge. Team **tanlei086** achieved a
  [Top-3 challenge submission](https://www.ub.edu/mama-synth/mama-synth.html#final-rankings).

## ✨ Highlights

- **Problem-oriented interface:** isolates intensity-representation loss before
  conditional generation through target round-trip experiments.
- **Source-only calibration:** predicts the unavailable post-contrast endpoint
  from 47 pre-contrast intensity statistics.
- **Shared coordinate:** encodes the source and decodes the synthetic target in
  the same patient-specific intensity system.
- **Parameter-efficient VCE:** adapts a frozen FLUX.2 [klein] Base 9B backbone
  with condition-token LoRA, reference attention, and an ROI-weighted flow loss.
- **Reproducible evaluation:** releases configurations, scripts, the MAMA100
  case-ID manifest, and machine-readable paper results.

## 🧠 Method

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="PEC and FLUX.2 architecture">
</p>
<p align="center"><em>
PEC predicts a source-only intensity coordinate and couples it to a
reference-conditioned FLUX.2 latent generator.
</em></p>

The endpoint predictor is supervised with the target's high-intensity
quantile during training, but inference requires only the pre-contrast image.
The target image and tumour mask are not used at inference.

## 📊 Results

Near-matched, final-epoch synthesis results on the fixed **MAMA100**
development cohort:

| Intensity coordinate | MSE ↓ | LPIPS ↓ | SSIM tumour ↑ | FRD ↓ | AUROC contrast ↑ | AUROC ROI ↑ | Dice ↑ | HD95 ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Separate source/target | .9096 | .1079 | .4837 | 4.8870 | .8962 | .4395 | .5845 | 92.07 |
| Shared fixed-wide | .8116 | .1042 | .4749 | 4.8381 | .9006 | .4237 | .5473 | 96.70 |
| **Shared PEC** | **.7493** | **.1017** | **.4859** | **4.4295** | **.9110** | **.4496** | **.5882** | **90.75** |

MSE and LPIPS improvements over the matched fixed-wide generator have paired
95% bootstrap intervals that exclude zero. FRD and AUROCs are cohort-level
point estimates. Machine-readable values and intervals are available in
[`results/`](results/).

<p align="center">
  <img src="assets/qualitative.png" width="88%" alt="Qualitative MAMA100 comparison">
</p>
<p align="center"><em>
Acquired peak contrast, separate-coordinate synthesis, and shared PEC
synthesis with matched lesion crops.
</em></p>

<details>
<summary><strong>PEC predictor convergence diagnostics</strong></summary>

<p align="center">
  <img src="results/training/pec_predictor_training_curves.png" width="92%" alt="PEC endpoint predictor training curves">
</p>

The identifier-free epoch history and checkpoint-selection note are available
in [`results/training/`](results/training/).

</details>

## 🚀 Quick start

### 1. Install

```bash
git clone https://github.com/tanlei0/pec-breast-mri-vce.git
cd pec-breast-mri-vce
conda env create -f environment.yml
conda activate pec-vce
```

FLUX.2 support requires the recorded Diffusers development snapshot. The exact
software versions are listed in
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

### 2. Obtain the base model and data

1. Accept the license for
   [FLUX.2 [klein] Base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B).
2. Follow [`docs/DATA.md`](docs/DATA.md) to obtain
   [MAMA-MIA](https://github.com/LidiaGarrucho/MAMA-MIA), run the official
   MAMA-SYNTH preprocessing, and reconstruct the paper splits. Reproducing PEC
   predictor training additionally requires the public Yunnan DCE-MRI dataset.
3. Follow [`docs/MODELS.md`](docs/MODELS.md) for the adapter, PEC predictor,
   and optional local FP8 conversion.

No patient images or FLUX.2 base-model weights are redistributed here.

### 3. Train the endpoint predictor

Download and convert the public Yunnan archives, then build the slice manifest
and exact 70:30 predictor mixture (see [`docs/DATA.md`](docs/DATA.md) for the
complete data contract):

```bash
python scripts/build_mama_slice_manifest.py \
  --mama-root /path/to/MAMA-MIA \
  --stats-file external/mama-synth/src/preprocessing/training_pre_stats.json \
  --out-dir data/processed/mama_source \
  --strict-paper-counts

bash scripts/download_yunnan100.sh data/raw/yunnan100_zips

python scripts/prepare_yunnan_raw.py \
  --source-dir data/raw/yunnan100_zips \
  --output-dir data/raw/Yunnan100_MAMA_like

python scripts/build_yunnan_predictor_dataset.py \
  --yunnan-root data/raw/Yunnan100_MAMA_like \
  --stats-file external/mama-synth/src/preprocessing/training_pre_stats.json \
  --out-dir data/processed/predictor/yunnan

python scripts/build_predictor_manifests.py \
  --mama-jsonl data/processed/mama_source/train.jsonl \
  --mama-root /path/to/MAMA-MIA \
  --stats-file external/mama-synth/src/preprocessing/training_pre_stats.json \
  --yunnan-jsonl data/processed/predictor/yunnan/yunnan_all_multislice.jsonl \
  --out-dir data/processed/predictor \
  --strict-paper-counts

python scripts/build_predictor_cache.py --config configs/pec_predictor.yaml
python scripts/train_predictor.py --config configs/pec_predictor.yaml
python scripts/evaluate_predictor.py --config configs/pec_predictor.yaml
```

### 4. Train the VCE generator

```bash
python scripts/build_pec_top8_dataset.py \
  --source-jsonl data/processed/mama_source/train.jsonl \
  --mama-root /path/to/MAMA-MIA \
  --stats-file external/mama-synth/src/preprocessing/training_pre_stats.json \
  --out-dir data/processed/pec_top8 \
  --top-k 8 \
  --strict-paper-counts

NUM_PROCESSES=6 PER_GPU_BATCH=6 bash recipes/train_generator.sh
```

This is the archived challenge configuration: six processes, six samples per
GPU, and a global batch size of 36. Before loading the 9B backbone, validate all
JSONL records and images with:

```bash
python scripts/train_generator.py \
  --config configs/generator_pec.yaml \
  --output-dir outputs/generator_preflight \
  --validate-only
```

### 5. Run inference

After reconstructing `data/processed/mama_source/mama100/source.jsonl`, the recipe downloads
the released artifacts, predicts endpoints, encodes PEC source PNGs, loads the
fixed challenge prompt embedding, and runs FLUX.2:

```bash
bash recipes/infer_mama100.sh
```

Standard research inference uses the licensed FLUX.2 base model in BF16. To
recreate the challenge's FP8 base-transformer runtime locally, see
[`docs/MODELS.md`](docs/MODELS.md).

<a id="paper-and-model-release"></a>
## 📦 Resources

| Artifact | Status | Location |
|:--|:--|:--|
| arXiv preprint | **Available** | [arXiv:2608.03612](https://arxiv.org/abs/2608.03612) |
| Original challenge LoRA + PEC predictor | **Available** | [Hugging Face](https://huggingface.co/QinLei086/pec-breast-mri-vce) |
| Interactive research demo | **Available** | [Hugging Face Space](https://huggingface.co/spaces/QinLei086/pec-breast-mri-vce) |
| FLUX.2 base model | External dependency | [Black Forest Labs](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) |
| MAMA-MIA images | External dataset | [Dataset repository](https://github.com/LidiaGarrucho/MAMA-MIA) |
| Yunnan predictor data | External dataset | [Zenodo:8068383](https://doi.org/10.5281/zenodo.8068383) |
| MAMA-SYNTH challenge | Benchmark | [Grand Challenge](https://mamasynth.grand-challenge.org/) |

The Hugging Face release contains the original, unquantized challenge
adapter and PEC predictor. It will not redistribute FLUX.2 base weights.
BF16/FP8 preparation scripts remain in this repository.

## 🗂️ Repository map

| Path | Purpose |
|:--|:--|
| [`assets/`](assets/) | Challenge objective, architecture, and qualitative figures |
| [`configs/`](configs/) | Predictor and generator experiment configurations |
| [`docs/DATA.md`](docs/DATA.md) | Dataset access, preprocessing, and split reconstruction |
| [`docs/MODELS.md`](docs/MODELS.md) | Weight-release boundary and runtime precision |
| [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) | Recorded environment and evaluation contract |
| [`metadata/`](metadata/) | Non-image Yunnan phase-verification contract |
| [`recipes/`](recipes/) | End-to-end training and inference entry points |
| [`results/`](results/) | Machine-readable MAMA100 metrics, intervals, and sanitized training traces |
| [`scripts/`](scripts/) | Data preparation, training, inference, evaluation, and conversion |
| [`splits/`](splits/) | Public case-ID manifests without patient images |
| [`src/`](src/) | PEC predictor and FLUX.2 reference-conditioning implementation |
| [`tests/`](tests/) | Lightweight NIfTI/MHA conversion and preflight checks |
| [`requirements-repro.txt`](requirements-repro.txt) | Recorded critical package versions |

## 🩺 Intended use

This repository is research code for breast MRI image-synthesis experiments.
It is **not a medical device** and must not be used for clinical diagnosis or
treatment decisions. Users are responsible for following the licenses and
data-use agreements of all external models and datasets. See
[`MODEL_LICENSE.md`](MODEL_LICENSE.md) for the release boundary.

## 🙏 Acknowledgements

We gratefully acknowledge the open-source projects, datasets, and prior
implementations that informed this work:

- [**FLUX.2**](https://github.com/black-forest-labs/flux2) for the pretrained
  latent flow-transformer backbone and official inference implementation.
- [**EasyControl**](https://github.com/Xiaojiu-z/EasyControl) for the efficient
  condition-token adaptation and reference-control design that inspired our
  FLUX.2 integration.
- [**MAMA-MIA**](https://github.com/LidiaGarrucho/MAMA-MIA) for the public
  multi-centre breast DCE-MRI dataset and expert annotations.
- [**MAMA-SYNTH**](https://github.com/mama-research/mama-synth) for the
  challenge, preprocessing code, evaluation protocol, and reproducibility
  infrastructure.
- [**Yunnan breast DCE-MRI**](https://doi.org/10.5281/zenodo.8068383) for the
  public images and provided tumour and whole-breast annotations used to fit
  and validate the PEC endpoint predictor (CC BY 4.0).
- [**conditional-diffusion-breast-MRI**](https://github.com/sebastibar/conditional-diffusion-breast-MRI)
  for an earlier conditional-diffusion implementation and sampling strategy
  that helped inform our experimental design.

We thank the maintainers and contributors of these projects for making their
work available to the medical-imaging community.

<a id="citation"></a>
## 📝 Citation

Please cite the [arXiv preprint](https://arxiv.org/abs/2608.03612) or use the
repository's [`CITATION.cff`](CITATION.cff).

```bibtex
@misc{lei2026predictiveenhancementcalibrationlatent,
  title         = {Predictive Enhancement Calibration for Latent Breast MRI
                   Virtual Contrast Enhancement},
  author        = {Qin Lei and Hao Wu},
  year          = {2026},
  eprint        = {2608.03612},
  archivePrefix = {arXiv},
  primaryClass  = {eess.IV},
  url           = {https://arxiv.org/abs/2608.03612}
}
```

## 📬 Contact

**Dr. Qin Lei**<br>
Email: [qinlei@hospital.cqmu.edu.cn](mailto:qinlei@hospital.cqmu.edu.cn)

## 📄 License

Repository-authored code is released under the
[Apache License 2.0](LICENSE). External models, datasets, and third-party code
retain their original licenses and terms.
