<div align="center">

# Predictive Enhancement Calibration for Latent Breast MRI VCE

**Official implementation of our MICCAI 2026 MAMA-SYNTH oral paper**

Source-predictive, shared intensity calibration for adapting latent
natural-image generators to breast MRI virtual contrast enhancement.

<p>
  <a href="https://openreview.net/forum?id=6UhQ7kz6i8"><img alt="Paper on OpenReview" src="https://img.shields.io/badge/Paper-OpenReview-8C1B13?style=flat-square"></a>
  <a href="#paper-and-model-release"><img alt="arXiv coming soon" src="https://img.shields.io/badge/arXiv-coming%20soon-B31B1B?style=flat-square&logo=arxiv&logoColor=white"></a>
  <a href="https://huggingface.co/QinLei086/pec-breast-mri-vce"><img alt="Hugging Face model weights" src="https://img.shields.io/badge/Models-Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black"></a>
  <img alt="MICCAI 2026 oral" src="https://img.shields.io/badge/MICCAI%202026-Accepted%20%28Oral%29-6C5CE7?style=flat-square">
</p>

<p>
  <a href="./LICENSE"><img alt="Apache 2.0 license" src="https://img.shields.io/badge/License-Apache--2.0-2EA44F?style=flat-square&logo=apache&logoColor=white"></a>
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="PyTorch 2.10" src="https://img.shields.io/badge/PyTorch-2.10-EE4C2C?style=flat-square&logo=pytorch&logoColor=white">
  <a href="https://github.com/tanlei0/pec-breast-mri-vce/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/tanlei0/pec-breast-mri-vce?style=flat-square&logo=github"></a>
</p>

<p><a href="https://openreview.net/forum?id=6UhQ7kz6i8">Paper</a> · <a href="docs/DATA.md">Data</a> · <a href="docs/MODELS.md">Models</a> · <a href="docs/REPRODUCIBILITY.md">Reproducibility</a> · <a href="results/">Results</a> · <a href="#citation">Citation</a></p>

</div>

> **TL;DR.** MRI has no canonical intensity scale, while pretrained
> natural-image autoencoders expect a bounded input. PEC predicts an enhancement
> endpoint from the pre-contrast image and uses one case-adaptive coordinate for
> source encoding and output decoding.

## 🗞️ News

- **2026-08-04:** Released the verified original challenge artifacts on
  [Hugging Face](https://huggingface.co/QinLei086/pec-breast-mri-vce).
- **2026-08-04:** Camera-ready manuscript submitted; public release
  documentation is being finalized.
- **2026-08-01:** Accepted for an **oral presentation** at the MICCAI 2026
  MAMA-SYNTH Challenge.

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
   MAMA-SYNTH preprocessing, and reconstruct the paper splits.
3. Follow [`docs/MODELS.md`](docs/MODELS.md) for the adapter, PEC predictor,
   and optional local FP8 conversion.

No patient images or FLUX.2 base-model weights are redistributed here.

### 3. Train the endpoint predictor

```bash
python scripts/build_predictor_cache.py --config configs/pec_predictor.yaml
python scripts/train_predictor.py --config configs/pec_predictor.yaml
python scripts/evaluate_predictor.py --config configs/pec_predictor.yaml
```

### 4. Train the VCE generator

```bash
NUM_PROCESSES=8 PER_GPU_BATCH=4 bash recipes/train_generator.sh
```

Adjust the per-GPU batch size to available memory. The paper used a global
batch size of 36 for PEC; the configuration records the optimizer and epoch
budget.

### 5. Run inference

After downloading the released challenge artifacts from
[Hugging Face](https://huggingface.co/QinLei086/pec-breast-mri-vce):

```bash
bash recipes/infer_mama100.sh
```

Standard research inference uses the licensed FLUX.2 base model in BF16. To
recreate the challenge's FP8 base-transformer runtime locally, see
[`docs/MODELS.md`](docs/MODELS.md).

<a id="paper-and-model-release"></a>
## 📦 Paper and model release

The repository keeps stable locations for the paper and model artifacts while
their permanent identifiers are being prepared.

| Artifact | Status | Location |
|:--|:--|:--|
| Camera-ready paper | Available | [OpenReview](https://openreview.net/forum?id=6UhQ7kz6i8) |
| arXiv preprint | **Reserved — coming soon** | The arXiv badge and citation will be activated after an identifier is assigned |
| Original challenge LoRA + PEC predictor | **Available** | [Hugging Face](https://huggingface.co/QinLei086/pec-breast-mri-vce) |
| FLUX.2 base model | External dependency | [Black Forest Labs](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) |
| MAMA-MIA images | External dataset | [Dataset repository](https://github.com/LidiaGarrucho/MAMA-MIA) |

The Hugging Face release contains the original, unquantized challenge
adapter and PEC predictor. It will not redistribute FLUX.2 base weights.
BF16/FP8 preparation scripts remain in this repository.

<!-- Release maintainers:
     Replace the arXiv badge link and add the arXiv identifier here.
-->

## 🗂️ Repository map

| Path | Purpose |
|:--|:--|
| [`assets/`](assets/) | Architecture and qualitative paper figures |
| [`configs/`](configs/) | Predictor and generator experiment configurations |
| [`docs/DATA.md`](docs/DATA.md) | Dataset access, preprocessing, and split reconstruction |
| [`docs/MODELS.md`](docs/MODELS.md) | Weight-release boundary and runtime precision |
| [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) | Recorded environment and evaluation contract |
| [`recipes/`](recipes/) | End-to-end training and inference entry points |
| [`results/`](results/) | Machine-readable MAMA100 metrics and bootstrap intervals |
| [`scripts/`](scripts/) | Data preparation, training, inference, evaluation, and conversion |
| [`splits/`](splits/) | Public case-ID manifests without patient images |
| [`src/`](src/) | PEC predictor and FLUX.2 reference-conditioning implementation |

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
- [**conditional-diffusion-breast-MRI**](https://github.com/sebastibar/conditional-diffusion-breast-MRI)
  for an earlier conditional-diffusion implementation and sampling strategy
  that helped inform our experimental design.

We thank the maintainers and contributors of these projects for making their
work available to the medical-imaging community.

### Funding

This work was supported by the Chongqing Science and Technology Bureau under
the 2024 Key Project of Technology Innovation and Application Development,
“Research and Application of Precision Interactive Integrated Medical Service
Technology” (Grant No. **CSTB2024TIAD-KPX0046**), and the Major Project of
Technology Innovation and Application Development, “Key Technologies and
Platform Development of Adaptive Multi-Task Large Medical Models for
Intelligent Diagnosis and Treatment” (Grant No.
**CSTB2025TIAD-STX0029**).

<a id="citation"></a>
## 📝 Citation

Proceedings and arXiv metadata will be added as soon as their permanent records
are available. Until then, please use the provisional citation below or the
repository's [`CITATION.cff`](CITATION.cff).

```bibtex
@inproceedings{lei2026pec,
  title     = {Predictive Enhancement Calibration for Latent Breast MRI
               Virtual Contrast Enhancement},
  author    = {Lei, Qin and Wu, Hao},
  booktitle = {MAMA-SYNTH Challenge at MICCAI},
  year      = {2026},
  note      = {Accepted for oral presentation}
}
```

## 📬 Contact

For research questions and release-related correspondence, please contact:

**Dr. Qin Lei**<br>
Center for Big Data and Intelligent Medicine, The First Affiliated Hospital of
Chongqing Medical University<br>
Email: [qinlei@hospital.cqmu.edu.cn](mailto:qinlei@hospital.cqmu.edu.cn)

For reproducibility problems or code bugs, please
[open a GitHub issue](https://github.com/tanlei0/pec-breast-mri-vce/issues).

## 📄 License

Repository-authored code is released under the
[Apache License 2.0](LICENSE). External models, datasets, and third-party code
retain their original licenses and terms.
