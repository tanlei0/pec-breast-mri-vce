---
license: other
license_name: flux-non-commercial-license
license_link: https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/blob/main/LICENSE.md
base_model: black-forest-labs/FLUX.2-klein-base-9B
library_name: diffusers
pipeline_tag: image-to-image
tags:
  - medical-imaging
  - breast-mri
  - virtual-contrast-enhancement
  - flux
  - lora
  - diffusers
---

# PEC Breast MRI Virtual Contrast Enhancement

Original challenge artifacts for **Predictive Enhancement Calibration for
Latent Breast MRI Virtual Contrast Enhancement**, accepted for an oral
presentation at the MICCAI 2026 MAMA-SYNTH Challenge.

[Paper](https://openreview.net/forum?id=6UhQ7kz6i8) ·
[Code and reproduction guide](https://github.com/tanlei0/pec-breast-mri-vce)

## Model description

PEC predicts a post-contrast intensity endpoint from a pre-contrast breast MRI
slice and uses one shared, case-adaptive coordinate for conditioning and output
decoding. The generator is a rank-128 reference-conditioning LoRA for
`black-forest-labs/FLUX.2-klein-base-9B`. A fixed BF16 prompt embedding and the
source-only PEC endpoint predictor are included for challenge-parity inference.

This repository is an **adapter release**. It does not contain the FLUX.2
transformer, VAE, text encoder, FP8 conversion, or medical images.

## Files

```text
lora/easycontrol_lora.safetensors   # final step-3156 rank-128 LoRA
pec/checkpoint_best.pt              # source-only PEC endpoint predictor
pec/config.yaml                     # portable predictor configuration
pec/normalization.json              # 47-token normalization statistics
prompt/prompt_da_peakpost_bf16.pt   # fixed challenge prompt embedding
encoding.json                       # shared PEC intensity contract
manifest.json                       # provenance and source/release hashes
SHA256SUMS                          # release-file checksums
```

The release script verifies the archived source SHA-256 values before staging.
Tensor values are unchanged; local filesystem paths in PyTorch/YAML metadata
are replaced with portable identifiers.

## Download

First accept the
[FLUX.2 [klein] Base 9B license](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B),
then download this adapter:

```python
from huggingface_hub import snapshot_download

model_dir = snapshot_download(
    repo_id="{{REPO_ID}}",
    local_dir="models/pec-breast-mri-vce",
)
```

Follow the
[inference guide](https://github.com/tanlei0/pec-breast-mri-vce/blob/main/docs/MODELS.md)
to combine these artifacts with the official base model. Standard research
inference uses BF16. The challenge's FP8 base transformer can be reconstructed
locally from the licensed base weights; it is not redistributed.

## Training and evaluation

- Training data: tumour-positive DUKE and ISPY2 slices prepared through the
  MAMA-SYNTH pipeline; at most eight peak-lesion axial slices per patient.
- Development cohort: MAMA100.
- Generator: 20 epochs, rank 128, ROI-weighted flow loss.
- Inference: 30 steps, source-only PEC endpoint, shared intensity coordinate.

See the [paper repository](https://github.com/tanlei0/pec-breast-mri-vce) for
the full data contract, configurations, metrics, and scripts.

## Intended use and limitations

This release is for **non-commercial medical-imaging research only**. It is not
a medical device and must not be used for diagnosis or treatment decisions.
It was developed for two-dimensional, peak-phase breast MRI VCE and has not
been clinically validated. Users must review [`TERMS.md`](TERMS.md) and comply with the
FLUX.2 license, dataset terms, and applicable acceptable-use policies.

## Citation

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

## Contact

**Dr. Qin Lei**<br>
[qinlei@hospital.cqmu.edu.cn](mailto:qinlei@hospital.cqmu.edu.cn)
