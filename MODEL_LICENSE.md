# Model and data licenses

The Apache-2.0 license in this repository applies to the source code and
repository-authored documentation. It does not replace licenses for external
models, datasets, or pretrained weights.

## FLUX.2 base model

The released PEC adapter requires `black-forest-labs/FLUX.2-klein-base-9B`.
The base model is not included here or in our planned adapter repository.
Download it from its official Hugging Face page after accepting its license.

## PEC challenge weights

We plan to publish only the original challenge artifacts:

- the rank-128 reference-conditioning LoRA;
- the PEC endpoint predictor and its normalization statistics;
- the fixed prompt embedding used by the challenge submission.

We will not publish a copied FLUX.2 transformer, VAE, text encoder, FP8 model, or
other converted base-model weights. Conversion scripts in this repository let
users construct BF16 or FP8 runtime variants from the official base model.

## Medical imaging data

No MAMA-MIA or Yunnan patient images are included. Follow the access and usage
terms on the official dataset pages. The public split manifest contains only
case identifiers.
