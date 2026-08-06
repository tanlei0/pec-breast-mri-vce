# Weights and runtime precision

## Verified Hugging Face release

The verified public release is available at
[QinLei086/pec-breast-mri-vce](https://huggingface.co/QinLei086/pec-breast-mri-vce)
and contains the unquantized challenge artifacts:

```text
lora/easycontrol_lora.safetensors
pec/checkpoint_best.pt
pec/config.yaml
pec/normalization.json
prompt/prompt_da_peakpost_bf16.pt
encoding.json
manifest.json
SHA256SUMS
```

These files do not contain the FLUX.2 base model.

## Download and run the released artifacts

After accepting the FLUX.2 base-model license and reconstructing MAMA100, run:

```bash
bash recipes/infer_mama100.sh
```

The recipe downloads `QinLei086/pec-breast-mri-vce` to
`models/pec-breast-mri-vce`, loads `pec/normalization.json`, writes endpoint
predictions and PEC-calibrated source PNGs, uses the released
`prompt/prompt_da_peakpost_bf16.pt`, and then loads the LoRA. Set
`PREPARE_ONLY=1` to verify the complete predictor/encoding path without loading
the licensed 9B base model. All locations can be overridden through the
environment variables at the top of the recipe.

The 9B base model uses the FLUX Non-Commercial License. The adapter release is
therefore labelled for non-commercial research rather than Apache-2.0; the
Apache-2.0 license in the GitHub repository applies only to repository-authored
code. See the [HF release terms](../release/huggingface/TERMS.md) for the
release boundary.

## Prepare and upload the verified release

Do not copy the complete challenge model directory: it also contains an FP8
base transformer and VAE. The release helper selects only the six approved
artifacts, verifies their archived hashes, removes local paths from metadata,
and writes a portable model card, manifest, and `SHA256SUMS`.

Authenticate locally with a Hugging Face write token. Do not paste the token
into a shell command, configuration file, issue, or chat:

```bash
hf auth login
hf auth whoami
```

First prepare a local release without uploading:

```bash
bash scripts/upload_hf_release.sh \
  --repo-id <namespace>/pec-breast-mri-vce \
  --source-stage /path/to/final/challenge/model_stage \
  --prepare-only
```

After reviewing the printed file list, upload to a private model repository:

```bash
bash scripts/upload_hf_release.sh \
  --repo-id <namespace>/pec-breast-mri-vce \
  --source-stage /path/to/final/challenge/model_stage \
  --private
```

Use `--public` only after the private repository, model card, checksums, and
downloaded inference artifacts have been reviewed. Re-running `hf upload` is
resumable and skips content already present on the Hub.

## BF16

BF16 is the normal training and research inference path. Pass the official model
ID (or a local licensed copy) to `--pretrained-model` and use `--dtype bf16`.
No converted BF16 weights are needed.

## FP8 challenge runtime

The challenge container used TorchAO FP8 weight-only quantization for the base
transformer. Recreate it locally:

```bash
pip install -e '.[fp8]'
python scripts/quantize_flux2_fp8.py \
  --model black-forest-labs/FLUX.2-klein-base-9B \
  --output models/flux2-klein-base-9b-transformer-fp8
```

The adapter remains in its original precision. We do not publish converted
base-model weights. The recorded challenge conversion used PyTorch 2.10.0 and
TorchAO 0.17.0; TorchAO may print an optional C++ extension compatibility
warning while its Python FP8 path remains available. We also do not recommend
an INT8 path because it was not the verified challenge configuration.
