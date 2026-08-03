# Weights and runtime precision

## Planned Hugging Face release

The Hugging Face repository will contain the unquantized challenge artifacts:

```text
lora/easycontrol_lora.safetensors
pec/checkpoint_best.pt
pec/config.yaml
pec/normalization.json
prompt/prompt_da_peakpost_bf16.pt
manifest.json
```

The URL will be added after the model card and artifact hashes are checked.
These files do not contain the FLUX.2 base model.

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
