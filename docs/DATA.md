# Data preparation

Medical images are not stored in this repository. Reproduction starts from the
official MAMA-MIA release and the official MAMA-SYNTH preprocessing code.

## 1. Obtain the data

1. Request/download MAMA-MIA from its official Synapse page.
2. Clone the official challenge repository:

   ```bash
   git clone https://github.com/mama-research/mama-synth.git external/mama-synth
   git -C external/mama-synth checkout 25f8e6e06f84be3c7a0d61bbbc853165dc14b5a8
   ```

3. Follow its preprocessing instructions to generate standardized pre-contrast,
   peak post-contrast, tumour-mask, and metadata files.

The paper applies the archived dataset-level z-score statistics before PEC.
Do not recompute patient-wise z-scores.

## 2. Construct the top-eight training set

PEC training uses DUKE and ISPY2 tumour-positive axial slices. For each patient,
slices are ranked by tumour-mask area and at most eight are retained. The final
training manifest contains 9,447 slices from 1,184 patients.

Run the released builder against the official preprocessed slice manifest:

```bash
python scripts/build_pec_top8_dataset.py \
  --source-jsonl external/mama-synth/outputs/easycontrol_mama/cdbslice/E02_cdbslice_peak_adj01/train.jsonl \
  --mama-root /path/to/MAMA-MIA \
  --stats-file external/mama-synth/src/preprocessing/training_pre_stats.json \
  --out-dir data/processed/pec_top8 \
  --top-k 8
```

The output is a JSONL manifest plus 512×512 calibrated PNGs. Paths in JSONL are
local and must not be committed.

## 3. Reconstruct MAMA100

`splits/mama100.json` records the 100 case identifiers and their order. Filter
the official validation JSONL without copying any patient data:

```bash
python scripts/select_mama100.py \
  --source-jsonl external/mama-synth/outputs/easycontrol_mama/direct/E01_LONG_ROI/val.jsonl \
  --output data/processed/mama100/source.jsonl
```

MAMA87 is a historical axial-only subset of MAMA100; the paper's principal
tables use all 100 cases.

## JSONL contract

Generator training expects `source`, `target`, `caption`, `mask`, and
`case_id`. Inference additionally uses `input_mha`, `target_mha`,
`crop_box`, `original_shape`, and spatial metadata to restore MHA outputs.
