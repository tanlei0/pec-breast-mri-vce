# Data preparation

Medical images are not stored in this repository. Reproduction starts from the
official MAMA-MIA release and the official MAMA-SYNTH preprocessing code.

## 1. Obtain the data

1. Request/download MAMA-MIA from its official Synapse page.
2. To reproduce endpoint-predictor fitting and validation, download the public
   [Yunnan breast DCE-MRI cohort](https://doi.org/10.5281/zenodo.8068383).
3. Clone the official challenge repository:

   ```bash
   git clone https://github.com/mama-research/mama-synth.git external/mama-synth
   git -C external/mama-synth checkout 25f8e6e06f84be3c7a0d61bbbc853165dc14b5a8
   ```

4. Follow its preprocessing instructions to generate standardized pre-contrast,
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

## 4. Reconstruct the PEC predictor split

The endpoint predictor uses source-only statistics from the public MAMA-MIA and
[Yunnan breast DCE-MRI](https://doi.org/10.5281/zenodo.8068383) datasets. The
split is patient-disjoint:

| Predictor partition | Patients | Cached records | Role |
|:--|--:|--:|:--|
| MAMA training pool | 1,406 | 13,899 | Predictor fitting |
| Yunnan train | 80 | 5,957 | Predictor fitting, oversampled |
| Yunnan validation | 20 | 199 | Checkpoint selection and held-out predictor evaluation |

The two training sources are sampled at approximately 70:30 after Yunnan
oversampling, yielding 19,856 training records. Each record contains 47
source-only intensity-statistic tokens. Checkpoint selection minimizes the
Yunnan-validation Q99.99 upper-endpoint MAE; this 20-patient partition is a
validation set, not an independent final test set.

[`splits/yunnan_predictor_split.json`](../splits/yunnan_predictor_split.json)
records the fixed 80/20 patient-level split (seed `20260610`) without images or
local paths. The MAMA predictor pool excludes the fixed MAMA100 development
cohort.

Create the Yunnan full-slice MHA manifest directly from the public MAMA-like
layout. This reproduces the 8 tumour + 2 adjacent slice policy, 512×512 resize,
and archived MAMA dataset-level z-score:

```bash
python scripts/build_yunnan_predictor_dataset.py \
  --yunnan-root /path/to/Yunnan100_MAMA_like \
  --stats-file external/mama-synth/src/preprocessing/training_pre_stats.json \
  --split-json splits/yunnan_predictor_split.json \
  --out-dir data/processed/predictor/yunnan \
  --strict-paper-counts
```

Then compact the official MAMA training manifest to 8+2 slices per patient,
apply the fixed Yunnan split, and patient-balanced oversample Yunnan train80 to
the exact record-level 70:30 mixture:

```bash
python scripts/build_predictor_manifests.py \
  --mama-jsonl external/mama-synth/outputs/easycontrol_mama/cdbslice/E02_cdbslice_peak_adj01/train.jsonl \
  --mama-root /path/to/MAMA-MIA \
  --stats-file external/mama-synth/src/preprocessing/training_pre_stats.json \
  --yunnan-jsonl data/processed/predictor/yunnan/yunnan_all_multislice.jsonl \
  --split-json splits/yunnan_predictor_split.json \
  --out-dir data/processed/predictor \
  --strict-paper-counts
```

The strict count contract is MAMA `13,899`, Yunnan train80 base `798`, Yunnan
oversampled `5,957`, Yunnan validation `199`, and combined training `19,856`.
The builder materializes standardized MAMA `input_mha` and `target_mha` slices
from the original NIfTI volumes because the official challenge JSONL contains
only PNG paths. The Yunnan builder already emits those fields. No images are
copied into the repository.

## 5. Prepare source-only MAMA100 inference

The MAMA100 selector writes `data/processed/mama100/source.jsonl`. The inference
recipe performs the remaining three stages automatically:

1. run the released PEC predictor and write `pec/predictor/predictions.csv`;
2. encode source MHA slices with the predicted shared coordinate and write
   `pec/val.jsonl`;
3. run reference-conditioned FLUX.2 and decode with the same coordinate.

The recipe invokes endpoint prediction with `--source-only` and removes target
and tumour-mask fields from the generated inference manifest, even when the
development source JSONL contains them for optional evaluation.

To test stages 1–2 without loading FLUX.2 9B:

```bash
PREPARE_ONLY=1 bash recipes/infer_mama100.sh
```

## 6. JSONL contract

Generator training expects `source`, `target`, `caption`, `mask`, and
`case_id`. Source-only inference requires `input_mha` and uses `target_mha`
only when optional development metrics are requested. Restoration additionally uses
`crop_box`, `original_shape`, and spatial metadata to restore MHA outputs.
