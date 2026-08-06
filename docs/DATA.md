# Data preparation

Medical images are not stored in this repository. Reproduction starts from the
official MAMA-MIA release and the official MAMA-SYNTH preprocessing code.

The shell download helper requires Bash, `unzip`, and either `aria2c`
(recommended) or `curl`. The Python builders use the packages installed by
`environment.yml`, including NiBabel and SimpleITK.

## 1. Obtain the data

1. Request/download MAMA-MIA from its official Synapse page.
2. To reproduce endpoint-predictor fitting and validation, download the public
   [Yunnan breast DCE-MRI cohort](https://doi.org/10.5281/zenodo.8068383), which
   is released under CC BY 4.0. The resumable helper downloads and verifies the
   100 numbered archives:

   ```bash
   bash scripts/download_yunnan100.sh data/raw/yunnan100_zips
   ```
3. Clone the official challenge repository:

   ```bash
   git clone https://github.com/mama-research/mama-synth.git external/mama-synth
   git -C external/mama-synth checkout 25f8e6e06f84be3c7a0d61bbbc853165dc14b5a8
   ```

4. The official preprocessing is optional for this repository. The public MAMA
   builder below can select the peak phase and largest-lesion slice directly
   from the raw volumes. If you also want the official MHA/PNG outputs and
   `report.csv`, run:

   ```bash
   python external/mama-synth/src/preprocessing/preprocess.py \
     --image_dir /path/to/MAMA-MIA/images \
     --seg_dir /path/to/MAMA-MIA/segmentations/expert \
     --output_dir data/processed/mama_official \
     --csv_name report.csv \
     --global_stats external/mama-synth/src/preprocessing/training_pre_stats.json
   ```

The paper applies the archived dataset-level z-score statistics before PEC.
Do not recompute patient-wise z-scores.

The Yunnan download is supplied as one archive per patient:

```text
data/raw/yunnan100_zips/
├── 1.zip                 # P0.nii.gz ... P5.nii.gz, GT, Breast_mask
├── 2.zip
├── ...
└── 100.zip
```

Convert those archives to the exact input layout used by the predictor builder:

```bash
python scripts/prepare_yunnan_raw.py \
  --source-dir data/raw/yunnan100_zips \
  --output-dir data/raw/Yunnan100_MAMA_like
```

The converter leaves the downloaded archives unchanged, checks the image
geometry, reconstructs the peak phase, and verifies all cases against
[`metadata/yunnan_phase_mapping.csv`](../metadata/yunnan_phase_mapping.csv).
Peak is the phase in `P1`–`P5` with the highest mean intensity inside the
provided tumour annotation (`GT`); the earlier phase wins a tie. Case 64 also
contains `P8.nii.gz`, which is outside the six-phase `P0`–`P5` task and is
intentionally ignored. The generated compatibility layout is:

```text
data/raw/Yunnan100_MAMA_like/
├── report.csv
├── summary.json
├── images/
│   └── YUNNAN_001/
│       ├── YUNNAN_001_0000.nii.gz       # P0, pre-contrast
│       ├── ...
│       └── YUNNAN_001_0005.nii.gz       # P5
├── segmentations/expert/
│   └── YUNNAN_001.nii.gz                # provided GT annotation
├── breast_masks/
│   └── YUNNAN_001.nii.gz
└── patient_info_files/
    └── YUNNAN_001.json
```

The `expert` directory name is retained solely for compatibility with the
MAMA-style loader; the source record describes `GT.nii.gz` as a provided breast
tumour annotation. No Yunnan images or masks are redistributed by this
repository. Keep roughly 100 GB free if retaining both the archives and the
converted tree.

## 2. Reconstruct the public MAMA slice sources

Build the two MAMA inputs used throughout this repository directly from the
public MAMA-MIA volumes:

```bash
python scripts/build_mama_slice_manifest.py \
  --mama-root /path/to/MAMA-MIA \
  --stats-file external/mama-synth/src/preprocessing/training_pre_stats.json \
  --out-dir data/processed/mama_source \
  --strict-paper-counts
```

By default, the builder recomputes the official peak phase directly from the
raw volumes: the first phase with the greatest mean intensity inside the full
three-dimensional tumour annotation is selected. If step 1 produced an
official report, add
`--phase-report data/processed/mama_official/report.csv`. This optional shortcut
avoids rereading every DCE phase while the builder still verifies case identity,
peak-phase availability, largest-lesion slice, shape, affine, and voxel
spacing.

This command writes:

```text
data/processed/mama_source/
├── train.jsonl                 # 41,258 path-independent slice records
├── build_summary.json
└── mama100/
    ├── source.jsonl            # fixed 100-case order
    └── mha/{input,ground_truth,mask}/
```

The fixed MAMA100 IDs are read from `splits/mama100.json`; all other patients
form the 1,406-patient training pool. The training manifest contains every
tumour-positive slice and `ceil(10%)` nearest non-tumour slices within ten
slices of the tumour span. Generated files remain local and must not be
committed.

## 3. Construct the top-eight generator training set

PEC training uses DUKE and ISPY2 tumour-positive axial slices. For each patient,
slices are ranked by tumour-mask area and at most eight are retained. The final
training manifest contains 9,447 slices from 1,184 patients.

Run the released builder against the reconstructed public slice manifest:

```bash
python scripts/build_pec_top8_dataset.py \
  --source-jsonl data/processed/mama_source/train.jsonl \
  --mama-root /path/to/MAMA-MIA \
  --stats-file external/mama-synth/src/preprocessing/training_pre_stats.json \
  --out-dir data/processed/pec_top8 \
  --top-k 8 \
  --strict-paper-counts
```

The output is a JSONL manifest plus regenerated 512×512 calibrated source,
target, and tumour-mask PNGs. It does not depend on archived PNG paths. Paths
in JSONL are local and must not be committed.

## 4. Reconstruct MAMA100

`splits/mama100.json` records the 100 case identifiers and their order. The
builder in step 2 directly creates standardized pre-contrast, peak, and mask
MHA slices plus `data/processed/mama_source/mama100/source.jsonl` from raw
MAMA-MIA. No internal validation JSONL is required.

MAMA87 is a historical axial-only subset of MAMA100; the paper's principal
tables use all 100 cases.

## 5. Reconstruct the PEC predictor split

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

Create the Yunnan full-slice MHA manifest from the converted public layout.
This reproduces the 8 tumour + 2 adjacent slice policy, 512×512 resize, and
archived MAMA dataset-level z-score:

```bash
python scripts/build_yunnan_predictor_dataset.py \
  --yunnan-root data/raw/Yunnan100_MAMA_like \
  --stats-file external/mama-synth/src/preprocessing/training_pre_stats.json \
  --split-json splits/yunnan_predictor_split.json \
  --out-dir data/processed/predictor/yunnan \
  --strict-paper-counts
```

Then compact the reconstructed MAMA training manifest to 8+2 slices per patient,
apply the fixed Yunnan split, and patient-balanced oversample Yunnan train80 to
the exact record-level 70:30 mixture:

```bash
python scripts/build_predictor_manifests.py \
  --mama-jsonl data/processed/mama_source/train.jsonl \
  --mama-root /path/to/MAMA-MIA \
  --stats-file external/mama-synth/src/preprocessing/training_pre_stats.json \
  --yunnan-jsonl data/processed/predictor/yunnan/yunnan_all_multislice.jsonl \
  --split-json splits/yunnan_predictor_split.json \
  --out-dir data/processed/predictor \
  --strict-paper-counts
```

The strict count contract is MAMA `13,899`, Yunnan train80 base `798`, Yunnan
oversampled `5,957`, Yunnan validation `199`, and combined training `19,856`.
The builder materializes standardized MAMA `input_mha`, `target_mha`, and mask
slices from the original NIfTI volumes. The Yunnan builder already emits those
fields. No images are copied into the repository.

## 6. Prepare source-only MAMA100 inference

The MAMA builder writes
`data/processed/mama_source/mama100/source.jsonl`. The inference recipe performs
the remaining three stages automatically:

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

This preparation-only mode requires the three PEC predictor artifacts, but not
the generator LoRA or fixed prompt embedding.

## 7. JSONL contract

Generator training expects `source`, `target`, `caption`, `mask`, and
`case_id`. Source-only inference requires `input_mha` and uses `target_mha`
only when optional development metrics are requested. Restoration additionally
uses `crop_box`, `original_shape`, and spatial metadata to restore MHA outputs.
