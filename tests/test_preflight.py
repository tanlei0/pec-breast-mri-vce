from __future__ import annotations

import ast
import csv
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk


REPO_ROOT = Path(__file__).resolve().parents[1]


class YunnanConversionTest(unittest.TestCase):
    def test_released_phase_mapping_covers_all_patients(self) -> None:
        with (REPO_ROOT / "metadata" / "yunnan_phase_mapping.csv").open(
            newline="", encoding="utf-8"
        ) as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(
            [row["patient_id"] for row in rows],
            [f"YUNNAN_{number:03d}" for number in range(1, 101)],
        )
        self.assertTrue(all(int(row["pre_contrast_phase"]) == 0 for row in rows))
        self.assertTrue(all(1 <= int(row["peak_enhancement_phase"]) <= 5 for row in rows))

    def test_raw_zip_to_predictor_manifest_with_real_medical_io(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_dir = root / "raw"
            source_dir.mkdir()
            members_dir = root / "members"
            members_dir.mkdir()

            shape = (8, 8, 4)
            affine = np.diag([0.8, 0.8, 2.0, 1.0])
            tumour = np.zeros(shape, dtype=np.uint8)
            tumour[2:6, 2:6, 1:3] = 1
            breast = np.ones(shape, dtype=np.uint8)
            for phase in range(6):
                volume = np.zeros(shape, dtype=np.float32)
                volume[tumour > 0] = [0.5, 1.0, 2.0, 9.0, 4.0, 5.0][phase]
                nib.save(nib.Nifti1Image(volume, affine), members_dir / f"P{phase}.nii.gz")
            nib.save(nib.Nifti1Image(tumour, affine), members_dir / "GT.nii.gz")
            nib.save(nib.Nifti1Image(breast, affine), members_dir / "Breast_mask.nii.gz")

            with zipfile.ZipFile(source_dir / "1.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for path in sorted(members_dir.iterdir()):
                    archive.write(path, arcname=f"case_1/{path.name}")

            phase_mapping = root / "phase_mapping.csv"
            phase_mapping.write_text(
                "patient_id,pre_contrast_phase,peak_enhancement_phase\nYUNNAN_001,0,3\n",
                encoding="utf-8",
            )
            converted = root / "Yunnan100_MAMA_like"
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "prepare_yunnan_raw.py"),
                    "--source-dir",
                    str(source_dir),
                    "--output-dir",
                    str(converted),
                    "--phase-mapping",
                    str(phase_mapping),
                    "--limit",
                    "1",
                ],
                cwd=REPO_ROOT,
                check=True,
            )

            with (converted / "report.csv").open(newline="", encoding="utf-8") as handle:
                report = next(csv.DictReader(handle))
            self.assertEqual(report["patient_id"], "YUNNAN_001")
            self.assertEqual(report["source_zip"], "1.zip")
            self.assertEqual(report["pre_contrast_phase"], "0")
            self.assertEqual(report["peak_enhancement_phase"], "3")
            self.assertTrue((converted / "images/YUNNAN_001/YUNNAN_001_0005.nii.gz").is_file())
            self.assertTrue((converted / "segmentations/expert/YUNNAN_001.nii.gz").is_file())

            stats = root / "stats.json"
            stats.write_text('{"mean": 0.0, "std": 1.0}\n', encoding="utf-8")
            split = root / "split.json"
            split.write_text(
                json.dumps(
                    {
                        "train_patient_ids": ["YUNNAN_001"],
                        "validation_patient_ids": [],
                    }
                ),
                encoding="utf-8",
            )
            predictor_dir = root / "predictor"
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "build_yunnan_predictor_dataset.py"),
                    "--yunnan-root",
                    str(converted),
                    "--stats-file",
                    str(stats),
                    "--split-json",
                    str(split),
                    "--out-dir",
                    str(predictor_dir),
                    "--resize-size",
                    "16",
                    "--workers",
                    "1",
                ],
                cwd=REPO_ROOT,
                check=True,
            )
            records = [
                json.loads(line)
                for line in (predictor_dir / "yunnan_all_multislice.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(records), 4)
            self.assertTrue(all(record["patient_id"] == "YUNNAN_001" for record in records))
            self.assertTrue(all(record["peak_phase"] == 3 for record in records))
            for record in records:
                image = sitk.ReadImage(record["input_mha"])
                self.assertEqual(tuple(sitk.GetArrayFromImage(image).shape), (16, 16))


class MamaManifestBuilderTest(unittest.TestCase):
    def test_raw_mama_builds_train_metadata_and_mama100_mha(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mama_root = root / "MAMA-MIA"
            shape = (8, 8, 4)
            affine = np.diag([0.8, 0.8, 2.0, 1.0])
            tumour = np.zeros(shape, dtype=np.uint8)
            tumour[2:6, 2:6, 1:3] = 1
            for patient_id in ("CASE_TRAIN", "CASE_VAL"):
                image_dir = mama_root / "images" / patient_id
                image_dir.mkdir(parents=True)
                for phase, value in enumerate((0.5, 1.0, 2.0, 9.0)):
                    volume = np.zeros(shape, dtype=np.float32)
                    volume[tumour > 0] = value
                    nib.save(
                        nib.Nifti1Image(volume, affine),
                        image_dir / f"{patient_id}_{phase}.nii.gz",
                    )
                segmentation = mama_root / "segmentations" / "expert" / f"{patient_id}.nii.gz"
                segmentation.parent.mkdir(parents=True, exist_ok=True)
                nib.save(nib.Nifti1Image(tumour, affine), segmentation)

            split_path = root / "mama100.json"
            split_path.write_text(
                json.dumps(
                    {
                        "case_ids": ["CASE_VAL"]
                        + [f"UNUSED_{index:03d}" for index in range(99)]
                    }
                ),
                encoding="utf-8",
            )
            stats_path = root / "stats.json"
            stats_path.write_text('{"mean": 0.0, "std": 1.0}\n', encoding="utf-8")
            report_path = root / "report.csv"
            report_path.write_text(
                "patient_id,pre_contrast_phase,peak_enhancement_phase,selected_slice\n"
                "CASE_TRAIN,0,3,1\n"
                "CASE_VAL,0,3,1\n",
                encoding="utf-8",
            )
            out_dir = root / "processed"
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "build_mama_slice_manifest.py"),
                    "--mama-root",
                    str(mama_root),
                    "--stats-file",
                    str(stats_path),
                    "--mama100-split",
                    str(split_path),
                    "--phase-report",
                    str(report_path),
                    "--out-dir",
                    str(out_dir),
                    "--patient-limit",
                    "2",
                    "--workers",
                    "2",
                ],
                cwd=REPO_ROOT,
                check=True,
            )
            train = [
                json.loads(line)
                for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(train), 3)
            self.assertEqual({row["patient_id"] for row in train}, {"CASE_TRAIN"})
            self.assertEqual(sum(bool(row["is_tumor_slice"]) for row in train), 2)
            self.assertTrue(all("source" not in row and "mask" not in row for row in train))

            mama100 = json.loads(
                (out_dir / "mama100" / "source.jsonl").read_text(encoding="utf-8").strip()
            )
            self.assertEqual(mama100["case_id"], "CASE_VAL")
            self.assertEqual(mama100["peak_phase"], 3)
            for field in ("input_mha", "target_mha", "mask_mha"):
                self.assertTrue(Path(mama100[field]).is_file())
            input_array = sitk.GetArrayFromImage(sitk.ReadImage(mama100["input_mha"]))
            self.assertEqual(tuple(input_array.shape), (8, 8))


class LightweightValidationContractTest(unittest.TestCase):
    @staticmethod
    def top_level_imports(path: Path) -> set[str]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        modules: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                modules.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules.add(node.module.split(".")[0])
        return modules

    def test_validate_only_does_not_import_flux_stack_at_startup(self) -> None:
        train_imports = self.top_level_imports(REPO_ROOT / "scripts" / "train_generator.py")
        infer_imports = self.top_level_imports(REPO_ROOT / "scripts" / "infer_mama.py")
        package_imports = self.top_level_imports(REPO_ROOT / "src" / "flux2_easycontrol" / "__init__.py")
        self.assertNotIn("accelerate", train_imports)
        self.assertNotIn("diffusers", train_imports)
        self.assertNotIn("diffusers", infer_imports)
        self.assertNotIn("diffusers", package_imports)

    def test_prepare_only_excludes_generator_artifacts_from_required_set(self) -> None:
        recipe = (REPO_ROOT / "recipes" / "infer_mama100.sh").read_text(encoding="utf-8")
        conditional = recipe.index('if [[ "${PREPARE_ONLY}" != "1" ]]')
        conditional_end = recipe.index("\nfi", conditional)
        self.assertLess(conditional, recipe.index("easycontrol_lora.safetensors"))
        self.assertLess(recipe.index("easycontrol_lora.safetensors"), conditional_end)
        self.assertLess(recipe.index("prompt_da_peakpost_bf16.pt"), conditional_end)


if __name__ == "__main__":
    unittest.main()
