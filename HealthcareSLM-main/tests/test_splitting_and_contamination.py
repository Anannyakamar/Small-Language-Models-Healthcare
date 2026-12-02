"""Unit tests for Phase 5 dataset splitting and contamination prevention."""

from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.check_data_contamination import find_cross_split_matches, run_contamination_checks
from src.create_dataset_splits import (
    DEFAULT_SEED,
    compute_sha256,
    create_task1_splits,
    run_split_pipeline,
    split_dataframe_80_10_10,
)


class TestSplittingAndContamination(unittest.TestCase):
    """Tests covering split isolation, grouping, reproducibility, hashes, and contamination."""

    def _build_temp_project(self, tmp_dir: Path) -> Path:
        root = tmp_dir
        (root / "data" / "processed" / "task1").mkdir(parents=True, exist_ok=True)
        (root / "data" / "raw" / "meDAL").mkdir(parents=True, exist_ok=True)
        indian_dir = root / "data" / "annotations" / "indian_abbreviations"
        indian_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            PROJECT_ROOT / "data" / "annotations" / "indian_abbreviations" / "indian_abbreviation_test_100.csv",
            indian_dir / "indian_abbreviation_test_100.csv",
        )
        return root

    def test_group_splitting_reproducibility_and_no_overlap(self) -> None:
        rows = []
        for doc_idx in range(20):
            for sent_idx in range(2):
                rows.append(
                    {
                        "record_id": f"rec_{doc_idx}_{sent_idx}",
                        "abstract_id": f"doc_{doc_idx}",
                        "TEXT": f"Synthetic clinical sentence {doc_idx}-{sent_idx} with BD dosing.",
                        "LABEL": "twice daily" if doc_idx % 2 == 0 else "once daily",
                    }
                )
        df = pd.DataFrame(rows)

        tr1, va1, te1, meta1 = split_dataframe_80_10_10(df, seed=DEFAULT_SEED, group_col="abstract_id")
        tr2, va2, te2, _ = split_dataframe_80_10_10(df, seed=DEFAULT_SEED, group_col="abstract_id")

        # Reproducibility with seed 42
        self.assertEqual(tr1["record_id"].tolist(), tr2["record_id"].tolist())
        self.assertEqual(va1["record_id"].tolist(), va2["record_id"].tolist())
        self.assertEqual(te1["record_id"].tolist(), te2["record_id"].tolist())
        self.assertIn("group_shuffle_split", meta1["grouping_strategy"])

        # No overlapping record IDs
        id_sets = [set(tr1["record_id"]), set(va1["record_id"]), set(te1["record_id"])]
        self.assertEqual(len(id_sets[0] & id_sets[1]), 0)
        self.assertEqual(len(id_sets[0] & id_sets[2]), 0)
        self.assertEqual(len(id_sets[1] & id_sets[2]), 0)

        # No overlapping group identifiers
        grp_sets = [set(tr1["abstract_id"]), set(va1["abstract_id"]), set(te1["abstract_id"])]
        self.assertEqual(len(grp_sets[0] & grp_sets[1]), 0)
        self.assertEqual(len(grp_sets[0] & grp_sets[2]), 0)
        self.assertEqual(len(grp_sets[1] & grp_sets[2]), 0)

        # Required columns preserved
        for split_df in (tr1, va1, te1):
            self.assertEqual(list(split_df.columns), ["record_id", "abstract_id", "TEXT", "LABEL"])

    def test_indian_test_set_isolated_and_raw_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._build_temp_project(Path(tmp))
            raw_file = root / "data" / "raw" / "meDAL" / "raw_sample.csv"
            raw_file.write_text("TEXT,LABEL\nSample raw row,twice daily\n", encoding="utf-8")
            raw_hash_before = compute_sha256(raw_file)

            cleaned_rows = [
                {
                    "record_id": f"m_{i}",
                    "abstract_id": f"abs_{i // 2}",
                    "TEXT": f"Cleaned medical abstract {i} describing HTN management.",
                    "LABEL": "hypertension",
                }
                for i in range(30)
            ]
            pd.DataFrame(cleaned_rows).to_csv(
                root / "data" / "processed" / "task1" / "medal_cleaned.csv", index=False
            )

            manifest = run_split_pipeline(project_root=root, seed=DEFAULT_SEED)
            self.assertEqual(manifest["task1"]["status"], "created")
            self.assertEqual(manifest["task2"]["status"], "not_created_no_aligned_data")
            self.assertEqual(manifest["indian_test_set_lock"]["record_count"], 100)
            self.assertTrue(len(manifest["indian_test_set_lock"]["sha256"]) == 64)

            # Raw file hash unchanged
            self.assertEqual(compute_sha256(raw_file), raw_hash_before)

            # Indian test set sentences not in train/validation
            train_df = pd.read_csv(root / "data" / "splits" / "task1" / "train.csv")
            val_df = pd.read_csv(root / "data" / "splits" / "task1" / "validation.csv")
            indian_df = pd.read_csv(
                root / "data" / "annotations" / "indian_abbreviations" / "indian_abbreviation_test_100.csv"
            )
            self.assertEqual(len(set(indian_df["sentence"]) & set(train_df["TEXT"])), 0)
            self.assertEqual(len(set(indian_df["sentence"]) & set(val_df["TEXT"])), 0)

            # Contamination check passes cleanly
            contam = run_contamination_checks(project_root=root)
            self.assertEqual(contam["contamination_report"]["exact_cross_split_duplicates"], 0)

    def test_duplicate_detection_and_missing_file_errors(self) -> None:
        datasets = {
            "task1_train": pd.DataFrame(
                {
                    "record_id": ["t1", "t2"],
                    "sentence": [
                        "Take Tab Metformin 500 mg OD after breakfast.",
                        "Patient has chronic kidney disease stage 3.",
                    ],
                }
            ),
            "indian_test_100": pd.DataFrame(
                {
                    "id": ["001", "002"],
                    "sentence": [
                        "Take Tab Metformin 500 mg OD after breakfast.",
                        "Patient has chronic kidney disease stage 4.",
                    ],
                }
            ),
        }
        findings = find_cross_split_matches(datasets, near_dup_threshold=0.80)
        self.assertGreaterEqual(findings["exact_cross_split_duplicates"], 1)
        self.assertGreaterEqual(findings["near_duplicate_cross_split_pairs"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                run_split_pipeline(project_root=root)

            res = create_task1_splits(project_root=root)
            self.assertEqual(res["status"], "not_created_source_missing")


if __name__ == "__main__":
    unittest.main()
