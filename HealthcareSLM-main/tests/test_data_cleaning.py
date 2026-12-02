"""Unit tests for Phase 3 data cleaning, validation, and manifest utilities."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

# Ensure project root is importable when running `python -m unittest`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_cleaning import (
    build_dataset_manifest,
    check_required_columns,
    clean_medal_dataset,
    compute_sha256,
    detect_empty_records,
    detect_exact_duplicates,
    detect_missing_values,
    detect_near_duplicates,
    detect_normalized_duplicates,
    read_csv_file,
    read_json_file,
    read_jsonl_file,
)


class TestDataCleaning(unittest.TestCase):
    """Tests for core data cleaning and validation functions."""

    def test_csv_json_jsonl_reading_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            csv_path = tmp_dir / "sample.csv"
            csv_path.write_text("TEXT,LABEL\nPatient had MI.,myocardial infarction\n", encoding="utf-8")
            df = read_csv_file(csv_path)
            self.assertEqual(len(df), 1)
            self.assertEqual(list(df.columns), ["TEXT", "LABEL"])

            json_path = tmp_dir / "sample.json"
            json_path.write_text('[{"question": "Q1", "cop": 1}]', encoding="utf-8")
            loaded_json = read_json_file(json_path)
            self.assertEqual(len(loaded_json), 1)

            jsonl_path = tmp_dir / "sample.jsonl"
            jsonl_path.write_text('{"question": "Q1"}\n{"question": "Q2"}\n', encoding="utf-8")
            df_jsonl = read_jsonl_file(jsonl_path)
            self.assertEqual(len(df_jsonl), 2)

            with self.assertRaises(FileNotFoundError):
                read_csv_file(tmp_dir / "missing.csv")

            empty_csv = tmp_dir / "empty.csv"
            empty_csv.write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_csv_file(empty_csv)

    def test_required_columns_missing_values_and_empty_records(self) -> None:
        df = pd.DataFrame(
            {
                "TEXT": ["Patient took BD dose.", "   ", None],
                "LABEL": ["twice daily", "", None],
            }
        )
        self.assertEqual(check_required_columns(df, ["TEXT", "LABEL"]), [])
        self.assertEqual(check_required_columns(df, ["TEXT", "LOCATION"]), ["LOCATION"])

        missing = detect_missing_values(df)
        self.assertEqual(missing["TEXT"], 2)
        self.assertEqual(missing["LABEL"], 2)

        empty_mask = detect_empty_records(df)
        self.assertEqual(list(empty_mask), [False, True, True])

    def test_duplicate_detection_variants(self) -> None:
        df = pd.DataFrame(
            {
                "TEXT": [
                    "Take paracetamol OD.",
                    "Take paracetamol OD.",
                    "Take   paracetamol   OD.",
                    "take paracetamol od.",
                    "Take paracetamol OD after food.",
                ],
                "LABEL": [
                    "once daily",
                    "once daily",
                    "once daily",
                    "once daily",
                    "once daily",
                ],
            }
        )
        exact = detect_exact_duplicates(df)
        self.assertEqual(int(exact.sum()), 1)

        ws_norm = detect_normalized_duplicates(df, ["TEXT", "LABEL"], lowercase=False)
        self.assertEqual(int(ws_norm.sum()), 2)

        case_norm = detect_normalized_duplicates(df, ["TEXT", "LABEL"], lowercase=True)
        self.assertEqual(int(case_norm.sum()), 3)

        near_pairs = detect_near_duplicates(df, "TEXT", similarity_threshold=0.60)
        self.assertGreaterEqual(len(near_pairs), 1)

    def test_clean_medal_creates_outputs_and_preserves_raw_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "data" / "raw" / "meDAL"
            out_dir = root / "data" / "processed" / "task1"
            report_path = root / "results" / "cleaning_reports" / "medal_cleaning_report.json"
            raw_dir.mkdir(parents=True, exist_ok=True)

            raw_csv = raw_dir / "synthetic_medal_sample.csv"
            raw_csv.write_text(
                "TEXT,LOCATION,LABEL\n"
                "  Patient has SOB on exertion. ,3,shortness of breath\n"
                "Patient has SOB on exertion.,3,shortness of breath\n"
                "   ,1,\n",
                encoding="utf-8",
            )
            hash_before = compute_sha256(raw_csv)

            report = clean_medal_dataset(raw_dir, out_dir, report_path)
            hash_after = compute_sha256(raw_csv)

            # Raw file must remain byte-for-byte identical
            self.assertEqual(hash_before, hash_after)

            # Output files and audit report must exist
            cleaned_csv = out_dir / "medal_cleaned.csv"
            review_csv = out_dir / "medal_review_required.csv"
            self.assertTrue(cleaned_csv.is_file())
            self.assertTrue(review_csv.is_file())
            self.assertTrue(report_path.is_file())

            self.assertEqual(report["original_record_count"], 3)
            self.assertEqual(report["valid_record_count"], 1)
            self.assertEqual(report["records_flagged_for_review"], 2)

            manifest = build_dataset_manifest(project_root=root, output_files=[cleaned_csv, review_csv])
            self.assertEqual(len(manifest["raw_files"]), 1)
            self.assertEqual(manifest["raw_files"][0]["sha256"], hash_before)
            self.assertEqual(len(manifest["processed_outputs"]), 2)
            # Ensure manifest is JSON-serializable
            json.dumps(manifest)


if __name__ == "__main__":
    unittest.main()
