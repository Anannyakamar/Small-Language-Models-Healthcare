"""Unit tests for Phase 10 Task 2 dataset validation, fact preservation, and rejection reporting."""

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.prepare_task2_dataset import (
    REQUIRED_FIELDS,
    check_clinical_fact_preservation,
    prepare_task2_dataset,
    validate_task2_record,
)


def _valid_synthetic_record(example_id: str = "t2_001") -> dict[str, str]:
    return {
        "example_id": example_id,
        "original_instruction": (
            "Take Tab Amoxicillin 500 mg by mouth twice daily for 5 days. "
            "Do not stop early. Return immediately if rash or trouble breathing occurs."
        ),
        "simple_english": (
            "Take Amoxicillin 500 mg tablet by mouth two times a day for 5 days. "
            "Do not stop taking it early. Get medical help immediately if you get a rash or trouble breathing."
        ),
        "bengali_translation": (
            "অ্যামোক্সিসিলিন ৫০০ মিগ্রা ট্যাবলেট মুখে দিনে দুইবার ৫ দিন খান। "
            "আগে বন্ধ করবেন না। ফুসকুড়ি বা শ্বাসকষ্ট হলে অবিলম্বে চিকিৎসা নিন।"
        ),
        "source": "Synthetic Unit Test Example",
        "source_url": "https://example.org/synthetic",
        "licence": "CC0-1.0",
        "clinical_review_status": "verified",
        "translation_review_status": "verified",
        "medication_preservation_status": "verified",
        "annotation_notes": "Synthetic test fixture only.",
    }


class TestTask2Data(unittest.TestCase):
    """Tests for Phase 10 schema, language, provenance, fact preservation, and rejection."""

    def test_valid_record_passes(self) -> None:
        reasons = validate_task2_record(_valid_synthetic_record(), set(), set())
        self.assertEqual(reasons, [])

    def test_missing_fields_duplicate_ids_and_duplicate_examples(self) -> None:
        seen_ids: set[str] = set()
        seen_orig: set[str] = set()
        rec1 = _valid_synthetic_record("t2_001")
        self.assertEqual(validate_task2_record(rec1, seen_ids, seen_orig), [])

        rec_dup = _valid_synthetic_record("t2_001")
        reasons = validate_task2_record(rec_dup, seen_ids, seen_orig)
        self.assertIn("duplicate_example_id", reasons)
        self.assertIn("duplicate_original_instruction", reasons)

        bad_missing = {k: "" for k in REQUIRED_FIELDS}
        reasons_missing = validate_task2_record(bad_missing, set(), set())
        for field in REQUIRED_FIELDS:
            self.assertIn(f"missing_{field}", reasons_missing)

    def test_language_provenance_and_review_validation(self) -> None:
        rec = _valid_synthetic_record("t2_002")
        rec["bengali_translation"] = "Take medicine twice daily."  # No Bengali script
        rec["source_url"] = "not-a-url"
        rec["clinical_review_status"] = "pending"
        rec["translation_review_status"] = "pending"
        reasons = validate_task2_record(rec, set(), set())
        self.assertIn("bengali_translation_missing_bengali_script", reasons)
        self.assertIn("invalid_source_url", reasons)
        self.assertIn("unverified_clinical_review_status", reasons)
        self.assertIn("unverified_translation_review_status", reasons)

    def test_medication_number_unit_negation_and_warning_preservation(self) -> None:
        orig = "Take 5 mg daily for 7 days. Do not skip doses. Return immediately if fever occurs."
        bad_num = "Take 50 mg daily for 7 days. Do not skip doses. Return immediately if fever occurs."
        r_num = check_clinical_fact_preservation(orig, bad_num)
        self.assertIn("missing_numerical_dose_or_value", r_num)
        self.assertIn("invented_numerical_value", r_num)

        bad_unit = "Take 5 ml daily for 7 days. Do not skip doses. Return immediately if fever occurs."
        self.assertIn("missing_clinical_unit_or_duration", check_clinical_fact_preservation(orig, bad_unit))

        bad_neg = "Take 5 mg daily for 7 days. Skip doses if tired. Return immediately if fever occurs."
        self.assertIn("negation_not_preserved", check_clinical_fact_preservation(orig, bad_neg))

        bad_warn = "Take 5 mg daily for 7 days. Do not skip doses. Mention fever at next visit."
        self.assertIn("emergency_or_warning_cue_missing", check_clinical_fact_preservation(orig, bad_warn))

    def test_prepare_task2_dataset_outputs_and_rejection_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cand_path = root / "data" / "processed" / "task2" / "task2_candidates.jsonl"
            cand_path.parent.mkdir(parents=True, exist_ok=True)

            good = _valid_synthetic_record("t2_001")
            bad = _valid_synthetic_record("t2_002")
            bad["simple_english"] = "Take 5000 mg once a day."  # alters dose & drops negation/emergency

            with cand_path.open("w", encoding="utf-8") as f:
                f.write(json.dumps(good, ensure_ascii=False) + "\n")
                f.write(json.dumps(bad, ensure_ascii=False) + "\n")

            rep = prepare_task2_dataset(input_jsonl=cand_path, project_root=root)
            self.assertEqual(rep["candidate_count"], 2)
            self.assertEqual(rep["accepted_count"], 1)
            self.assertEqual(rep["rejected_count"], 1)

            rej_csv = root / "data" / "processed" / "task2" / "task2_rejected.csv"
            rows = list(csv.DictReader(rej_csv.open("r", encoding="utf-8")))
            self.assertEqual(len(rows), 1)
            self.assertIn("missing_numerical_dose_or_value", rows[0]["rejection_reasons"])


if __name__ == "__main__":
    unittest.main()
