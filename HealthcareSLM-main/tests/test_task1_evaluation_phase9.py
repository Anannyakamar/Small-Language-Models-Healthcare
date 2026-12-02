"""Unit tests for Phase 9 Task 1 evaluation, normalization, abstention, and error analysis."""

from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.analyze_task1_errors import analyze_errors_in_dir, classify_error_row
from evaluation.evaluate_task1 import (
    check_finetuned_adapter_ready,
    evaluate_task1,
    is_abstention,
    normalize_for_exact_match,
    score_task1_predictions,
    validate_evaluation_dataset,
)


class TestTask1EvaluationPhase9(unittest.TestCase):
    """Tests for Phase 9 metrics, normalization, validation, and file outputs."""

    def test_normalization_preserves_clinical_distinctions(self) -> None:
        self.assertEqual(normalize_for_exact_match("  Once   Daily. "), "once daily")
        self.assertNotEqual(
            normalize_for_exact_match("once daily"),
            normalize_for_exact_match("right eye"),
        )
        self.assertEqual(normalize_for_exact_match(None), "")

    def test_abstention_invalid_and_metric_denominators(self) -> None:
        df = pd.DataFrame(
            {
                "id": ["1", "2", "3", "4", "5"],
                "correct_expansion": ["once daily", "twice daily", "hypertension", "asthma", ""],
            }
        )
        preds = [
            {"predicted_expansion": "Once daily.", "confidence_status": "confident"},   # correct
            {"predicted_expansion": "three times daily", "confidence_status": "confident"},  # incorrect
            {"predicted_expansion": "UNCERTAIN", "confidence_status": "uncertain"},    # abstained
            {"predicted_expansion": "   ", "confidence_status": "confident"},          # invalid/empty
            {"predicted_expansion": "ignored", "confidence_status": "confident"},      # missing gold label
        ]
        m = score_task1_predictions(df, preds)
        self.assertEqual(m["total_examples"], 5)
        self.assertEqual(m["valid_examples"], 4)
        self.assertEqual(m["correct_examples"], 1)
        self.assertEqual(m["incorrect_examples"], 1)
        self.assertEqual(m["uncertain_examples"], 1)
        self.assertEqual(m["invalid_examples"], 1)
        self.assertEqual(m["exact_match_accuracy_pct"], 25.0)
        self.assertEqual(m["coverage_pct"], 50.0)
        self.assertTrue(is_abstention("UNCERTAIN"))

    def test_dataset_validation_duplicate_ids_and_missing_labels(self) -> None:
        bad_df = pd.DataFrame(
            {
                "id": ["001", "001"],
                "sentence": ["Take OD.", "Take BD."],
                "abbreviation": ["OD", "BD"],
                "correct_expansion": ["once daily", ""],
            }
        )
        val = validate_evaluation_dataset(bad_df, "indian_abbreviation_test_100")
        self.assertFalse(val["valid"])
        self.assertEqual(val["duplicate_ids"], 1)
        self.assertEqual(val["missing_labels"], 1)

    def test_adapter_guard_prediction_files_and_error_analysis(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ready, _ = check_finetuned_adapter_ready(root / "models" / "task1_adapter")
            self.assertFalse(ready)

            (root / "configs").mkdir(parents=True, exist_ok=True)
            shutil.copy2(PROJECT_ROOT / "configs" / "baseline_config.yaml", root / "configs" / "baseline_config.yaml")
            (root / "data" / "annotations" / "indian_abbreviations").mkdir(parents=True, exist_ok=True)
            shutil.copy2(
                PROJECT_ROOT / "data" / "annotations" / "indian_abbreviations" / "indian_abbreviation_test_100.csv",
                root / "data" / "annotations" / "indian_abbreviations" / "indian_abbreviation_test_100.csv",
            )

            summary = evaluate_task1(project_root=root, run_models=False)
            eval_dir = root / summary["evaluation_dir"]
            self.assertTrue((eval_dir / "indian_predictions_rule_based.csv").is_file())
            self.assertTrue((eval_dir / "task1_comparison_results.csv").is_file())
            self.assertTrue((eval_dir / "task1_evaluation_summary.json").is_file())

            err_rep = analyze_errors_in_dir(eval_dir)
            self.assertTrue((eval_dir / "task1_error_analysis.csv").is_file())
            self.assertEqual(err_rep["total_errors_or_abstentions"], 0)

            self.assertEqual(
                classify_error_row({"abstention_status": "abstained", "raw_prediction": "UNCERTAIN"}),
                "model_uncertainty",
            )
            self.assertEqual(
                classify_error_row({"abstention_status": "answered", "raw_prediction": "", "context_type": "Prescription"}),
                "formatting_error",
            )


if __name__ == "__main__":
    unittest.main()
