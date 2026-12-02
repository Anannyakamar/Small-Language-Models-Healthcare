"""Unit tests for Phase 6 baselines, safety preservation, and evaluation metrics."""

from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.evaluate_task1 import score_task1_predictions
from evaluation.evaluate_task2 import (
    compute_flesch_kincaid_grade,
    evaluate_task2,
    evaluate_task2_predictions,
)
from src.baselines.task1_model_baseline import load_baseline_config, parse_task1_model_output
from src.baselines.task1_rule_based import resolve_abbreviation_rule_based
from src.baselines.task2_model_baseline import (
    check_numerical_and_unit_preservation,
    parse_task2_model_output,
)


class TestBaselinesAndEvaluation(unittest.TestCase):
    """Tests for Phase 6 baselines, parsing, safety checks, and evaluation."""

    def test_rule_based_resolution_and_ambiguity(self) -> None:
        oral = resolve_abbreviation_rule_based("Take Tab Metformin 500 mg OD after breakfast.", "OD")
        self.assertEqual(oral["predicted_expansion"], "once daily")
        self.assertEqual(oral["confidence_status"], "confident")

        eye = resolve_abbreviation_rule_based("Instill 2 eye drops in OD every 6 hours.", "OD")
        self.assertEqual(eye["predicted_expansion"], "oculus dexter (right eye)")
        self.assertEqual(eye["confidence_status"], "confident")

        ambig = resolve_abbreviation_rule_based("Documented OD in the chart.", "OD")
        self.assertEqual(ambig["predicted_expansion"], "UNCERTAIN")
        self.assertEqual(ambig["confidence_status"], "uncertain")

        empty = resolve_abbreviation_rule_based("   ", "")
        self.assertEqual(empty["confidence_status"], "uncertain")

    def test_model_output_parsing(self) -> None:
        t1_ok = parse_task1_model_output("Expansion: twice daily\nExtra explanation")
        self.assertEqual(t1_ok["predicted_expansion"], "twice daily")
        self.assertEqual(t1_ok["confidence_status"], "confident")

        t1_unc = parse_task1_model_output("UNCERTAIN")
        self.assertEqual(t1_unc["confidence_status"], "uncertain")

        t1_empty = parse_task1_model_output("")
        self.assertEqual(t1_empty["confidence_status"], "uncertain")

        t2_json = parse_task2_model_output(
            '{"simple_english": "Take 500 mg tablet twice a day.", '
            '"bengali_translation": "দিনে দুইবার ৫০০ মিগ্রা ট্যাবলেট খান।", '
            '"uncertainty_flags": []}'
        )
        self.assertEqual(t2_json["simple_english"], "Take 500 mg tablet twice a day.")
        self.assertTrue(t2_json["needs_clinician_review"])

    def test_numerical_and_unit_preservation(self) -> None:
        ok = check_numerical_and_unit_preservation(
            "Take Tab Amoxicillin 500 mg BD for 5 days.",
            "Take Amoxicillin 500 mg twice daily (BD) for 5 days.",
        )
        self.assertFalse(ok["critical_failure"])

        bad_num = check_numerical_and_unit_preservation(
            "Take Tab Amoxicillin 500 mg BD for 5 days.",
            "Take Amoxicillin 250 mg twice daily for 5 days.",
        )
        self.assertTrue(bad_num["critical_failure"])
        self.assertIn("500", bad_num["missing_numbers"])
        self.assertIn("250", bad_num["invented_numbers"])

        bad_unit = check_numerical_and_unit_preservation(
            "Give 10 ml syrup.",
            "Give 10 tablets.",
        )
        self.assertTrue(bad_unit["critical_failure"])
        self.assertIn("ml", bad_unit["missing_units"])

    def test_evaluation_metrics_and_missing_data(self) -> None:
        df = pd.DataFrame(
            {
                "correct_expansion": ["once daily", "twice daily", "hypertension"],
            }
        )
        preds = [
            {"predicted_expansion": "once daily", "confidence_status": "confident"},
            {"predicted_expansion": "three times daily", "confidence_status": "confident"},
            {"predicted_expansion": "UNCERTAIN", "confidence_status": "uncertain"},
        ]
        m = score_task1_predictions(df, preds)
        self.assertEqual(m["total_examples"], 3)
        self.assertEqual(m["correct_examples"], 1)
        self.assertEqual(m["incorrect_examples"], 1)
        self.assertEqual(m["uncertain_examples"], 1)
        self.assertAlmostEqual(m["exact_match_accuracy"], 0.3333, places=4)

        fk = compute_flesch_kincaid_grade("Take this medicine with water. Call your doctor if fever returns.")
        self.assertGreater(fk, 0.0)

        t2_metrics = evaluate_task2_predictions(
            [{"original_instruction": "Take 500 mg for 5 days."}],
            [{"simple_english": "Take 500 mg for 5 days."}],
        )
        self.assertEqual(t2_metrics["critical_preservation_failure_rate"], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            res = evaluate_task2(project_root=Path(tmp))
            self.assertEqual(res["status"], "not_measured")

    def test_reproducible_baseline_config(self) -> None:
        cfg = load_baseline_config(PROJECT_ROOT / "configs" / "baseline_config.yaml")
        self.assertEqual(cfg["random_seed"], 42)
        self.assertFalse(cfg["generation"]["do_sample"])
        self.assertEqual(cfg["generation"]["temperature"], 0.0)
        self.assertEqual(cfg["models"]["baseline1_small"]["name"], "Qwen/Qwen2.5-1.5B-Instruct")
        self.assertEqual(cfg["models"]["baseline2_large"]["name"], "Qwen/Qwen2.5-7B-Instruct")


if __name__ == "__main__":
    unittest.main()
