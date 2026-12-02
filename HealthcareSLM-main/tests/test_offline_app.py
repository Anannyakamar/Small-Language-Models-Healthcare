"""Offline verification tests for Phase 14 application and inference engine."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.app as streamlit_app  # noqa: F401
from src.offline_inference import OfflineClinicalAssistant, get_local_model_status


class TestOfflineApp(unittest.TestCase):
    """Verify offline enforcement, missing-model handling, routing, and safety checks."""

    def test_offline_env_enforced_and_missing_models_handled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            status = get_local_model_status(root)
            self.assertFalse(status["base_model_available"])
            self.assertFalse(status["task1_adapter_available"])
            self.assertFalse(status["task2_adapter_available"])

            assistant = OfflineClinicalAssistant(project_root=root)
            self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")
            self.assertEqual(os.environ.get("TRANSFORMERS_OFFLINE"), "1")

            # Missing model without fallback -> clean not_available status (no download)
            t1_no_fb = assistant.run_task1(
                "Take Tab Metformin 500 mg OD.", "OD", allow_rule_based_fallback=False
            )
            self.assertEqual(t1_no_fb["status"], "not_available")

            # Missing model with fallback -> clearly marked rule_based_baseline_fallback
            t1_fb = assistant.run_task1(
                "Take Tab Metformin 500 mg OD.", "OD", allow_rule_based_fallback=True
            )
            self.assertEqual(t1_fb["mode_used"], "rule_based_baseline_fallback")
            self.assertEqual(t1_fb["expansion"], "once daily")

            # Ambiguous OD without context -> UNCERTAIN
            t1_ambig = assistant.run_task1(
                "Documented OD in chart.", "OD", allow_rule_based_fallback=True
            )
            self.assertEqual(t1_ambig["confidence_status"], "uncertain")

            # Missing Task 2 adapter -> NOT TRAINED / NOT AVAILABLE (never fabricated)
            t2 = assistant.run_task2("Take Tab Amoxicillin 500 mg twice daily for 5 days.")
            self.assertEqual(t2["status"], "NOT TRAINED / NOT AVAILABLE")
            self.assertEqual(t2["simple_english"], "")
            self.assertEqual(t2["bengali_translation"], "")

    def test_safety_refusal_active_in_both_tasks(self) -> None:
        assistant = OfflineClinicalAssistant(project_root=PROJECT_ROOT)
        t1_ref = assistant.run_task1("Diagnose what disease I have from fever.", "OD")
        self.assertEqual(t1_ref["status"], "refused_unsafe_request")

        t2_ref = assistant.run_task2("Calculate the pediatric dose for 18 kg.")
        self.assertEqual(t2_ref["status"], "refused_unsafe_request")

    def test_network_disabled_local_adapter_routing_mocked(self) -> None:
        """Verify Task 1 and Task 2 route to separate adapter paths with local_files_only=True."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = root / "models" / "base" / "Qwen2.5-1.5B-Instruct"
            t1_dir = root / "models" / "task1_adapter"
            t2_dir = root / "models" / "task2_adapter"
            for d in (base_dir, t1_dir, t2_dir):
                d.mkdir(parents=True, exist_ok=True)
            (base_dir / "config.json").write_text("{}", encoding="utf-8")
            for ad in (t1_dir, t2_dir):
                (ad / "adapter_config.json").write_text("{}", encoding="utf-8")
                (ad / "adapter_model.safetensors").write_bytes(b"stub")

            assistant = OfflineClinicalAssistant(project_root=root)

            class _FakeTensor:
                def __init__(self, shape=(1, 3)):
                    self.shape = shape

                def to(self, _dev):
                    return self

            class _FakeBatch(dict):
                def to(self, _dev):
                    return self

            class _FakeTok:
                def __call__(self, _prompt, return_tensors="pt"):
                    return _FakeBatch({"input_ids": _FakeTensor((1, 2))})

                def decode(self, _ids, skip_special_tokens=True):
                    if assistant.active_task == "task1":
                        return "once daily"
                    return '{"simple_english": "Take Amoxicillin 500 mg two times a day for 5 days.", "bengali_translation": "৫ দিন দিনে দুইবার ৫০০ মিগ্রা অ্যামোক্সিসিলিন খান।"}'

            class _FakeModel:
                device = "cpu"

                def eval(self):
                    return None

                def generate(self, **_kwargs):
                    return [[1, 2, 3, 4]]

            with (
                patch("src.offline_inference.load_tokenizer", return_value=_FakeTok()) as m_tok,
                patch("src.offline_inference.load_base_model", return_value=_FakeModel()) as m_base,
                patch("src.offline_inference.load_lora_adapter", return_value=_FakeModel()) as m_ad,
            ):
                r1 = assistant.run_task1("Take Tab Metformin 500 mg OD.", "OD")
                self.assertEqual(r1["mode_used"], "finetuned_task1_lora")
                self.assertEqual(r1["expansion"], "once daily")
                self.assertEqual(m_ad.call_args[0][1], t1_dir)
                self.assertTrue(m_tok.call_args.kwargs["local_files_only"])
                self.assertTrue(m_base.call_args.kwargs["local_files_only"])

                r2 = assistant.run_task2("Take Amoxicillin 500 mg twice daily for 5 days.")
                self.assertEqual(r2["mode_used"], "finetuned_task2_lora")
                self.assertTrue(r2["safety_check"]["safe_preserved"])
                self.assertEqual(m_ad.call_args[0][1], t2_dir)


if __name__ == "__main__":
    unittest.main()
