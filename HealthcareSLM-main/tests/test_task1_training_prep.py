"""Unit tests for Phase 8 Task 1 data preparation, masking, collator, and training guards."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.prepare_task1_training import format_task1_example, prepare_task1_datasets
from training.train_task1 import (
    PaddedCausalLMDataCollator,
    check_training_prerequisites,
    tokenize_with_completion_masking,
    train,
)


class _DummyTokenizer:
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) % 250 + 1 for c in text]


class TestTask1TrainingPrep(unittest.TestCase):
    """Tests for Phase 8 preparation, completion masking, and Colab/GPU guard."""

    def test_prepare_task1_datasets_and_missing_splits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing_rep = prepare_task1_datasets(project_root=root)
            self.assertEqual(missing_rep["status"], "source_splits_missing")

            splits_dir = root / "data" / "splits" / "task1"
            splits_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(
                [
                    {"record_id": "1", "TEXT": "Patient has HTN.", "LOCATION": "HTN", "LABEL": "hypertension"},
                    {"record_id": "2", "TEXT": "   ", "LOCATION": "BD", "LABEL": "twice daily"},
                    {"record_id": "3", "TEXT": "Take Tab OD.", "LOCATION": "OD", "LABEL": ""},
                ]
            ).to_csv(splits_dir / "train.csv", index=False)
            pd.DataFrame(
                [{"record_id": "4", "TEXT": "Check CBC.", "LOCATION": "CBC", "LABEL": "complete blood count"}]
            ).to_csv(splits_dir / "validation.csv", index=False)

            rep = prepare_task1_datasets(project_root=root)
            self.assertEqual(rep["status"], "completed")
            self.assertEqual(rep["train_summary"]["formatted_count"], 1)
            self.assertEqual(rep["train_summary"]["rejected_count"], 2)
            self.assertEqual(rep["validation_summary"]["formatted_count"], 1)

            train_jsonl = root / "data" / "processed" / "task1" / "task1_train_formatted.jsonl"
            self.assertTrue(train_jsonl.is_file())

    def test_completion_masking_truncation_and_collator(self) -> None:
        tok = _DummyTokenizer()
        ex = format_task1_example("Take Tab Metformin OD.", "OD", "once daily")

        res = tokenize_with_completion_masking(ex, tok, max_seq_length=512)
        self.assertFalse(res["was_truncated"])
        self.assertEqual(len(res["input_ids"]), len(res["labels"]))
        self.assertIn(-100, res["labels"])
        self.assertTrue(any(lbl != -100 for lbl in res["labels"]))

        trunc = tokenize_with_completion_masking(ex, tok, max_seq_length=20)
        self.assertTrue(trunc["was_truncated"])
        self.assertEqual(len(trunc["input_ids"]), 20)

        collator = PaddedCausalLMDataCollator(pad_token_id=0)
        batch = collator([res, trunc])
        self.assertEqual(batch["input_ids"].shape[0], 2)
        self.assertEqual(batch["labels"][1, -1].item(), -100)

    def test_training_prerequisite_guard_and_notebook_valid_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            issues = check_training_prerequisites(Path(tmp))
            self.assertGreaterEqual(len(issues), 1)
            with self.assertRaises(RuntimeError):
                train(project_root=Path(tmp))

        nb_path = PROJECT_ROOT / "notebooks" / "task1_qlora_training.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 10)


if __name__ == "__main__":
    unittest.main()
