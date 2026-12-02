"""Tests for model_loader.py and hardware checking (without downloading large weights)."""

import os
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.check_hardware import collect_hardware_report
from src.model_loader import (
    build_bnb_quantization_config,
    get_model_config_summary,
    load_lora_adapter,
    load_tokenizer,
    load_yaml_config,
    measure_memory_usage,
)


class TestModelLoading(unittest.TestCase):
    """Tests for model configuration, error handling, and hardware checks."""

    def test_config_summary_and_quantization_error_without_cuda(self) -> None:
        quant_path = PROJECT_ROOT / "configs" / "quantization_config.yaml"
        lora1_path = PROJECT_ROOT / "configs" / "lora_task1.yaml"
        summary = get_model_config_summary(quant_path, lora1_path)

        self.assertEqual(summary["model_name"], "Qwen/Qwen2.5-1.5B-Instruct")
        self.assertEqual(summary["licence"], "Apache-2.0")
        self.assertTrue(summary["quantization"]["load_in_4bit"])
        self.assertEqual(summary["quantization"]["bnb_4bit_quant_type"], "nf4")
        self.assertEqual(summary["lora"]["r"], 16)

        import torch

        if not torch.cuda.is_available():
            with self.assertRaises(RuntimeError):
                build_bnb_quantization_config(load_yaml_config(quant_path))

    def test_missing_adapter_and_local_tokenizer_errors(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_lora_adapter(None, PROJECT_ROOT / "models" / "nonexistent_adapter")

        # Should fail cleanly without downloading when weights are not cached locally
        with self.assertRaises(Exception):
            load_tokenizer("Qwen/Qwen2.5-1.5B-Instruct", local_files_only=True)

    def test_hardware_report_and_memory_measurement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rep = collect_hardware_report(project_root=Path(tmp))
            self.assertIn("python_version", rep)
            self.assertIn("cuda_available", rep)
            self.assertIn("available_disk_space_gb", rep)
            self.assertTrue((Path(tmp) / "results" / "metrics" / "hardware_report.json").is_file())

        mem = measure_memory_usage()
        self.assertIn("cuda_available", mem)

    @unittest.skipUnless(
        os.environ.get("RUN_MODEL_INTEGRATION_TEST") == "1",
        "Set RUN_MODEL_INTEGRATION_TEST=1 to run live tokenizer/model download integration test.",
    )
    def test_optional_live_tokenizer_load(self) -> None:
        tok = load_tokenizer("Qwen/Qwen2.5-1.5B-Instruct", local_files_only=False)
        self.assertIsNotNone(tok)


if __name__ == "__main__":
    unittest.main()
