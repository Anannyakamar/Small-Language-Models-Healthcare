"""Validation tests for all Phase 7 YAML configuration files."""

from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_loader import load_yaml_config

CONFIG_DIR = PROJECT_ROOT / "configs"


class TestTrainingConfigs(unittest.TestCase):
    """Verify all Phase 7 YAML configs are valid, consistent, and test-isolated."""

    def test_all_yaml_files_parse_cleanly(self) -> None:
        expected_files = [
            "environment.yaml",
            "quantization_config.yaml",
            "lora_task1.yaml",
            "lora_task2.yaml",
            "training_task1.yaml",
            "training_task2.yaml",
        ]
        for fname in expected_files:
            cfg = load_yaml_config(CONFIG_DIR / fname)
            self.assertIsInstance(cfg, dict, f"{fname} did not parse to a dict")

    def test_model_repo_and_quantization_consistency(self) -> None:
        q = load_yaml_config(CONFIG_DIR / "quantization_config.yaml")
        self.assertEqual(q["model"]["name"], "Qwen/Qwen2.5-1.5B-Instruct")
        self.assertEqual(q["model"]["licence"], "Apache-2.0")
        self.assertTrue(q["quantization"]["load_in_4bit"])
        self.assertEqual(q["quantization"]["bnb_4bit_quant_type"], "nf4")
        self.assertIn(q["quantization"]["bnb_4bit_compute_dtype"], ("float16", "bfloat16"))

    def test_separate_adapters_seeds_and_no_test_leakage(self) -> None:
        t1 = load_yaml_config(CONFIG_DIR / "training_task1.yaml")
        t2 = load_yaml_config(CONFIG_DIR / "training_task2.yaml")
        l1 = load_yaml_config(CONFIG_DIR / "lora_task1.yaml")
        l2 = load_yaml_config(CONFIG_DIR / "lora_task2.yaml")

        # Separate adapter output paths
        self.assertNotEqual(l1["adapter_output_dir"], l2["adapter_output_dir"])
        self.assertNotEqual(t1["output"]["output_dir"], t2["output"]["output_dir"])

        # Random seeds configured
        self.assertEqual(t1["training"]["seed"], 42)
        self.assertEqual(t2["training"]["seed"], 42)

        # Indian 100-item test set must never appear in training/validation paths
        for cfg in (t1, t2):
            train_p = cfg["data"]["train_path"]
            val_p = cfg["data"]["validation_path"]
            self.assertNotIn("indian_abbreviation", train_p)
            self.assertNotIn("indian_abbreviation", val_p)
            self.assertNotIn("internal_test", train_p)
            self.assertNotIn("internal_test", val_p)

        # Task 2 must remain marked pending until aligned data exists
        self.assertEqual(t2["status"], "pending_aligned_data")

    def test_no_secrets_in_configs(self) -> None:
        secret_markers = ("hf_", "sk-", "api_key", "password", "token:")
        for yaml_path in CONFIG_DIR.glob("*.yaml"):
            content = yaml_path.read_text(encoding="utf-8").lower()
            for marker in secret_markers:
                self.assertNotIn(marker, content, f"Potential secret marker '{marker}' in {yaml_path.name}")


if __name__ == "__main__":
    unittest.main()
