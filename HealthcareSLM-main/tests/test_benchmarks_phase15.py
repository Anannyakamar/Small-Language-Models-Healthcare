"""Unit tests for Phase 15 GPU memory, inference speed, and final benchmark scripts."""

from pathlib import Path
import shutil
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.final_benchmark import run_final_benchmark
from evaluation.gpu_memory_benchmark import classify_8gb_fit, get_dir_size_mb, run_gpu_memory_benchmark
from evaluation.inference_speed_benchmark import run_inference_speed_benchmark


class TestBenchmarksPhase15(unittest.TestCase):
    """Tests for Phase 15 benchmarking and 8 GB deployment classification."""

    def test_8gb_fit_classification_and_dir_size(self) -> None:
        self.assertEqual(classify_8gb_fit(4200.0), "PASS")
        self.assertEqual(classify_8gb_fit(8192.0), "PASS")
        self.assertEqual(classify_8gb_fit(8500.0), "FAIL")
        self.assertEqual(classify_8gb_fit(None), "NOT TESTED")
        self.assertEqual(classify_8gb_fit(None, "CUDA out of memory"), "FAIL")
        self.assertEqual(get_dir_size_mb(PROJECT_ROOT / "nonexistent_dir"), 0.0)

    def test_benchmarks_on_temp_root_without_fabricating_vram(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data" / "annotations" / "indian_abbreviations").mkdir(parents=True, exist_ok=True)
            shutil.copy2(
                PROJECT_ROOT / "data" / "annotations" / "indian_abbreviations" / "indian_abbreviation_test_100.csv",
                root / "data" / "annotations" / "indian_abbreviations" / "indian_abbreviation_test_100.csv",
            )

            gpu_res = run_gpu_memory_benchmark(project_root=root)
            self.assertTrue((root / "results" / "metrics" / "hardware_benchmark.json").is_file())
            self.assertTrue((root / "results" / "metrics" / "deployment_8gb_report.json").is_file())
            for cfg in gpu_res["deployment_8gb_report"]["configurations"]:
                if not gpu_res["hardware_benchmark"]["hardware"]["cuda_available"]:
                    self.assertEqual(cfg["status"], "NOT TESTED")
                    self.assertIsNone(cfg["peak_vram_mb"])

            speed_res = run_inference_speed_benchmark(project_root=root)
            self.assertEqual(speed_res["rule_based_task1_speed"]["status"], "MEASURED")
            self.assertEqual(speed_res["rule_based_task1_speed"]["examples"], 100)

            final_res = run_final_benchmark(project_root=root)
            self.assertTrue((root / "results" / "metrics" / "final_benchmark.json").is_file())
            self.assertEqual(final_res["task2_benchmark"]["status"], "NOT EVALUATED")


if __name__ == "__main__":
    unittest.main()
