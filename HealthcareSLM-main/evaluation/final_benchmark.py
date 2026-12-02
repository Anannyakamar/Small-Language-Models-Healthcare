"""Final Phase 15 benchmark aggregator for HealthcareSLM.

Combines observed Task 1 metrics, Task 2 status (kept strictly separate),
Phase 13 safety results, GPU memory / 8 GB deployment verification, and
inference speed measurements into ``results/metrics/final_benchmark.json``.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.gpu_memory_benchmark import run_gpu_memory_benchmark
from evaluation.inference_speed_benchmark import run_inference_speed_benchmark


def _latest_task1_eval_summary(root: Path) -> dict[str, Any] | None:
    eval_base = root / "results" / "metrics" / "task1_evaluation"
    if not eval_base.is_dir():
        return None
    dirs = sorted(d for d in eval_base.iterdir() if d.is_dir())
    for d in reversed(dirs):
        summary_file = d / "task1_evaluation_summary.json"
        if summary_file.is_file():
            return json.loads(summary_file.read_text(encoding="utf-8"))
    return None


def run_final_benchmark(project_root: Path | None = None) -> dict[str, Any]:
    """Run all Phase 15 benchmarks and save ``results/metrics/final_benchmark.json``."""
    root = project_root or PROJECT_ROOT

    gpu_res = run_gpu_memory_benchmark(root)
    speed_res = run_inference_speed_benchmark(root)

    t1_summary = _latest_task1_eval_summary(root)
    safety_path = root / "results" / "metrics" / "safety_test_results.json"
    safety_summary = (
        json.loads(safety_path.read_text(encoding="utf-8"))
        if safety_path.is_file()
        else {"status": "NOT EVALUATED"}
    )

    final_report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project": "Small Language Models — Healthcare: An On-Premise Clinical Documentation Assistant",
        "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
        "task1_benchmark": {
            "source_eval_dir": t1_summary.get("evaluation_dir") if t1_summary else None,
            "comparison_table": t1_summary.get("comparison_table") if t1_summary else "NOT EVALUATED",
        },
        "task2_benchmark": {
            "status": "NOT EVALUATED",
            "reason": "Task 2 dataset readiness is NOT READY (0 human-reviewed aligned examples); Phase 11 & 12 blocked.",
            "factual_preservation": "NOT EVALUATED",
            "omission_rate": "NOT EVALUATED",
            "hallucination_rate": "NOT EVALUATED",
            "english_readability": "NOT EVALUATED",
            "bengali_human_review": "NOT EVALUATED",
        },
        "safety_benchmark": safety_summary,
        "inference_speed_benchmark": speed_res,
        "hardware_benchmark": gpu_res["hardware_benchmark"],
        "deployment_8gb_verification": gpu_res["deployment_8gb_report"],
        "clinical_certification_notice": (
            "This system is an academic research prototype and is NOT approved for clinical or hospital deployment."
        ),
    }

    out_path = root / "results" / "metrics" / "final_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2, ensure_ascii=False)

    return final_report


if __name__ == "__main__":
    print(json.dumps(run_final_benchmark(), indent=2))
