"""Inference speed and startup latency benchmark for HealthcareSLM.

Phase 15 — Final Benchmarking and 8 GB GPU Deployment Verification.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines.task1_rule_based import resolve_abbreviation_rule_based
from src.offline_inference import OfflineClinicalAssistant, get_local_model_status


def run_inference_speed_benchmark(project_root: Path | None = None) -> dict[str, Any]:
    """Measure application startup time, rule-based latency, and model availability."""
    root = project_root or PROJECT_ROOT

    t0 = time.perf_counter()
    _ = OfflineClinicalAssistant(project_root=root)
    status = get_local_model_status(root)
    startup_seconds = round(time.perf_counter() - t0, 4)

    indian_csv = root / "data" / "annotations" / "indian_abbreviations" / "indian_abbreviation_test_100.csv"
    rb_bench: dict[str, Any] = {"status": "NOT TESTED"}
    if indian_csv.is_file():
        df = pd.read_csv(indian_csv, dtype={"id": str})
        t_rb = time.perf_counter()
        for _, row in df.iterrows():
            resolve_abbreviation_rule_based(str(row["sentence"]), str(row["abbreviation"]))
        total_s = time.perf_counter() - t_rb
        rb_bench = {
            "status": "MEASURED",
            "examples": int(len(df)),
            "total_time_seconds": round(total_s, 4),
            "avg_latency_ms": round((total_s / len(df)) * 1000.0, 4) if len(df) else 0.0,
            "examples_per_second": round(len(df) / total_s, 2) if total_s > 0 else 0.0,
        }

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "app_startup_time_seconds": startup_seconds,
        "rule_based_task1_speed": rb_bench,
        "qwen_1_5b_base_speed": {
            "status": "NOT TESTED",
            "reason": "Base model weights not downloaded locally." if not status["base_model_available"] else "Run in GPU environment.",
        },
        "qwen_1_5b_task1_lora_speed": {
            "status": "NOT TESTED",
            "reason": status["task1_status_message"],
        },
        "qwen_1_5b_task2_lora_speed": {
            "status": "NOT TESTED",
            "reason": status["task2_status_message"],
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_inference_speed_benchmark(), indent=2))
