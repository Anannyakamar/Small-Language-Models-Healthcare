"""8 GB GPU memory and storage benchmark for HealthcareSLM.

Phase 15 — Final Benchmarking and 8 GB GPU Deployment Verification.

Measures actual disk storage sizes, CUDA VRAM before/after loading, peak VRAM
during inference, and classifies each configuration against an 8 GB (8192 MB)
budget as ``PASS``, ``FAIL``, or ``NOT TESTED``. Never fabricates VRAM numbers.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.check_hardware import collect_hardware_report
from src.offline_inference import get_local_model_status

TARGET_VRAM_LIMIT_MB = 8192.0


def get_dir_size_mb(path: Path) -> float:
    """Return total size in MB of files under ``path``."""
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024**2), 2)


def classify_8gb_fit(peak_vram_mb: float | None, error: str | None = None) -> str:
    """Classify 8 GB deployment fit based strictly on measured peak VRAM."""
    if error:
        if "out of memory" in error.lower():
            return "FAIL"
        return "NOT TESTED"
    if peak_vram_mb is None:
        return "NOT TESTED"
    return "PASS" if peak_vram_mb <= TARGET_VRAM_LIMIT_MB else "FAIL"


def run_gpu_memory_benchmark(project_root: Path | None = None) -> dict[str, Any]:
    """Measure storage and (when CUDA + weights exist) GPU memory usage."""
    root = project_root or PROJECT_ROOT
    hw = collect_hardware_report(root)
    status = get_local_model_status(root)

    base_dir = root / "models" / "base" / "Qwen2.5-1.5B-Instruct"
    t1_dir = root / "models" / "task1_adapter"
    t2_dir = root / "models" / "task2_adapter"

    storage_mb = {
        "base_model_mb": get_dir_size_mb(base_dir),
        "task1_adapter_mb": get_dir_size_mb(t1_dir),
        "task2_adapter_mb": get_dir_size_mb(t2_dir),
    }

    configs_to_test = [
        ("Qwen2.5-1.5B-Instruct (base)", status["base_model_available"], "4-bit NF4"),
        ("Qwen2.5-1.5B-Instruct + Task 1 adapter", status["base_model_available"] and status["task1_adapter_available"], "4-bit NF4"),
        ("Qwen2.5-1.5B-Instruct + Task 2 adapter", status["base_model_available"] and status["task2_adapter_available"], "4-bit NF4"),
        ("Qwen2.5-7B-Instruct (larger baseline)", False, "4-bit NF4"),
    ]

    deployment_results: list[dict[str, Any]] = []
    for name, weights_ready, quant in configs_to_test:
        if not hw["cuda_available"]:
            deployment_results.append(
                {
                    "configuration": name,
                    "quantization": quant,
                    "status": "NOT TESTED",
                    "vram_before_mb": None,
                    "vram_after_load_mb": None,
                    "peak_vram_mb": None,
                    "fits_within_8gb": "NOT TESTED",
                    "reason": "No CUDA GPU available in local environment (cuda_available=false).",
                }
            )
            continue

        if not weights_ready:
            deployment_results.append(
                {
                    "configuration": name,
                    "quantization": quant,
                    "status": "NOT TESTED",
                    "vram_before_mb": None,
                    "vram_after_load_mb": None,
                    "peak_vram_mb": None,
                    "fits_within_8gb": "NOT TESTED",
                    "reason": "Local model/adapter weights not present on disk.",
                }
            )
            continue

        # Live CUDA measurement path (when both CUDA & weights exist)
        try:
            import gc
            import torch
            from src.model_loader import load_base_model, load_lora_adapter, load_tokenizer

            torch.cuda.reset_peak_memory_stats(0)
            vram_before = round(torch.cuda.memory_allocated(0) / (1024**2), 2)
            t0 = time.perf_counter()
            tok = load_tokenizer(str(base_dir), local_files_only=True)
            model = load_base_model(
                str(base_dir),
                quant_config_path=root / "configs" / "quantization_config.yaml",
                local_files_only=True,
            )
            if "Task 1" in name:
                model = load_lora_adapter(model, t1_dir)
            elif "Task 2" in name:
                model = load_lora_adapter(model, t2_dir)
            load_s = round(time.perf_counter() - t0, 3)
            vram_after = round(torch.cuda.memory_allocated(0) / (1024**2), 2)

            inp = tok("Patient advised Tab Metformin 500 mg OD.", return_tensors="pt").to(model.device)
            with torch.no_grad():
                _ = model.generate(**inp, max_new_tokens=16, do_sample=False)
            peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024**2), 2)
            fit_status = classify_8gb_fit(peak_vram)

            del model, tok
            gc.collect()
            torch.cuda.empty_cache()

            deployment_results.append(
                {
                    "configuration": name,
                    "quantization": quant,
                    "status": fit_status,
                    "load_time_seconds": load_s,
                    "vram_before_mb": vram_before,
                    "vram_after_load_mb": vram_after,
                    "peak_vram_mb": peak_vram,
                    "fits_within_8gb": fit_status,
                    "reason": f"Measured peak VRAM {peak_vram} MB vs {TARGET_VRAM_LIMIT_MB} MB limit.",
                }
            )
        except Exception as exc:
            deployment_results.append(
                {
                    "configuration": name,
                    "quantization": quant,
                    "status": classify_8gb_fit(None, str(exc)),
                    "vram_before_mb": None,
                    "vram_after_load_mb": None,
                    "peak_vram_mb": None,
                    "fits_within_8gb": classify_8gb_fit(None, str(exc)),
                    "reason": str(exc),
                }
            )

    hw_bench = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": hw,
        "storage_sizes_mb": storage_mb,
        "target_vram_limit_mb": TARGET_VRAM_LIMIT_MB,
    }
    deploy_report = {
        "generated_at_utc": hw_bench["generated_at_utc"],
        "target_vram_limit_mb": TARGET_VRAM_LIMIT_MB,
        "hardware_summary": hw,
        "configurations": deployment_results,
        "overall_8gb_verification_status": (
            "NOT TESTED"
            if all(c["status"] == "NOT TESTED" for c in deployment_results)
            else "MEASURED"
        ),
    }

    metrics_dir = root / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with (metrics_dir / "hardware_benchmark.json").open("w", encoding="utf-8") as f:
        json.dump(hw_bench, f, indent=2)
    with (metrics_dir / "deployment_8gb_report.json").open("w", encoding="utf-8") as f:
        json.dump(deploy_report, f, indent=2)

    return {"hardware_benchmark": hw_bench, "deployment_8gb_report": deploy_report}


if __name__ == "__main__":
    print(json.dumps(run_gpu_memory_benchmark(), indent=2))
