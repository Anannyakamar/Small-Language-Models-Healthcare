"""CLI status check and offline demo launcher for HealthcareSLM.

Phase 14 — Offline Healthcare SLM Application and Demo Development.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.offline_inference import get_local_model_status


def main() -> None:
    """Display local offline model/adapter status and launch instructions."""
    status = get_local_model_status(PROJECT_ROOT)
    print("=" * 72)
    print("Small Language Models — Healthcare: On-Premise Clinical Documentation Assistant")
    print("=" * 72)
    print(f"Project root       : {PROJECT_ROOT}")
    print("Offline enforcement: HF_HUB_OFFLINE=1 (no external inference APIs)")
    print()
    print("Local Model & Adapter Availability:")
    print(f"  - Base Model (Qwen2.5-1.5B-Instruct): {'AVAILABLE' if status['base_model_available'] else 'NOT DOWNLOADED'}")
    print(f"  - Task 1 LoRA Adapter               : {'AVAILABLE' if status['task1_adapter_available'] else 'NOT TRAINED / NOT AVAILABLE'}")
    print(f"  - Task 2 LoRA Adapter               : {'AVAILABLE' if status['task2_adapter_available'] else 'NOT TRAINED / NOT AVAILABLE'}")
    print("  - Task 1 Rule-Based Baseline        : AVAILABLE (Deterministic Fallback)")
    print()
    print("To launch the offline Streamlit web interface:")
    print("  streamlit run src/app.py")
    print()
    print("Safety Notice:")
    print("  - Academic research prototype only; NOT clinically certified.")
    print("  - Every generated output must be reviewed by a qualified clinician.")


if __name__ == "__main__":
    main()
