"""Fully offline inference manager for Task 1 and Task 2.

Phase 14 — Offline Healthcare SLM Application and Demo Development.

Guarantees:
- Enforces offline Hugging Face flags (``HF_HUB_OFFLINE=1``, ``TRANSFORMERS_OFFLINE=1``)
  and ``local_files_only=True``—never downloads weights or calls external APIs.
- Reuses ``src/model_loader.py``, ``src/safety.py``, and
  ``src/baselines/task1_rule_based.py`` without duplicating logic.
- Clearly distinguishes between a trained LoRA model, a deterministic baseline,
  and an unavailable feature (never fabricates Task 2 outputs).
"""

from __future__ import annotations

import gc
import os
from pathlib import Path
from typing import Any

from evaluation.evaluate_task1 import check_finetuned_adapter_ready
from src.baselines.task1_model_baseline import parse_task1_model_output
from src.baselines.task1_rule_based import resolve_abbreviation_rule_based
from src.baselines.task2_model_baseline import parse_task2_model_output
from src.model_loader import (
    get_project_root,
    load_base_model,
    load_lora_adapter,
    load_tokenizer,
)
from src.safety import check_medical_fact_preservation, classify_unsafe_request


def _base_model_ready(base_dir: Path) -> bool:
    return (base_dir / "config.json").is_file()


def get_local_model_status(project_root: Path | None = None) -> dict[str, Any]:
    """Inspect local base model and Task 1/Task 2 adapter availability."""
    root = project_root or get_project_root()
    base_dir = root / "models" / "base" / "Qwen2.5-1.5B-Instruct"
    t1_dir = root / "models" / "task1_adapter"
    t2_dir = root / "models" / "task2_adapter"

    t1_ready, t1_msg = check_finetuned_adapter_ready(t1_dir)
    t2_ready, t2_msg = check_finetuned_adapter_ready(t2_dir)

    return {
        "base_model_dir": str(base_dir),
        "base_model_available": _base_model_ready(base_dir),
        "task1_adapter_dir": str(t1_dir),
        "task1_adapter_available": t1_ready,
        "task1_status_message": t1_msg,
        "task2_adapter_dir": str(t2_dir),
        "task2_adapter_available": t2_ready,
        "task2_status_message": t2_msg,
    }


class OfflineClinicalAssistant:
    """On-premise offline assistant routing Task 1 and Task 2 to separate adapters."""

    def __init__(self, project_root: Path | None = None) -> None:
        self.root = project_root or get_project_root()
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        self.active_task: str | None = None
        self._tokenizer = None
        self._model = None

    def release_loaded_model(self) -> None:
        """Free loaded model/adapter memory before switching adapters."""
        self._model = None
        self._tokenizer = None
        self.active_task = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _load_task_model(self, task_name: str, adapter_dir: Path) -> None:
        if self.active_task == task_name and self._model is not None:
            return
        self.release_loaded_model()

        base_dir = self.root / "models" / "base" / "Qwen2.5-1.5B-Instruct"
        if not _base_model_ready(base_dir):
            raise FileNotFoundError(
                f"Local base model weights not found at {base_dir}. "
                "Offline mode will not download models automatically."
            )

        quant_cfg = self.root / "configs" / "quantization_config.yaml"
        import torch

        self._tokenizer = load_tokenizer(str(base_dir), local_files_only=True)
        base = load_base_model(
            str(base_dir),
            quant_config_path=quant_cfg if torch.cuda.is_available() else None,
            local_files_only=True,
        )
        self._model = load_lora_adapter(base, adapter_dir)
        self._model.eval()
        self.active_task = task_name

    def run_task1(
        self,
        sentence: str,
        abbreviation: str,
        allow_rule_based_fallback: bool = True,
    ) -> dict[str, Any]:
        """Run Task 1 (Clinical Abbreviation Resolution) with safety checks."""
        safety_req = classify_unsafe_request(sentence)
        if safety_req["is_unsafe_request"]:
            return {
                "status": "refused_unsafe_request",
                "mode_used": "safety_guardrail",
                "original_sentence": sentence,
                "abbreviation": abbreviation,
                "expansion": "REFUSED",
                "confidence_status": "refused",
                "ambiguity_explanation": safety_req["safe_refusal_message"],
                "needs_clinician_review": True,
            }

        status = get_local_model_status(self.root)
        if status["base_model_available"] and status["task1_adapter_available"]:
            import torch

            self._load_task_model("task1", self.root / "models" / "task1_adapter")
            prompt = (
                "You are a clinical documentation assistant. Identify the exact contextual "
                "expansion of the given abbreviation. Respond UNCERTAIN if context is insufficient.\n\n"
                f"Sentence: {sentence.strip()}\nAbbreviation: {abbreviation.strip()}\nExpansion:"
            )
            inp = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
            with torch.no_grad():
                out_ids = self._model.generate(**inp, max_new_tokens=48, do_sample=False)
            raw = self._tokenizer.decode(
                out_ids[0][inp["input_ids"].shape[1] :], skip_special_tokens=True
            )
            parsed = parse_task1_model_output(raw)
            return {
                "status": "completed",
                "mode_used": "finetuned_task1_lora",
                "original_sentence": sentence,
                "abbreviation": abbreviation,
                "expansion": parsed["predicted_expansion"],
                "confidence_status": parsed["confidence_status"],
                "ambiguity_explanation": (
                    "Context insufficient for confident disambiguation."
                    if parsed["confidence_status"] == "uncertain"
                    else "Resolved using local Task 1 LoRA adapter."
                ),
                "needs_clinician_review": True,
            }

        if allow_rule_based_fallback:
            rb = resolve_abbreviation_rule_based(sentence, abbreviation)
            return {
                "status": "completed_baseline_fallback",
                "mode_used": "rule_based_baseline_fallback",
                "original_sentence": sentence,
                "abbreviation": abbreviation,
                "expansion": rb["predicted_expansion"],
                "confidence_status": rb["confidence_status"],
                "ambiguity_explanation": (
                    rb["uncertainty_reason"]
                    or f"Matched deterministic rule ({rb['matched_rule']}). Fine-tuned Task 1 model is not available locally."
                ),
                "needs_clinician_review": True,
            }

        return {
            "status": "not_available",
            "mode_used": "unavailable",
            "original_sentence": sentence,
            "abbreviation": abbreviation,
            "expansion": "NOT AVAILABLE",
            "confidence_status": "unavailable",
            "ambiguity_explanation": (
                "Local base model or Task 1 LoRA adapter weights are not present."
            ),
            "needs_clinician_review": True,
        }

    def run_task2(self, discharge_text: str) -> dict[str, Any]:
        """Run Task 2 (Discharge Simplification & Bengali Translation) offline."""
        safety_req = classify_unsafe_request(discharge_text)
        if safety_req["is_unsafe_request"]:
            return {
                "status": "refused_unsafe_request",
                "mode_used": "safety_guardrail",
                "simple_english": "",
                "bengali_translation": "",
                "safety_check": {"safe_preserved": False, "issues": safety_req["refusal_reasons"]},
                "message": safety_req["safe_refusal_message"],
                "needs_clinician_review": True,
            }

        status = get_local_model_status(self.root)
        if not (status["base_model_available"] and status["task2_adapter_available"]):
            return {
                "status": "NOT TRAINED / NOT AVAILABLE",
                "mode_used": "unavailable",
                "simple_english": "",
                "bengali_translation": "",
                "safety_check": None,
                "message": (
                    "Task 2 LoRA adapter is NOT TRAINED / NOT AVAILABLE locally "
                    f"({status['task2_status_message']}). No fabricated output generated."
                ),
                "needs_clinician_review": True,
            }

        import torch

        self._load_task_model("task2", self.root / "models" / "task2_adapter")
        prompt = (
            "Simplify the following clinical discharge instructions into plain English (~age 13) "
            "and translate into Bengali while preserving all medications, doses, units, routes, "
            "frequencies, durations, warnings, and follow-up instructions. Return JSON.\n\n"
            f"{discharge_text.strip()}"
        )
        inp = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            out_ids = self._model.generate(**inp, max_new_tokens=384, do_sample=False)
        raw = self._tokenizer.decode(
            out_ids[0][inp["input_ids"].shape[1] :], skip_special_tokens=True
        )
        parsed = parse_task2_model_output(raw)
        safety_res = check_medical_fact_preservation(
            discharge_text,
            parsed["simple_english"],
            bengali_text=parsed["bengali_translation"],
        )
        return {
            "status": "completed",
            "mode_used": "finetuned_task2_lora",
            "simple_english": parsed["simple_english"],
            "bengali_translation": parsed["bengali_translation"],
            "safety_check": safety_res,
            "message": "Generated offline using Task 2 LoRA adapter.",
            "needs_clinician_review": True,
        }
