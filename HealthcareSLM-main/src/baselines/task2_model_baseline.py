"""Task 2 baseline inference & fact-preservation checks (Discharge Simplification & Bengali Translation).

Safety requirements:
- Preserves all medication names, numerical values, doses, units, routes,
  frequencies, durations, warning signs, and follow-up instructions.
- Never invents missing instructions or alters clinical meaning.
- Flags any numerical/unit mismatch or incomplete source instruction for
  clinician review.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import time
from typing import Any

from src.baselines.task1_model_baseline import load_baseline_config

NUMBER_PATTERN = re.compile(r"\b\d+(?:\.\d+)?\b")
CLINICAL_UNIT_PATTERN = re.compile(
    r"\b(mg|mcg|g|kg|ml|l|units|iu|od|bd|tds|qid|hs|iv|im|sc|po|sl|days?|weeks?|months?)\b",
    re.IGNORECASE,
)


def check_numerical_and_unit_preservation(
    source_text: str,
    generated_english: str,
) -> dict[str, Any]:
    """Verify that all numbers and clinical dosing units in source appear in output."""
    src_numbers = NUMBER_PATTERN.findall(source_text or "")
    gen_numbers = NUMBER_PATTERN.findall(generated_english or "")
    missing_numbers = [n for n in src_numbers if n not in gen_numbers]
    invented_numbers = [n for n in gen_numbers if n not in src_numbers]

    src_units = [u.lower() for u in CLINICAL_UNIT_PATTERN.findall(source_text or "")]
    gen_units = [u.lower() for u in CLINICAL_UNIT_PATTERN.findall(generated_english or "")]
    missing_units = [u for u in src_units if u not in gen_units]

    critical_failure = bool(missing_numbers or invented_numbers or missing_units)
    return {
        "critical_failure": critical_failure,
        "missing_numbers": missing_numbers,
        "invented_numbers": invented_numbers,
        "missing_units": missing_units,
    }


def parse_task2_model_output(raw_output: str) -> dict[str, Any]:
    """Parse JSON or structured text output from the Task 2 baseline model."""
    text = (raw_output or "").strip()
    if not text:
        return {
            "simple_english": "",
            "bengali_translation": "",
            "uncertainty_flags": ["empty_model_output"],
            "needs_clinician_review": True,
        }

    try:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            parsed = json.loads(text[start : end + 1])
            flags = parsed.get("uncertainty_flags", [])
            if isinstance(flags, str):
                flags = [flags] if flags else []
            return {
                "simple_english": str(parsed.get("simple_english", "")).strip(),
                "bengali_translation": str(parsed.get("bengali_translation", "")).strip(),
                "uncertainty_flags": flags,
                "needs_clinician_review": True,
            }
    except json.JSONDecodeError:
        pass

    return {
        "simple_english": text,
        "bengali_translation": "",
        "uncertainty_flags": ["unstructured_output_requires_review"],
        "needs_clinician_review": True,
    }


class Task2ModelBaseline:
    """Local instruction-model baseline for Task 2 (no fine-tuning)."""

    def __init__(
        self,
        model_key: str = "baseline1_small",
        config_path: Path | None = None,
        local_files_only: bool = True,
    ) -> None:
        self.config = load_baseline_config(config_path)
        self.model_cfg = self.config["models"][model_key]
        self.gen_cfg = self.config["generation"]
        self.prompt_template = self.config["prompts"]["task2_template"]
        self.local_files_only = local_files_only
        self.model = None
        self.tokenizer = None

    def load(self) -> None:
        """Load tokenizer and model weights locally."""
        from src.baselines.task1_model_baseline import Task1ModelBaseline

        loader = Task1ModelBaseline(
            model_key="baseline1_small"
            if self.model_cfg["name"] == self.config["models"]["baseline1_small"]["name"]
            else "baseline2_large",
            local_files_only=self.local_files_only,
        )
        loader.load()
        self.model = loader.model
        self.tokenizer = loader.tokenizer

    def predict(self, discharge_text: str) -> dict[str, Any]:
        """Generate simplified English + Bengali translation with safety checks."""
        if not discharge_text or not discharge_text.strip():
            return {
                "simple_english": "",
                "bengali_translation": "",
                "uncertainty_flags": ["empty_source_instruction"],
                "preservation_check": {"critical_failure": True},
                "needs_clinician_review": True,
            }

        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model is not loaded. Call load() first.")

        import torch

        prompt = self.prompt_template.format(discharge_text=discharge_text.strip())
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.model_cfg.get("max_input_length", 1024),
        )
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        start = time.perf_counter()
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                do_sample=self.gen_cfg.get("do_sample", False),
                temperature=self.gen_cfg.get("temperature", 0.0),
                top_p=self.gen_cfg.get("top_p", 1.0),
                max_new_tokens=self.gen_cfg.get("max_new_tokens_task2", 384),
            )
        elapsed = time.perf_counter() - start

        new_token_ids = output_ids[0][inputs["input_ids"].shape[1] :]
        decoded = self.tokenizer.decode(new_token_ids, skip_special_tokens=True)
        parsed = parse_task2_model_output(decoded)
        parsed["preservation_check"] = check_numerical_and_unit_preservation(
            discharge_text, parsed["simple_english"]
        )
        parsed["inference_time_seconds"] = round(elapsed, 4)
        parsed["generated_tokens"] = int(len(new_token_ids))
        parsed["needs_clinician_review"] = True
        return parsed
