"""Baseline 1 & Baseline 2 — Open instruction model inference for Task 1.

Supports ``Qwen/Qwen2.5-1.5B-Instruct`` (Baseline 1) and
``Qwen/Qwen2.5-7B-Instruct`` (Baseline 2) via local Hugging Face Transformers
without fine-tuning and without calling external inference APIs.
"""

from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Any

import yaml


def get_project_root() -> Path:
    """Return the configurable project root directory."""
    env_root = os.environ.get("HEALTHCARESLM_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parent.parent.parent


def load_baseline_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load ``configs/baseline_config.yaml``."""
    path = config_path or (get_project_root() / "configs" / "baseline_config.yaml")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_task1_model_output(raw_output: str) -> dict[str, str]:
    """Parse raw model generation into a structured expansion and uncertainty flag."""
    if not raw_output or not raw_output.strip():
        return {"predicted_expansion": "UNCERTAIN", "confidence_status": "uncertain"}

    first_line = raw_output.strip().splitlines()[0].strip()
    for prefix in ("Expansion:", "Answer:", "Output:"):
        if first_line.lower().startswith(prefix.lower()):
            first_line = first_line[len(prefix) :].strip()

    first_line = first_line.strip(" \"'`.")
    if not first_line or "uncertain" in first_line.lower():
        return {"predicted_expansion": "UNCERTAIN", "confidence_status": "uncertain"}

    return {"predicted_expansion": first_line, "confidence_status": "confident"}


class Task1ModelBaseline:
    """Local instruction-model baseline for Task 1 (no fine-tuning)."""

    def __init__(
        self,
        model_key: str = "baseline1_small",
        config_path: Path | None = None,
        local_files_only: bool = True,
    ) -> None:
        self.config = load_baseline_config(config_path)
        self.model_cfg = self.config["models"][model_key]
        self.gen_cfg = self.config["generation"]
        self.prompt_template = self.config["prompts"]["task1_template"]
        self.local_files_only = local_files_only
        self.model = None
        self.tokenizer = None
        self.load_time_seconds: float | None = None

    def load(self) -> None:
        """Load tokenizer and model weights locally with optional 4-bit quantization."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_name = self.model_cfg["name"]
        revision = self.model_cfg.get("revision", "main")
        quant_cfg = self.model_cfg.get("quantization", {})

        start = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            revision=revision,
            local_files_only=self.local_files_only,
        )

        load_kwargs: dict[str, Any] = {
            "revision": revision,
            "local_files_only": self.local_files_only,
            "device_map": self.model_cfg.get("device", "auto"),
        }

        if quant_cfg.get("load_in_4bit") and torch.cuda.is_available():
            try:
                from transformers import BitsAndBytesConfig

                compute_dtype = getattr(torch, quant_cfg.get("bnb_4bit_compute_dtype", "float16"))
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type=quant_cfg.get("bnb_4bit_quant_type", "nf4"),
                    bnb_4bit_compute_dtype=compute_dtype,
                    bnb_4bit_use_double_quant=quant_cfg.get("bnb_4bit_use_double_quant", True),
                )
            except ImportError as exc:
                raise RuntimeError(
                    "4-bit quantization requested but bitsandbytes is not installed."
                ) from exc

        self.model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
        self.model.eval()
        self.load_time_seconds = round(time.perf_counter() - start, 3)

    def predict(self, sentence: str, abbreviation: str) -> dict[str, Any]:
        """Run deterministic inference for one clinical sentence and abbreviation."""
        if not sentence or not sentence.strip() or not abbreviation or not abbreviation.strip():
            return {
                "predicted_expansion": "UNCERTAIN",
                "confidence_status": "uncertain",
                "inference_time_seconds": 0.0,
                "generated_tokens": 0,
            }

        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model is not loaded. Call load() first.")

        import torch

        prompt = self.prompt_template.format(sentence=sentence.strip(), abbreviation=abbreviation.strip())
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
                max_new_tokens=self.gen_cfg.get("max_new_tokens_task1", 48),
            )
        elapsed = time.perf_counter() - start

        new_token_ids = output_ids[0][inputs["input_ids"].shape[1] :]
        decoded = self.tokenizer.decode(new_token_ids, skip_special_tokens=True)
        parsed = parse_task1_model_output(decoded)
        parsed["inference_time_seconds"] = round(elapsed, 4)
        parsed["generated_tokens"] = int(len(new_token_ids))
        return parsed
