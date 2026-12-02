"""Reusable model, tokenizer, quantization, and LoRA adapter loading utilities.

Phase 7 — Model Configuration and Training Preparation.

Safety & design guarantees:
- Does NOT load or train any model on module import.
- Does NOT call external inference APIs or expose secrets.
- Handles missing CUDA, missing optional packages (bitsandbytes/peft), and
  out-of-memory errors with clear diagnostic messages.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

def get_project_root() -> Path:
    """Return the configurable project root directory."""
    env_root = os.environ.get("HEALTHCARESLM_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parent.parent


def load_yaml_config(config_path: Path) -> dict[str, Any]:
    """Load a YAML configuration file safely."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML config: {path}")
    return data


def build_bnb_quantization_config(quant_cfg: dict[str, Any]) -> Any:
    """Build a ``BitsAndBytesConfig`` from ``configs/quantization_config.yaml``.

    Raises:
        RuntimeError: If CUDA is unavailable or ``bitsandbytes`` is not installed.
    """
    import torch

    q = quant_cfg.get("quantization", quant_cfg)
    if not q.get("load_in_4bit", False):
        return None

    if not torch.cuda.is_available():
        raise RuntimeError(
            "4-bit QLoRA quantization requires a CUDA-enabled GPU, but CUDA is unavailable."
        )

    try:
        from transformers import BitsAndBytesConfig
    except ImportError as exc:
        raise RuntimeError("transformers.BitsAndBytesConfig is unavailable.") from exc

    try:
        import bitsandbytes  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "4-bit quantization requires 'bitsandbytes', which is not installed."
        ) from exc

    dtype_name = q.get("bnb_4bit_compute_dtype", "float16")
    compute_dtype = getattr(torch, dtype_name, torch.float16)

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=q.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_use_double_quant=bool(q.get("bnb_4bit_use_double_quant", True)),
        bnb_4bit_compute_dtype=compute_dtype,
    )


def load_tokenizer(
    model_name_or_path: str,
    revision: str = "main",
    local_files_only: bool = True,
) -> Any:
    """Load the Hugging Face tokenizer without calling external inference APIs."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        revision=revision,
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base_model(
    model_name_or_path: str,
    quant_config_path: Path | None = None,
    revision: str = "main",
    local_files_only: bool = True,
    device_map: str = "auto",
) -> Any:
    """Load the base causal LM with optional 4-bit quantization and OOM handling."""
    import torch
    from transformers import AutoModelForCausalLM

    load_kwargs: dict[str, Any] = {
        "revision": revision,
        "local_files_only": local_files_only,
        "device_map": device_map,
    }

    if quant_config_path is not None:
        q_cfg = load_yaml_config(quant_config_path)
        bnb_cfg = build_bnb_quantization_config(q_cfg)
        if bnb_cfg is not None:
            load_kwargs["quantization_config"] = bnb_cfg

    try:
        return AutoModelForCausalLM.from_pretrained(model_name_or_path, **load_kwargs)
    except torch.cuda.OutOfMemoryError as exc:
        raise RuntimeError(
            "Insufficient GPU VRAM to load the base model. Try 4-bit quantization or a larger GPU."
        ) from exc


def prepare_model_for_qlora(model: Any, lora_config_path: Path) -> Any:
    """Wrap a quantized base model with PEFT LoRA adapters for training."""
    try:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    except ImportError as exc:
        raise RuntimeError("PEFT is required for QLoRA preparation but is not installed.") from exc

    cfg = load_yaml_config(lora_config_path)
    lora_params = cfg["lora"]
    prepared = prepare_model_for_kbit_training(model)
    peft_cfg = LoraConfig(
        r=int(lora_params["r"]),
        lora_alpha=int(lora_params["lora_alpha"]),
        lora_dropout=float(lora_params["lora_dropout"]),
        bias=str(lora_params.get("bias", "none")),
        task_type=str(lora_params.get("task_type", "CAUSAL_LM")),
        target_modules=list(lora_params["target_modules"]),
    )
    return get_peft_model(prepared, peft_cfg)


def load_lora_adapter(base_model: Any, adapter_dir: Path) -> Any:
    """Attach a saved LoRA adapter to a loaded base model without merging weights."""
    path = Path(adapter_dir)
    if not path.is_dir():
        raise FileNotFoundError(f"LoRA adapter directory not found: {path}")
    try:
        from peft import PeftModel
    except ImportError as exc:
        raise RuntimeError("PEFT is required to load a LoRA adapter.") from exc
    return PeftModel.from_pretrained(base_model, str(path))


def get_model_config_summary(
    quant_config_path: Path,
    lora_config_path: Path,
) -> dict[str, Any]:
    """Return a combined summary of quantization and LoRA settings."""
    q_cfg = load_yaml_config(quant_config_path)
    l_cfg = load_yaml_config(lora_config_path)
    return {
        "model_name": q_cfg["model"]["name"],
        "revision": q_cfg["model"].get("revision", "main"),
        "licence": q_cfg["model"].get("licence", "unknown"),
        "quantization": q_cfg["quantization"],
        "task": l_cfg.get("task"),
        "adapter_output_dir": l_cfg.get("adapter_output_dir"),
        "lora": l_cfg["lora"],
    }


def measure_memory_usage() -> dict[str, Any]:
    """Measure current GPU memory usage when CUDA is available."""
    import torch

    if not torch.cuda.is_available():
        return {"cuda_available": False, "allocated_mb": 0.0, "reserved_mb": 0.0}

    return {
        "cuda_available": True,
        "device_name": torch.cuda.get_device_name(0),
        "allocated_mb": round(torch.cuda.memory_allocated(0) / (1024**2), 2),
        "reserved_mb": round(torch.cuda.memory_reserved(0) / (1024**2), 2),
        "max_allocated_mb": round(torch.cuda.max_memory_allocated(0) / (1024**2), 2),
    }
    
