"""4-bit QLoRA fine-tuning script for Task 1: Clinical Abbreviation Resolution.

Phase 8 — Task 1 QLoRA Fine-Tuning.

Key guarantees:
- Trains ONLY on ``data/processed/task1/task1_train_formatted.jsonl`` and validates on
  ``data/processed/task1/task1_validation_formatted.jsonl`` (never on held-out test sets).
- Masks prompt tokens with ``-100`` so cross-entropy loss is computed only on
  the target abbreviation expansion tokens.
- Reports truncation counts instead of silently discarding long examples.
- Checks CUDA / bitsandbytes / PEFT / datasets availability and exits cleanly
  with Google Colab instructions if the local environment is CPU-only.
- Saves unmerged LoRA adapter under ``models/task1_adapter/`` and logs under
  ``results/metrics/task1_training/``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.check_hardware import collect_hardware_report
from src.model_loader import (
    load_base_model,
    load_lora_adapter,
    load_tokenizer,
    load_yaml_config,
    measure_memory_usage,
    prepare_model_for_qlora,
)


def get_project_root() -> Path:
    """Return the configurable project root directory."""
    env_root = os.environ.get("HEALTHCARESLM_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return PROJECT_ROOT


def format_prompt_and_target(example: dict[str, Any]) -> tuple[str, str]:
    """Build deterministic prompt and target strings from a formatted Task 1 record."""
    system_text = str(example.get("system", "")).strip()
    user_text = str(example.get("user", "")).strip()
    target_text = str(example.get("assistant", "")).strip()
    prompt = f"<|im_start|>system\n{system_text}<|im_end|>\n<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n"
    target = f"{target_text}<|im_end|>"
    return prompt, target


def tokenize_with_completion_masking(
    example: dict[str, Any],
    tokenizer: Any,
    max_seq_length: int = 512,
) -> dict[str, Any]:
    """Tokenize prompt + target and mask prompt tokens with ``-100`` in labels."""
    prompt, target = format_prompt_and_target(example)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    target_ids = tokenizer.encode(target, add_special_tokens=False)

    full_ids = prompt_ids + target_ids
    full_labels = ([-100] * len(prompt_ids)) + target_ids
    was_truncated = len(full_ids) > max_seq_length

    if was_truncated:
        full_ids = full_ids[:max_seq_length]
        full_labels = full_labels[:max_seq_length]

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": full_labels,
        "was_truncated": was_truncated,
    }


class PaddedCausalLMDataCollator:
    """Pad variable-length causal LM examples, padding labels with ``-100``."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch_attention_mask.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def check_training_prerequisites(root: Path) -> list[str]:
    """Return a list of missing hardware, package, or dataset prerequisites."""
    issues: list[str] = []
    hw = collect_hardware_report(root)
    if not hw["cuda_available"]:
        issues.append(
            "CUDA GPU is not available locally. Run 4-bit QLoRA training in Google Colab "
            "(notebooks/task1_qlora_training.ipynb) with a T4/L4/A100 GPU runtime."
        )
    for pkg in ("bitsandbytes", "peft", "datasets", "accelerate"):
        if hw.get(f"{pkg}_version") == "not_installed":
            issues.append(f"Required package '{pkg}' is not installed in this environment.")

    train_jsonl = root / "data" / "processed" / "task1" / "task1_train_formatted.jsonl"
    val_jsonl = root / "data" / "processed" / "task1" / "task1_validation_formatted.jsonl"
    if not train_jsonl.is_file():
        issues.append(f"Prepared training file missing: {train_jsonl}")
    if not val_jsonl.is_file():
        issues.append(f"Prepared validation file missing: {val_jsonl}")

    return issues


def _load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                records.append(json.loads(s))
    return records


def train(
    project_root: Path | None = None,
    experiment_id: str | None = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Run Task 1 QLoRA fine-tuning, save adapter & logs, and verify reload."""
    root = project_root or get_project_root()
    issues = check_training_prerequisites(root)
    if issues:
        raise RuntimeError(
            "Cannot launch Task 1 QLoRA training due to missing prerequisites:\n- "
            + "\n- ".join(issues)
        )

    import torch
    from datasets import Dataset
    from transformers import EarlyStoppingCallback, Trainer, TrainingArguments

    train_cfg = load_yaml_config(root / "configs" / "training_task1.yaml")
    quant_cfg_path = root / train_cfg["quantization_config"]
    lora_cfg_path = root / train_cfg["lora_config"]
    quant_cfg = load_yaml_config(quant_cfg_path)

    exp_id = experiment_id or datetime.now(timezone.utc).strftime("task1_%Y%m%d_%H%M%S")
    checkpoint_dir = root / "checkpoints" / exp_id
    if checkpoint_dir.exists():
        raise FileExistsError(f"Checkpoint directory already exists: {checkpoint_dir}")

    adapter_out_dir = root / train_cfg["output"]["output_dir"]
    metrics_dir = root / "results" / "metrics" / "task1_training"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    model_name = train_cfg["base_model"]
    revision = train_cfg.get("base_model_revision", "main")
    max_seq_len = int(train_cfg["data"].get("max_seq_length", 512))

    tokenizer = load_tokenizer(model_name, revision=revision, local_files_only=local_files_only)
    base_model = load_base_model(
        model_name,
        quant_config_path=quant_cfg_path,
        revision=revision,
        local_files_only=local_files_only,
    )
    qlora_model = prepare_model_for_qlora(base_model, lora_cfg_path)

    train_raw = _load_jsonl_records(root / "data" / "processed" / "task1" / "task1_train_formatted.jsonl")
    val_raw = _load_jsonl_records(root / "data" / "processed" / "task1" / "task1_validation_formatted.jsonl")

    train_tok = [tokenize_with_completion_masking(r, tokenizer, max_seq_len) for r in train_raw]
    val_tok = [tokenize_with_completion_masking(r, tokenizer, max_seq_len) for r in val_raw]

    train_truncated = sum(1 for x in train_tok if x.pop("was_truncated"))
    val_truncated = sum(1 for x in val_tok if x.pop("was_truncated"))

    train_ds = Dataset.from_list(train_tok)
    val_ds = Dataset.from_list(val_tok)

    t_args_cfg = train_cfg["training"]
    training_args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        per_device_train_batch_size=int(t_args_cfg["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(t_args_cfg["per_device_eval_batch_size"]),
        gradient_accumulation_steps=int(t_args_cfg["gradient_accumulation_steps"]),
        learning_rate=float(t_args_cfg["learning_rate"]),
        num_train_epochs=float(t_args_cfg["num_train_epochs"]),
        warmup_ratio=float(t_args_cfg["warmup_ratio"]),
        weight_decay=float(t_args_cfg["weight_decay"]),
        lr_scheduler_type=str(t_args_cfg["lr_scheduler_type"]),
        optim=str(t_args_cfg["optim"]),
        gradient_checkpointing=bool(t_args_cfg["gradient_checkpointing"]),
        fp16=bool(t_args_cfg["fp16"]),
        bf16=bool(t_args_cfg["bf16"]),
        seed=int(t_args_cfg["seed"]),
        logging_steps=int(t_args_cfg["logging_steps"]),
        evaluation_strategy=str(t_args_cfg.get("eval_strategy", "steps")),
        eval_steps=int(t_args_cfg["eval_steps"]),
        save_strategy=str(t_args_cfg["save_strategy"]),
        save_steps=int(t_args_cfg["save_steps"]),
        save_total_limit=int(t_args_cfg["save_total_limit"]),
        load_best_model_at_end=bool(t_args_cfg["load_best_model_at_end"]),
        metric_for_best_model=str(t_args_cfg["metric_for_best_model"]),
        report_to="none",
    )

    collator = PaddedCausalLMDataCollator(pad_token_id=tokenizer.pad_token_id)
    trainer = Trainer(
        model=qlora_model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=int(t_args_cfg.get("early_stopping_patience", 3))
            )
        ],
    )

    start_time = time.perf_counter()
    train_result = trainer.train()
    duration_sec = round(time.perf_counter() - start_time, 2)
    eval_metrics = trainer.evaluate()

    # Save unmerged adapter & tokenizer
    adapter_out_dir.mkdir(parents=True, exist_ok=True)
    qlora_model.save_pretrained(str(adapter_out_dir))
    tokenizer.save_pretrained(str(adapter_out_dir))

    with (adapter_out_dir / "experiment_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "experiment_id": exp_id,
                "base_model": model_name,
                "revision": revision,
                "quantization": quant_cfg["quantization"],
                "training_config": train_cfg,
                "train_examples": len(train_ds),
                "validation_examples": len(val_ds),
                "train_truncated_count": train_truncated,
                "validation_truncated_count": val_truncated,
            },
            f,
            indent=2,
        )

    # Save training history & hardware usage
    history_df = pd.DataFrame(trainer.state.log_history)
    history_df.to_csv(metrics_dir / "training_history.csv", index=False, encoding="utf-8")

    hw_usage = measure_memory_usage()
    with (metrics_dir / "hardware_usage.json").open("w", encoding="utf-8") as f:
        json.dump(hw_usage, f, indent=2)

    # Reload verification & synthetic smoke test (NOT the Indian 100-item test set)
    reloaded_base = load_base_model(
        model_name,
        quant_config_path=quant_cfg_path,
        revision=revision,
        local_files_only=True,
    )
    reloaded_model = load_lora_adapter(reloaded_base, adapter_out_dir)
    reloaded_model.eval()

    smoke_prompt, _ = format_prompt_and_target(
        {
            "system": "You are a clinical documentation assistant.",
            "user": "Sentence: Patient advised Tab Paracetamol 500 mg BD.\nAbbreviation: BD\nExpansion:",
            "assistant": "",
        }
    )
    inputs = tokenizer(smoke_prompt, return_tensors="pt").to(reloaded_model.device)
    with torch.no_grad():
        gen_ids = reloaded_model.generate(**inputs, max_new_tokens=24, do_sample=False)
    smoke_output = tokenizer.decode(
        gen_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
    ).strip()

    summary = {
        "experiment_id": exp_id,
        "base_model": model_name,
        "revision": revision,
        "random_seed": t_args_cfg["seed"],
        "training_duration_seconds": duration_sec,
        "train_loss": getattr(train_result, "training_loss", None),
        "eval_loss": eval_metrics.get("eval_loss"),
        "train_examples": len(train_ds),
        "validation_examples": len(val_ds),
        "train_truncated_count": train_truncated,
        "validation_truncated_count": val_truncated,
        "adapter_dir": str(adapter_out_dir),
        "checkpoint_dir": str(checkpoint_dir),
        "smoke_test_output": smoke_output,
        "adapter_reload_verified": bool(smoke_output),
    }
    with (metrics_dir / "training_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 1 QLoRA fine-tuning.")
    parser.add_argument("--experiment-id", type=str, default=None)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    try:
        res = train(experiment_id=args.experiment_id, local_files_only=args.local_files_only)
        print(json.dumps(res, indent=2))
    except RuntimeError as exc:
        print(f"[Task 1 Training Not Started]\n{exc}", file=sys.stderr)
        raise SystemExit(1)
