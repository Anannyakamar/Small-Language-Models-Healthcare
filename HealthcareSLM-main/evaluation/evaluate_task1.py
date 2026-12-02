"""Phase 9 Evaluation Script for Task 1: Clinical Abbreviation Resolution.

Compares up to four models/baselines on MeDAL held-out ``internal_test.csv``
and the locked 100-item Indian clinical abbreviation test set:
- Model A: Rule-based deterministic baseline
- Model B: Qwen/Qwen2.5-1.5B-Instruct (base, no fine-tuning)
- Model C: Qwen/Qwen2.5-7B-Instruct (larger open instruct model, no fine-tuning)
- Model D: Qwen/Qwen2.5-1.5B-Instruct + Task 1 LoRA Adapter (Phase 8)

Never evaluates an untrained/nonexistent adapter as a fine-tuned model.
Saves timestamped prediction CSVs, comparison table, and summary JSON under
``results/metrics/task1_evaluation/eval_<timestamp>/``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import sys
import time
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines.task1_model_baseline import (
    Task1ModelBaseline,
    load_baseline_config,
    parse_task1_model_output,
)
from src.baselines.task1_rule_based import resolve_abbreviation_rule_based
from src.model_loader import load_base_model, load_lora_adapter, load_tokenizer, measure_memory_usage

PREDICTION_COLUMNS = [
    "id",
    "sentence",
    "abbreviation",
    "expected_expansion",
    "raw_prediction",
    "normalized_prediction",
    "exact_match",
    "abstention_status",
    "error_category",
    "verification_status",
    "category",
    "context_type",
]


def normalize_for_exact_match(text: Any) -> str:
    """Transparent normalization: whitespace, case, and harmless trailing punctuation.

    Never alters clinical meaning or equates distinct expansions such as
    'once daily' and 'right eye'.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    s = str(text).strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = s.strip(".,;:!?\"'() ")
    return s


def get_hardware_summary() -> dict[str, Any]:
    """Collect actual local hardware and runtime details without inventing values."""
    cuda_available = False
    gpu_name = "none"
    torch_version = "not_installed"
    try:
        import torch

        torch_version = torch.__version__
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
    except ImportError:
        pass

    return {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_cores": os.cpu_count(),
        "torch_version": torch_version,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
    }


def validate_evaluation_dataset(df: pd.DataFrame, dataset_name: str) -> dict[str, Any]:
    """Validate IDs, required fields, and missing labels on a Task 1 test set."""
    id_col = "id" if "id" in df.columns else ("record_id" if "record_id" in df.columns else None)
    sent_col = next((c for c in ("sentence", "TEXT", "text") if c in df.columns), None)
    abbr_col = next((c for c in ("abbreviation", "LOCATION", "abbr") if c in df.columns), None)
    label_col = next((c for c in ("correct_expansion", "LABEL", "label") if c in df.columns), None)

    issues: list[str] = []
    if not sent_col or not abbr_col or not label_col:
        issues.append(f"Missing required columns in {dataset_name}: {list(df.columns)}")

    dup_ids = int(df[id_col].duplicated().sum()) if id_col else 0
    if dup_ids > 0:
        issues.append(f"Found {dup_ids} duplicate ID(s) in {dataset_name}.")

    missing_labels = (
        int((df[label_col].isna() | df[label_col].fillna("").astype(str).str.strip().eq("")).sum())
        if label_col
        else len(df)
    )
    if missing_labels > 0:
        issues.append(f"Found {missing_labels} missing label(s) in {dataset_name}.")

    if dataset_name == "indian_abbreviation_test_100" and len(df) != 100:
        issues.append(f"Expected 100 rows in Indian test set, found {len(df)}.")

    return {
        "dataset": dataset_name,
        "total_examples": int(len(df)),
        "valid": len(issues) == 0,
        "duplicate_ids": dup_ids,
        "missing_labels": missing_labels,
        "issues": issues,
        "columns": {"id": id_col, "sentence": sent_col, "abbreviation": abbr_col, "label": label_col},
    }


def is_abstention(raw_prediction: str, confidence_status: str = "") -> bool:
    """Detect whether a prediction is an abstention / uncertainty response."""
    if confidence_status == "uncertain":
        return True
    norm = normalize_for_exact_match(raw_prediction)
    return norm in {"uncertain", "unknown", "abstain", "cannot determine"} or "uncertain" in norm


def score_task1_predictions(
    df: pd.DataFrame,
    predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute exact-match accuracy, coverage, abstentions, and invalid counts."""
    label_col = next((c for c in ("correct_expansion", "LABEL", "label") if c in df.columns), "correct_expansion")

    total = len(df)
    valid = 0
    correct = 0
    incorrect = 0
    uncertain = 0
    invalid = 0

    for (_, row), pred in zip(df.iterrows(), predictions):
        gold_raw = row.get(label_col, "")
        gold_norm = normalize_for_exact_match(gold_raw)
        if not gold_norm:
            continue
        valid += 1

        raw_pred = str(pred.get("predicted_expansion", "") or "")
        conf = str(pred.get("confidence_status", ""))
        norm_pred = normalize_for_exact_match(raw_pred)

        if not norm_pred:
            invalid += 1
            continue
        if is_abstention(raw_pred, conf):
            uncertain += 1
            continue
        if norm_pred == gold_norm:
            correct += 1
        else:
            incorrect += 1

    predictions_made = correct + incorrect
    accuracy_pct = round((correct / valid) * 100.0, 2) if valid > 0 else 0.0
    coverage_pct = round((predictions_made / valid) * 100.0, 2) if valid > 0 else 0.0

    return {
        "total_examples": total,
        "valid_examples": valid,
        "correct_examples": correct,
        "incorrect_examples": incorrect,
        "uncertain_examples": uncertain,
        "invalid_examples": invalid,
        "exact_match_accuracy": round(correct / valid, 4) if valid > 0 else 0.0,
        "exact_match_accuracy_pct": accuracy_pct,
        "coverage_pct": coverage_pct,
    }


def check_finetuned_adapter_ready(adapter_dir: Path) -> tuple[bool, str]:
    """Verify that a trained Task 1 LoRA adapter exists on disk."""
    if not adapter_dir.is_dir():
        return False, f"Adapter directory does not exist: {adapter_dir}"
    has_cfg = (adapter_dir / "adapter_config.json").is_file()
    has_weights = (
        (adapter_dir / "adapter_model.safetensors").is_file()
        or (adapter_dir / "adapter_model.bin").is_file()
    )
    if not (has_cfg and has_weights):
        return (
            False,
            f"Adapter weights/config not found in {adapter_dir} (Phase 8 training has not been executed yet).",
        )
    return True, "Adapter weights and configuration found."


def _build_prediction_rows(
    df: pd.DataFrame,
    predictions: list[dict[str, Any]],
    cols: dict[str, str | None],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, ((_, row), pred) in enumerate(zip(df.iterrows(), predictions)):
        rec_id = str(row[cols["id"]]) if cols["id"] else str(idx)
        sent = str(row[cols["sentence"]]) if cols["sentence"] else ""
        abbr = str(row[cols["abbreviation"]]) if cols["abbreviation"] else ""
        expected = str(row[cols["label"]]) if cols["label"] else ""
        raw_pred = str(pred.get("predicted_expansion", "") or "")
        norm_pred = normalize_for_exact_match(raw_pred)
        abstained = is_abstention(raw_pred, str(pred.get("confidence_status", "")))
        exact_match = (not abstained) and bool(norm_pred) and (norm_pred == normalize_for_exact_match(expected))
        err_cat = ""
        if not exact_match:
            if abstained:
                err_cat = "model_uncertainty"
            elif not norm_pred:
                err_cat = "formatting_error"
            else:
                err_cat = "incorrect_expansion"

        rows.append(
            {
                "id": rec_id,
                "sentence": sent,
                "abbreviation": abbr,
                "expected_expansion": expected,
                "raw_prediction": raw_pred,
                "normalized_prediction": norm_pred,
                "exact_match": exact_match,
                "abstention_status": "abstained" if abstained else "answered",
                "error_category": err_cat,
                "verification_status": str(row.get("verification_status", "")),
                "category": str(row.get("category", "")),
                "context_type": str(row.get("context_type", "")),
            }
        )
    return rows


def evaluate_task1(
    project_root: Path | None = None,
    run_models: bool = False,
) -> dict[str, Any]:
    """Run Phase 9 Task 1 evaluation across all available models and test sets."""
    root = project_root or PROJECT_ROOT
    cfg = load_baseline_config(root / "configs" / "baseline_config.yaml")
    hw = get_hardware_summary()

    ts = datetime.now(timezone.utc).strftime("eval_%Y%m%d_%H%M%S")
    eval_dir = root / "results" / "metrics" / "task1_evaluation" / ts
    eval_dir.mkdir(parents=True, exist_ok=True)

    adapter_dir = root / "models" / "task1_adapter"
    adapter_ready, adapter_msg = check_finetuned_adapter_ready(adapter_dir)

    datasets_info = {
        "medal": root / cfg["datasets"]["task1_medal_internal_test"],
        "indian": root / cfg["datasets"]["task1_indian_test_100"],
    }

    dataset_validations: dict[str, Any] = {}
    loaded_dfs: dict[str, pd.DataFrame] = {}
    for ds_key, ds_path in datasets_info.items():
        if ds_path.is_file():
            df = pd.read_csv(ds_path, dtype={"id": str})
            loaded_dfs[ds_key] = df
            dataset_validations[ds_key] = validate_evaluation_dataset(df, ds_key)
        else:
            dataset_validations[ds_key] = {
                "dataset": ds_key,
                "total_examples": 0,
                "valid": False,
                "issues": [f"Dataset not found: {ds_path.relative_to(root).as_posix()}"],
            }

    model_specs = [
        ("rule_based", "Rule-based (Model A)"),
        ("base_1_5b", "Qwen2.5-1.5B-Instruct base (Model B)"),
        ("large_model", "Qwen2.5-7B-Instruct larger (Model C)"),
        ("finetuned", "Qwen2.5-1.5B-Instruct + Task 1 LoRA (Model D)"),
    ]

    comparison_rows: list[dict[str, Any]] = []
    saved_prediction_files: list[str] = []

    for model_key, model_label in model_specs:
        per_ds_metrics: dict[str, dict[str, Any]] = {}
        notes: list[str] = []

        for ds_key in ("medal", "indian"):
            if ds_key not in loaded_dfs:
                notes.append(f"{ds_key}: dataset missing")
                continue

            df = loaded_dfs[ds_key]
            val_info = dataset_validations[ds_key]
            cols = val_info["columns"]

            if model_key == "rule_based":
                t0 = time.perf_counter()
                preds = [
                    resolve_abbreviation_rule_based(
                        str(r[cols["sentence"]]),
                        str(r[cols["abbreviation"]]),
                        None if pd.isna(r.get("candidate_expansions")) else str(r.get("candidate_expansions")),
                    )
                    for _, r in df.iterrows()
                ]
                elapsed = round(time.perf_counter() - t0, 4)
                metrics = score_task1_predictions(df, preds)
                metrics["total_time_seconds"] = elapsed
                metrics["avg_time_seconds"] = round(elapsed / len(df), 6) if len(df) else 0.0
                if ds_key == "indian" and "verification_status" in df.columns:
                    ver_mask = df["verification_status"] == "Verified"
                    rev_mask = df["verification_status"] == "Review required"
                    metrics["verified_subset"] = score_task1_predictions(
                        df[ver_mask], [p for p, m in zip(preds, ver_mask.tolist()) if m]
                    )
                    metrics["review_required_subset"] = score_task1_predictions(
                        df[rev_mask], [p for p, m in zip(preds, rev_mask.tolist()) if m]
                    )
                per_ds_metrics[ds_key] = metrics

                pred_rows = _build_prediction_rows(df, preds, cols)
                out_csv = eval_dir / f"{ds_key}_predictions_{model_key}.csv"
                pd.DataFrame(pred_rows, columns=PREDICTION_COLUMNS).to_csv(out_csv, index=False, encoding="utf-8")
                saved_prediction_files.append(out_csv.relative_to(root).as_posix())

            elif model_key == "finetuned" and not adapter_ready:
                notes.append(adapter_msg)
            elif not run_models:
                notes.append("Model weights not loaded locally (pass --run-models with weights/GPU).")
            else:
                try:
                    if model_key in ("base_1_5b", "large_model"):
                        cfg_key = "baseline1_small" if model_key == "base_1_5b" else "baseline2_large"
                        runner = Task1ModelBaseline(model_key=cfg_key, local_files_only=True)
                        runner.load()
                        preds = [
                            runner.predict(str(r[cols["sentence"]]), str(r[cols["abbreviation"]]))
                            for _, r in df.iterrows()
                        ]
                        load_s = runner.load_time_seconds
                    else:
                        import torch

                        quant_path = root / "configs" / "quantization_config.yaml"
                        t_load = time.perf_counter()
                        tok = load_tokenizer("Qwen/Qwen2.5-1.5B-Instruct", local_files_only=True)
                        base = load_base_model(
                            "Qwen/Qwen2.5-1.5B-Instruct",
                            quant_config_path=quant_path if torch.cuda.is_available() else None,
                            local_files_only=True,
                        )
                        peft_m = load_lora_adapter(base, adapter_dir)
                        peft_m.eval()
                        load_s = round(time.perf_counter() - t_load, 3)

                        preds = []
                        tmpl = cfg["prompts"]["task1_template"]
                        for _, r in df.iterrows():
                            prompt = tmpl.format(
                                sentence=str(r[cols["sentence"]]),
                                abbreviation=str(r[cols["abbreviation"]]),
                            )
                            inp = tok(prompt, return_tensors="pt").to(peft_m.device)
                            t_inf = time.perf_counter()
                            with torch.no_grad():
                                out_ids = peft_m.generate(**inp, max_new_tokens=48, do_sample=False)
                            dt = time.perf_counter() - t_inf
                            dec = tok.decode(out_ids[0][inp["input_ids"].shape[1] :], skip_special_tokens=True)
                            parsed = parse_task1_model_output(dec)
                            parsed["inference_time_seconds"] = round(dt, 4)
                            preds.append(parsed)

                    metrics = score_task1_predictions(df, preds)
                    metrics["load_time_seconds"] = load_s
                    metrics["memory"] = measure_memory_usage()
                    per_ds_metrics[ds_key] = metrics

                    pred_rows = _build_prediction_rows(df, preds, cols)
                    out_csv = eval_dir / f"{ds_key}_predictions_{model_key}.csv"
                    pd.DataFrame(pred_rows, columns=PREDICTION_COLUMNS).to_csv(out_csv, index=False, encoding="utf-8")
                    saved_prediction_files.append(out_csv.relative_to(root).as_posix())
                except Exception as exc:
                    notes.append(f"{ds_key}: unavailable ({exc})")

        medal_acc = (
            f"{per_ds_metrics['medal']['exact_match_accuracy_pct']}%"
            if "medal" in per_ds_metrics
            else "Unavailable"
        )
        indian_acc = (
            f"{per_ds_metrics['indian']['exact_match_accuracy_pct']}%"
            if "indian" in per_ds_metrics
            else "Unavailable"
        )
        indian_cov = (
            f"{per_ds_metrics['indian']['coverage_pct']}%"
            if "indian" in per_ds_metrics
            else "Unavailable"
        )
        comparison_rows.append(
            {
                "Model": model_label,
                "MeDAL Accuracy": medal_acc,
                "Indian 100 Accuracy": indian_acc,
                "Coverage": indian_cov,
                "Evaluation Notes": "; ".join(sorted(set(notes))) if notes else "Evaluated on all valid examples.",
            }
        )

    comp_path = eval_dir / "task1_comparison_results.csv"
    pd.DataFrame(comparison_rows).to_csv(comp_path, index=False, encoding="utf-8")

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_dir": eval_dir.relative_to(root).as_posix(),
        "hardware": hw,
        "adapter_ready": adapter_ready,
        "adapter_status_message": adapter_msg,
        "dataset_validations": dataset_validations,
        "comparison_table": comparison_rows,
        "saved_prediction_files": saved_prediction_files,
        "clinician_validation_notice": "The 100-item Indian test set has not yet undergone independent clinician validation.",
    }
    summary_path = eval_dir / "task1_evaluation_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 9 Task 1 evaluation.")
    parser.add_argument("--run-models", action="store_true", help="Load local Hugging Face models/adapters.")
    args = parser.parse_args()
    print(json.dumps(evaluate_task1(run_models=args.run_models), indent=2))
    