"""Prepare Task 1 training and validation data in Qwen2.5 instruction-following format.

Phase 8 — Task 1 QLoRA Fine-Tuning.

Strict safety & isolation rules:
- Reads ONLY ``data/splits/task1/train.csv`` and ``data/splits/task1/validation.csv``.
- NEVER reads ``internal_test.csv`` or ``indian_abbreviation_test_100.csv``.
- NEVER modifies raw or previously cleaned datasets.
- Rejects and logs rows with missing/invalid labels or empty sentences.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

TASK1_SYSTEM_PROMPT = (
    "You are a clinical documentation assistant. Given a clinical sentence and a target "
    "abbreviation, provide the exact contextual expansion of the abbreviation. "
    "Do not diagnose, prescribe, or recommend treatment. "
    "If the context is insufficient to determine the meaning, respond with: UNCERTAIN."
)


def get_project_root() -> Path:
    """Return the configurable project root directory."""
    env_root = os.environ.get("HEALTHCARESLM_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parent.parent


def _resolve_columns(df: pd.DataFrame) -> dict[str, str]:
    """Map actual Task 1 split columns to sentence, abbreviation, and label."""
    lower_map = {c.lower(): c for c in df.columns}
    mapping: dict[str, str] = {}
    for cand in ("sentence", "text", "context", "abstract"):
        if cand in lower_map:
            mapping["sentence"] = lower_map[cand]
            break
    for cand in ("abbreviation", "location", "abbr", "target"):
        if cand in lower_map:
            mapping["abbreviation"] = lower_map[cand]
            break
    for cand in ("correct_expansion", "label", "expansion", "answer"):
        if cand in lower_map:
            mapping["label"] = lower_map[cand]
            break
    return mapping


def format_task1_example(sentence: str, abbreviation: str, expansion: str) -> dict[str, Any]:
    """Format a single Task 1 example into chat-style prompt/completion fields."""
    user_prompt = (
        f"Sentence: {sentence.strip()}\n"
        f"Abbreviation: {abbreviation.strip()}\n"
        "Expansion:"
    )
    return {
        "system": TASK1_SYSTEM_PROMPT,
        "user": user_prompt,
        "assistant": expansion.strip(),
        "messages": [
            {"role": "system", "content": TASK1_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": expansion.strip()},
        ],
    }


def _process_split_csv(csv_path: Path, out_jsonl: Path) -> dict[str, Any]:
    """Validate and format one Task 1 split CSV into instruction-following JSONL."""
    df = pd.read_csv(csv_path)
    col_map = _resolve_columns(df)
    missing_roles = [r for r in ("sentence", "abbreviation", "label") if r not in col_map]
    if missing_roles:
        raise ValueError(
            f"Split {csv_path} is missing required columns for roles {missing_roles}. "
            f"Found: {list(df.columns)}"
        )

    formatted_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []

    for idx, row in df.iterrows():
        raw_sent = row[col_map["sentence"]]
        raw_abbr = row[col_map["abbreviation"]]
        raw_label = row[col_map["label"]]

        sent = "" if pd.isna(raw_sent) else str(raw_sent).strip()
        abbr = "" if pd.isna(raw_abbr) else str(raw_abbr).strip()
        label = "" if pd.isna(raw_label) else str(raw_label).strip()

        reasons: list[str] = []
        if not sent:
            reasons.append("empty_sentence")
        if not abbr:
            reasons.append("empty_abbreviation")
        if not label:
            reasons.append("missing_label")

        if reasons:
            rejected_rows.append(
                {
                    "row_index": int(idx),
                    "record_id": str(row["record_id"]) if "record_id" in df.columns else str(idx),
                    "reasons": reasons,
                }
            )
            continue

        item = format_task1_example(sent, abbr, label)
        if "record_id" in df.columns:
            item["record_id"] = str(row["record_id"])
        formatted_rows.append(item)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for item in formatted_rows:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    return {
        "source_csv": str(csv_path),
        "output_jsonl": str(out_jsonl),
        "total_input_rows": int(len(df)),
        "formatted_count": int(len(formatted_rows)),
        "rejected_count": int(len(rejected_rows)),
        "rejected_sample": rejected_rows[:25],
    }


def prepare_task1_datasets(project_root: Path | None = None) -> dict[str, Any]:
    """Prepare Task 1 training and validation JSONL files and preparation report."""
    root = project_root or get_project_root()
    splits_dir = root / "data" / "splits" / "task1"
    processed_dir = root / "data" / "processed" / "task1"
    report_path = processed_dir / "task1_preparation_report.json"

    train_csv = splits_dir / "train.csv"
    val_csv = splits_dir / "validation.csv"

    if not train_csv.is_file() or not val_csv.is_file():
        report = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "source_splits_missing",
            "train_csv_exists": train_csv.is_file(),
            "validation_csv_exists": val_csv.is_file(),
            "train_summary": None,
            "validation_summary": None,
            "warnings": [
                "Task 1 splits (data/splits/task1/train.csv and validation.csv) do not exist yet. "
                "Download and clean MeDAL (Phase 3) and generate splits (Phase 5) before preparing training data."
            ],
        }
        processed_dir.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        return report

    train_summary = _process_split_csv(train_csv, processed_dir / "task1_train_formatted.jsonl")
    val_summary = _process_split_csv(val_csv, processed_dir / "task1_validation_formatted.jsonl")

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "train_csv_exists": True,
        "validation_csv_exists": True,
        "train_summary": train_summary,
        "validation_summary": val_summary,
        "warnings": [],
    }
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    print(json.dumps(prepare_task1_datasets(), indent=2))
