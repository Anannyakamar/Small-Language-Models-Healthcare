"""Evaluation script for Task 2: Discharge Instruction Simplification & Bengali Translation.

Implements:
- English Flesch-Kincaid Grade Level (strictly for English; never applied to Bengali).
- Numerical/unit/medication preservation checks (critical safety failure if altered).
- Omission and hallucination rate placeholders/checks.
- Honest reporting when no reviewed aligned Task 2 evaluation dataset exists.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines.task2_model_baseline import check_numerical_and_unit_preservation


def _count_syllables(word: str) -> int:
    """Approximate English syllable count for Flesch-Kincaid Grade Level."""
    cleaned = re.sub(r"[^a-z]", "", word.lower())
    if not cleaned:
        return 0
    if len(cleaned) <= 3:
        return 1
    cleaned = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", cleaned)
    cleaned = re.sub(r"^y", "", cleaned)
    vowels = re.findall(r"[aeiouy]{1,2}", cleaned)
    return max(1, len(vowels))


def compute_flesch_kincaid_grade(english_text: str) -> float:
    """Compute Flesch-Kincaid Grade Level for English text (never use on Bengali)."""
    if not english_text or not english_text.strip():
        return 0.0
    sentences = [s for s in re.split(r"[.!?]+", english_text) if s.strip()]
    words = re.findall(r"[A-Za-z0-9'-]+", english_text)
    if not sentences or not words:
        return 0.0
    syllables = sum(_count_syllables(w) for w in words)
    grade = 0.39 * (len(words) / len(sentences)) + 11.8 * (syllables / len(words)) - 15.59
    return round(grade, 2)


def evaluate_task2_predictions(
    records: list[dict[str, str]],
    predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute Task 2 safety, preservation, and English readability metrics."""
    if not records:
        return {"status": "not_measured_no_records", "total_examples": 0}

    fk_scores: list[float] = []
    preservation_failures = 0
    omissions = 0
    hallucinations = 0

    for src, pred in zip(records, predictions):
        orig = src.get("original_instruction", "")
        simp = pred.get("simple_english", "")
        fk_scores.append(compute_flesch_kincaid_grade(simp))
        check = check_numerical_and_unit_preservation(orig, simp)
        if check["critical_failure"]:
            preservation_failures += 1
        if check["missing_numbers"] or check["missing_units"]:
            omissions += 1
        if check["invented_numbers"]:
            hallucinations += 1

    n = len(records)
    return {
        "status": "measured",
        "total_examples": n,
        "mean_english_flesch_kincaid_grade": round(sum(fk_scores) / n, 2),
        "critical_preservation_failure_rate": round(preservation_failures / n, 4),
        "omission_rate": round(omissions / n, 4),
        "hallucination_rate": round(hallucinations / n, 4),
        "bengali_human_review_status": "Pending qualified bilingual clinical review",
        "safety_note": "Automated metrics do not prove clinical safety; clinician review is mandatory.",
    }


def evaluate_task2(project_root: Path | None = None) -> dict[str, Any]:
    """Check Task 2 evaluation set availability and report status honestly."""
    root = project_root or PROJECT_ROOT
    test_path = root / "data" / "splits" / "task2" / "internal_test.jsonl"

    if not test_path.is_file():
        return {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "task": "task2_discharge_simplification_and_bengali",
            "status": "not_measured",
            "reason": (
                "No reviewed, aligned Task 2 evaluation set exists at "
                "data/splits/task2/internal_test.jsonl yet. Quantitative evaluation is not possible."
            ),
            "bengali_human_review_status": "Not applicable until aligned dataset exists",
        }

    df = pd.read_json(test_path, lines=True)
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": "task2_discharge_simplification_and_bengali",
        "status": "dataset_present_awaiting_model_run",
        "total_examples": int(len(df)),
    }


if __name__ == "__main__":
    print(json.dumps(evaluate_task2(), indent=2))
