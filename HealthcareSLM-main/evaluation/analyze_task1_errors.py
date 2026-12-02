"""Error analysis script for Task 1: Clinical Abbreviation Resolution.

Phase 9 — Task 1 Evaluation and Error Analysis.

Reads prediction CSVs from an evaluation output directory, classifies errors by
clinical context and failure mode without inventing unsupported categories,
and exports ``task1_error_analysis.csv``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CONTEXT_CATEGORY_MAP = {
    "prescription": "prescription_context",
    "ophthalmology": "ophthalmology_context",
    "history": "clinical_history",
    "examination": "examination",
    "investigation": "investigation",
    "discharge": "discharge_context",
    "discharge / pre-op": "discharge_context",
}


def classify_error_row(row: dict[str, Any]) -> str:
    """Assign a transparent error category based on observed fields."""
    if str(row.get("abstention_status", "")) == "abstained":
        return "model_uncertainty"

    raw_pred = str(row.get("raw_prediction", "") or "").strip()
    if not raw_pred:
        return "formatting_error"
    if len(raw_pred.split()) > 12:
        return "formatting_error"

    ctx = str(row.get("context_type", "") or "").strip().lower()
    if "ophthalm" in str(row.get("sentence", "")).lower() or "eye drop" in str(row.get("sentence", "")).lower():
        return "ophthalmology_context"
    if ctx in CONTEXT_CATEGORY_MAP:
        return CONTEXT_CATEGORY_MAP[ctx]
    if str(row.get("category", "")).strip().lower() == "indian clinical usage":
        return "indian_clinical_abbreviation"
    return "unclassified"


def analyze_errors_in_dir(eval_dir: Path) -> dict[str, Any]:
    """Aggregate all failed/abstained predictions in ``eval_dir`` into ``task1_error_analysis.csv``."""
    pred_files = sorted(eval_dir.glob("*_predictions_*.csv"))
    error_rows: list[dict[str, Any]] = []

    for pfile in pred_files:
        df = pd.read_csv(pfile, dtype={"id": str})
        if df.empty or "exact_match" not in df.columns:
            continue
        failed = df[df["exact_match"] == False]  # noqa: E712
        for _, row in failed.iterrows():
            rec = row.to_dict()
            rec["source_prediction_file"] = pfile.name
            rec["analyzed_error_category"] = classify_error_row(rec)
            error_rows.append(rec)

    out_cols = [
        "source_prediction_file",
        "id",
        "abbreviation",
        "expected_expansion",
        "raw_prediction",
        "normalized_prediction",
        "abstention_status",
        "analyzed_error_category",
        "category",
        "context_type",
        "verification_status",
        "sentence",
    ]
    out_csv = eval_dir / "task1_error_analysis.csv"
    pd.DataFrame(error_rows, columns=out_cols).to_csv(out_csv, index=False, encoding="utf-8")

    by_category = (
        pd.Series([r["analyzed_error_category"] for r in error_rows]).value_counts().to_dict()
        if error_rows
        else {}
    )
    return {
        "eval_dir": str(eval_dir),
        "prediction_files_analyzed": [p.name for p in pred_files],
        "total_errors_or_abstentions": len(error_rows),
        "error_category_counts": by_category,
        "error_analysis_csv": str(out_csv),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze Task 1 evaluation errors.")
    parser.add_argument(
        "--eval-dir",
        type=Path,
        required=True,
        help="Path to timestamped evaluation directory under results/metrics/task1_evaluation/",
    )
    args = parser.parse_args()
    print(json.dumps(analyze_errors_in_dir(args.eval_dir), indent=2))
