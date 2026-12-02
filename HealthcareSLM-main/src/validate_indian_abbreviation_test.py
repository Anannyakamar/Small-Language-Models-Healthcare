"""Quality-control and contamination-check script for the 100-item Indian abbreviation test set.

Phase 4 — Indian Clinical Abbreviation Test Set Creation.

Never modifies answers or test rows to force validation to pass; reports every
check and failure transparently.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Any

import pandas as pd

REQUIRED_COLUMNS = [
    "id",
    "sentence",
    "abbreviation",
    "candidate_expansions",
    "correct_expansion",
    "category",
    "context_type",
    "difficulty",
    "source",
    "source_url",
    "verification_status",
    "annotation_notes",
]

EXPECTED_IDS = [f"{i:03d}" for i in range(1, 101)]


def get_project_root() -> Path:
    """Return the configurable project root directory."""
    env_root = os.environ.get("HEALTHCARESLM_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parent.parent


def _norm_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value).strip()).lower()


def check_training_contamination(
    test_df: pd.DataFrame,
    project_root: Path,
) -> dict[str, Any]:
    """Compare test sentences against available training CSVs for exact/normalized overlap."""
    candidate_dirs = [
        project_root / "data" / "processed" / "task1",
        project_root / "data" / "raw" / "meDAL",
        project_root / "data" / "splits",
    ]
    checked_files: list[str] = []
    train_sentences_exact: set[str] = set()
    train_sentences_norm: set[str] = set()

    for d in candidate_dirs:
        if not d.exists():
            continue
        for csv_path in sorted(d.rglob("*.csv")):
            checked_files.append(csv_path.relative_to(project_root).as_posix())
            try:
                train_df = pd.read_csv(csv_path)
            except Exception:
                continue
            for col in ("TEXT", "text", "sentence", "context", "abstract"):
                if col in train_df.columns:
                    vals = train_df[col].dropna().astype(str)
                    train_sentences_exact.update(vals.tolist())
                    train_sentences_norm.update(_norm_text(v) for v in vals.tolist())

    exact_matches: list[str] = []
    norm_matches: list[str] = []
    if train_sentences_exact:
        for _, row in test_df.iterrows():
            s = str(row.get("sentence", ""))
            if s in train_sentences_exact:
                exact_matches.append(str(row.get("id", "")))
            elif _norm_text(s) in train_sentences_norm:
                norm_matches.append(str(row.get("id", "")))

    limitations = []
    if not checked_files:
        limitations.append(
            "No local training CSV files were found in data/processed/task1/, data/raw/meDAL/, or data/splits/; "
            "re-run contamination check after training datasets are downloaded and split."
        )

    return {
        "method": "Exact string match and whitespace/case-normalized sentence match against available training CSVs",
        "training_files_checked": checked_files,
        "exact_overlap_count": len(exact_matches),
        "normalized_overlap_count": len(norm_matches),
        "overlapping_ids": sorted(set(exact_matches + norm_matches)),
        "limitations": limitations,
    }


def validate_test_set(project_root: Path | None = None) -> dict[str, Any]:
    """Run all 13 quality-control checks and write the Phase 4 summary report."""
    root = project_root or get_project_root()
    test_csv = root / "data" / "annotations" / "indian_abbreviations" / "indian_abbreviation_test_100.csv"
    review_csv = root / "data" / "annotations" / "indian_abbreviations" / "review_required.csv"
    report_path = root / "results" / "cleaning_reports" / "indian_abbreviation_test_report.json"

    df = pd.read_csv(test_csv, dtype={"id": str})
    failures: list[str] = []

    # 1. Exactly 100 examples
    check_count_100 = len(df) == 100
    if not check_count_100:
        failures.append(f"Expected 100 rows, found {len(df)}.")

    # 2 & 3. IDs unique and range from 001 to 100
    ids = df["id"].astype(str).tolist() if "id" in df.columns else []
    check_ids_unique = len(ids) == len(set(ids))
    check_ids_range = sorted(ids) == EXPECTED_IDS
    if not check_ids_unique:
        failures.append("Duplicate IDs detected.")
    if not check_ids_range:
        failures.append("IDs do not match exact range 001..100.")

    # 4, 5, 6. No empty sentence, abbreviation, or correct_expansion
    empty_sentences = int(df["sentence"].isna().sum() + df["sentence"].fillna("").astype(str).str.strip().eq("").sum()) if "sentence" in df.columns else len(df)
    empty_abbrs = int(df["abbreviation"].isna().sum() + df["abbreviation"].fillna("").astype(str).str.strip().eq("").sum()) if "abbreviation" in df.columns else len(df)
    empty_expansions = int(df["correct_expansion"].isna().sum() + df["correct_expansion"].fillna("").astype(str).str.strip().eq("").sum()) if "correct_expansion" in df.columns else len(df)
    if empty_sentences > 0:
        failures.append(f"Found {empty_sentences} empty sentence(s).")
    if empty_abbrs > 0:
        failures.append(f"Found {empty_abbrs} empty abbreviation(s).")
    if empty_expansions > 0:
        failures.append(f"Found {empty_expansions} empty correct_expansion(s).")

    # 7. Abbreviation appears in the sentence
    missing_abbr_in_sentence: list[str] = []
    if "sentence" in df.columns and "abbreviation" in df.columns:
        for _, row in df.iterrows():
            abbr = str(row["abbreviation"]).strip()
            sent = str(row["sentence"])
            if abbr not in sent:
                missing_abbr_in_sentence.append(str(row.get("id", "")))
    if missing_abbr_in_sentence:
        failures.append(f"Abbreviation missing from sentence for IDs: {missing_abbr_in_sentence}")

    # 8. Required columns
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        failures.append(f"Missing required columns: {missing_cols}")

    # 9. Duplicate sentences
    exact_dup_sentences = int(df["sentence"].duplicated().sum()) if "sentence" in df.columns else 0
    norm_dup_sentences = int(df["sentence"].apply(_norm_text).duplicated().sum()) if "sentence" in df.columns else 0
    if exact_dup_sentences > 0 or norm_dup_sentences > 0:
        failures.append(f"Duplicate sentences found (exact={exact_dup_sentences}, normalized={norm_dup_sentences}).")

    # 10. Duplicate abbreviation-context pairs
    dup_abbr_ctx = int(
        df.assign(_s=df["sentence"].apply(_norm_text)).duplicated(subset=["abbreviation", "_s"]).sum()
    ) if {"abbreviation", "sentence"}.issubset(df.columns) else 0
    if dup_abbr_ctx > 0:
        failures.append(f"Duplicate (abbreviation, sentence) pairs found: {dup_abbr_ctx}.")

    # 11. Training-set contamination check
    contamination = check_training_contamination(df, root)
    if contamination["exact_overlap_count"] > 0 or contamination["normalized_overlap_count"] > 0:
        failures.append(f"Training contamination detected for IDs: {contamination['overlapping_ids']}")

    # 12. Review-required examples are not silently treated as Verified
    status_counts = df["verification_status"].value_counts().to_dict() if "verification_status" in df.columns else {}
    verified_count = int(status_counts.get("Verified", 0))
    review_count = int(status_counts.get("Review required", 0))
    review_file_matches = True
    if review_csv.is_file():
        rev_df = pd.read_csv(review_csv, dtype={"id": str})
        expected_rev_ids = sorted(df.loc[df["verification_status"] == "Review required", "id"].astype(str).tolist())
        actual_rev_ids = sorted(rev_df["id"].astype(str).tolist()) if "id" in rev_df.columns else []
        review_file_matches = expected_rev_ids == actual_rev_ids
        if not review_file_matches:
            failures.append("review_required.csv IDs do not match Review required rows in main CSV.")
    else:
        review_file_matches = False
        failures.append("review_required.csv does not exist.")

    # 13. Source fields present for Verified examples
    verified_df = df[df["verification_status"] == "Verified"] if "verification_status" in df.columns else df.iloc[0:0]
    missing_source_for_verified = int(
        (
            verified_df["source"].isna()
            | verified_df["source"].fillna("").astype(str).str.strip().eq("")
            | verified_df["source_url"].isna()
            | verified_df["source_url"].fillna("").astype(str).str.strip().eq("")
        ).sum()
    )
    if missing_source_for_verified > 0:
        failures.append(f"{missing_source_for_verified} Verified example(s) lack source or source_url.")

    report: dict[str, Any] = {
        "dataset_path": test_csv.relative_to(root).as_posix(),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "clinician_validation_notice": "This test set has not yet undergone independent clinician validation.",
        "total_examples": int(len(df)),
        "unique_abbreviations": int(df["abbreviation"].nunique()) if "abbreviation" in df.columns else 0,
        "category_distribution": df["category"].value_counts().to_dict() if "category" in df.columns else {},
        "difficulty_distribution": df["difficulty"].value_counts().to_dict() if "difficulty" in df.columns else {},
        "verified_examples_count": verified_count,
        "review_required_examples_count": review_count,
        "duplicate_sentences_count": exact_dup_sentences,
        "normalized_duplicate_sentences_count": norm_dup_sentences,
        "duplicate_abbreviation_context_pairs_count": dup_abbr_ctx,
        "contamination_check_results": contamination,
        "source_verification_status": {
            "all_verified_rows_have_source_and_url": missing_source_for_verified == 0,
            "missing_source_for_verified_count": missing_source_for_verified,
        },
        "validation_results": {
            "passed": len(failures) == 0,
            "checks": {
                "exactly_100_examples": check_count_100,
                "unique_ids": check_ids_unique,
                "ids_001_to_100": check_ids_range,
                "no_empty_sentences": empty_sentences == 0,
                "no_empty_abbreviations": empty_abbrs == 0,
                "no_empty_expansions": empty_expansions == 0,
                "abbreviation_in_sentence": len(missing_abbr_in_sentence) == 0,
                "required_columns_present": len(missing_cols) == 0,
                "no_duplicate_sentences": exact_dup_sentences == 0 and norm_dup_sentences == 0,
                "no_duplicate_abbreviation_context_pairs": dup_abbr_ctx == 0,
                "no_training_contamination": contamination["exact_overlap_count"] == 0 and contamination["normalized_overlap_count"] == 0,
                "review_required_isolated": review_file_matches,
                "verified_sources_present": missing_source_for_verified == 0,
            },
            "failures": failures,
        },
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return report


if __name__ == "__main__":
    result = validate_test_set()
    print(json.dumps(result, indent=2))
    if not result["validation_results"]["passed"]:
        raise SystemExit(1)
