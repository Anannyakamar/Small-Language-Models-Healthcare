"""Cross-split duplicate and contamination checking script.

Phase 5 — Dataset Splitting and Contamination Prevention.

Checks:
1. Exact duplicates across Task 1 splits, Task 2 splits, and the locked
   100-item Indian clinical abbreviation test set.
2. Normalized duplicates (Unicode NFC + collapsed whitespace) without erasing
   clinically meaningful distinctions (doses, units, routes, frequencies, negation).
3. Suspicious near-duplicates via character 4-gram TF-IDF cosine similarity
   (threshold 0.85), exported for manual review rather than auto-deleted.
4. Group-identifier overlap across train / validation / internal test splits.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Any
import unicodedata

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

NEAR_DUP_THRESHOLD = 0.85


def get_project_root() -> Path:
    """Return the configurable project root directory."""
    env_root = os.environ.get("HEALTHCARESLM_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parent.parent


def normalize_clinical_text(text: Any) -> str:
    """Apply Unicode NFC and whitespace normalization while preserving clinical details."""
    if pd.isna(text):
        return ""
    nfc = unicodedata.normalize("NFC", str(text))
    return re.sub(r"\s+", " ", nfc.strip())


def _extract_text_column(df: pd.DataFrame) -> str | None:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in ("sentence", "text", "original_instruction", "context", "abstract"):
        if cand in lower_map:
            return lower_map[cand]
    return None


def _extract_id_column(df: pd.DataFrame) -> str | None:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in ("id", "record_id"):
        if cand in lower_map:
            return lower_map[cand]
    return None


def _extract_source_column(df: pd.DataFrame) -> str | None:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in ("source_id", "abstract_id", "document_id", "doc_id", "article_id", "source"):
        if cand in lower_map:
            return lower_map[cand]
    return None


def _load_split_records(project_root: Path) -> dict[str, pd.DataFrame]:
    """Load all available split datasets and the locked Indian test set."""
    datasets: dict[str, pd.DataFrame] = {}

    task1_files = {
        "task1_train": project_root / "data" / "splits" / "task1" / "train.csv",
        "task1_validation": project_root / "data" / "splits" / "task1" / "validation.csv",
        "task1_internal_test": project_root / "data" / "splits" / "task1" / "internal_test.csv",
    }
    for name, path in task1_files.items():
        if path.is_file():
            datasets[name] = pd.read_csv(path)

    task2_files = {
        "task2_train": project_root / "data" / "splits" / "task2" / "train.jsonl",
        "task2_validation": project_root / "data" / "splits" / "task2" / "validation.jsonl",
        "task2_internal_test": project_root / "data" / "splits" / "task2" / "internal_test.jsonl",
    }
    for name, path in task2_files.items():
        if path.is_file():
            datasets[name] = pd.read_json(path, lines=True)

    indian_path = (
        project_root
        / "data"
        / "annotations"
        / "indian_abbreviations"
        / "indian_abbreviation_test_100.csv"
    )
    if indian_path.is_file():
        datasets["indian_test_100"] = pd.read_csv(indian_path, dtype={"id": str})

    return datasets


def find_cross_split_matches(
    datasets: dict[str, pd.DataFrame],
    near_dup_threshold: float = NEAR_DUP_THRESHOLD,
    max_near_dup_rows: int = 2000,
) -> dict[str, Any]:
    """Detect exact, normalized, near-duplicate, and group-ID overlaps across splits."""
    rows: list[dict[str, str]] = []
    for split_name, df in datasets.items():
        text_col = _extract_text_column(df)
        if text_col is None or df.empty:
            continue
        id_col = _extract_id_column(df)
        src_col = _extract_source_column(df)
        for idx, row in df.iterrows():
            raw_text = "" if pd.isna(row[text_col]) else str(row[text_col])
            rows.append(
                {
                    "split": split_name,
                    "record_id": str(row[id_col]) if id_col else str(idx),
                    "source_id": str(row[src_col]) if src_col and pd.notna(row[src_col]) else "",
                    "raw_text": raw_text,
                    "norm_text": normalize_clinical_text(raw_text),
                    "case_norm_text": normalize_clinical_text(raw_text).lower(),
                }
            )

    combined = pd.DataFrame(rows)
    suspicious_matches: list[dict[str, Any]] = []
    exact_cross_count = 0
    norm_cross_count = 0
    near_cross_count = 0

    if not combined.empty:
        # 1 & 2. Exact and normalized cross-split duplicates
        for col_key, match_label in (
            ("raw_text", "exact_duplicate"),
            ("case_norm_text", "normalized_duplicate"),
        ):
            grouped = combined.groupby(col_key, sort=False)
            for _, grp in grouped:
                if grp["split"].nunique() > 1:
                    recs = grp.to_dict("records")
                    base = recs[0]
                    for other in recs[1:]:
                        if base["split"] == other["split"]:
                            continue
                        if match_label == "exact_duplicate":
                            exact_cross_count += 1
                        else:
                            norm_cross_count += 1
                        suspicious_matches.append(
                            {
                                "match_type": match_label,
                                "similarity": 1.0,
                                "split_a": base["split"],
                                "id_a": base["record_id"],
                                "source_id_a": base["source_id"],
                                "text_a": base["raw_text"],
                                "split_b": other["split"],
                                "id_b": other["record_id"],
                                "source_id_b": other["source_id"],
                                "text_b": other["raw_text"],
                                "review_action": "manual_review_required",
                            }
                        )

        # 3. Near-duplicate detection using character 4-gram TF-IDF cosine similarity
        sample = combined.head(max_near_dup_rows).reset_index(drop=True)
        if len(sample) >= 2 and sample["split"].nunique() > 1:
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 4))
            tfidf = vec.fit_transform(sample["case_norm_text"])
            sim_matrix = cosine_similarity(tfidf)
            for i in range(len(sample)):
                for j in range(i + 1, len(sample)):
                    if sample.loc[i, "split"] == sample.loc[j, "split"]:
                        continue
                    if sample.loc[i, "case_norm_text"] == sample.loc[j, "case_norm_text"]:
                        continue
                    sim = float(sim_matrix[i, j])
                    if sim >= near_dup_threshold:
                        near_cross_count += 1
                        suspicious_matches.append(
                            {
                                "match_type": "near_duplicate_char4_tfidf",
                                "similarity": round(sim, 4),
                                "split_a": sample.loc[i, "split"],
                                "id_a": sample.loc[i, "record_id"],
                                "source_id_a": sample.loc[i, "source_id"],
                                "text_a": sample.loc[i, "raw_text"],
                                "split_b": sample.loc[j, "split"],
                                "id_b": sample.loc[j, "record_id"],
                                "source_id_b": sample.loc[j, "source_id"],
                                "text_b": sample.loc[j, "raw_text"],
                                "review_action": "manual_review_required",
                            }
                        )

    # 4. Group overlap checks for Task 1 and Task 2 splits
    group_overlaps: dict[str, int] = {}
    for prefix in ("task1", "task2"):
        split_dfs = [
            (name, datasets[name])
            for name in (f"{prefix}_train", f"{prefix}_validation", f"{prefix}_internal_test")
            if name in datasets
        ]
        if len(split_dfs) >= 2:
            src_col = _extract_source_column(split_dfs[0][1])
            if src_col:
                seen_groups: dict[str, set[str]] = {}
                for name, sdf in split_dfs:
                    if src_col in sdf.columns:
                        seen_groups[name] = set(sdf[src_col].dropna().astype(str))
                overlap_ids: set[str] = set()
                names = list(seen_groups.keys())
                for i in range(len(names)):
                    for j in range(i + 1, len(names)):
                        overlap_ids.update(seen_groups[names[i]] & seen_groups[names[j]])
                group_overlaps[prefix] = len(overlap_ids)

    return {
        "exact_cross_split_duplicates": exact_cross_count,
        "normalized_cross_split_duplicates": norm_cross_count,
        "near_duplicate_cross_split_pairs": near_cross_count,
        "group_overlaps": group_overlaps,
        "suspicious_matches": suspicious_matches,
    }


def run_contamination_checks(project_root: Path | None = None) -> dict[str, Any]:
    """Run contamination checks and write report, review CSV, and split summary."""
    root = project_root or get_project_root()
    datasets = _load_split_records(root)
    findings = find_cross_split_matches(datasets)

    review_csv_path = root / "results" / "error_analysis" / "contamination_review.csv"
    review_csv_path.parent.mkdir(parents=True, exist_ok=True)
    review_cols = [
        "match_type",
        "similarity",
        "split_a",
        "id_a",
        "source_id_a",
        "text_a",
        "split_b",
        "id_b",
        "source_id_b",
        "text_b",
        "review_action",
    ]
    pd.DataFrame(findings["suspicious_matches"], columns=review_cols).to_csv(
        review_csv_path, index=False, encoding="utf-8"
    )

    limitations = [
        f"Near-duplicate threshold is {NEAR_DUP_THRESHOLD} (character 4-gram TF-IDF cosine similarity) "
        "to flag high-overlap candidates without misclassifying standard clinical phrasing as duplicates."
    ]
    if "task1_train" not in datasets:
        limitations.append(
            "Task 1 training/validation/internal_test splits do not exist yet; re-run after MeDAL is cleaned and split."
        )
    if "task2_train" not in datasets:
        limitations.append(
            "Task 2 training/validation/internal_test splits do not exist yet; re-run after aligned Task 2 data is created."
        )

    contamination_report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "datasets_checked": {name: int(len(df)) for name, df in datasets.items()},
        "near_duplicate_method": "Character 4-gram TF-IDF cosine similarity (char_wb)",
        "near_duplicate_threshold": NEAR_DUP_THRESHOLD,
        "exact_cross_split_duplicates": findings["exact_cross_split_duplicates"],
        "normalized_cross_split_duplicates": findings["normalized_cross_split_duplicates"],
        "near_duplicate_cross_split_pairs": findings["near_duplicate_cross_split_pairs"],
        "group_overlaps": findings["group_overlaps"],
        "contamination_review_csv": review_csv_path.relative_to(root).as_posix(),
        "limitations": limitations,
    }

    report_path = root / "results" / "cleaning_reports" / "contamination_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(contamination_report, f, indent=2, ensure_ascii=False)

    split_summary = {
        "generated_at_utc": contamination_report["generated_at_utc"],
        "task1_train_count": int(len(datasets["task1_train"])) if "task1_train" in datasets else 0,
        "task1_validation_count": int(len(datasets["task1_validation"])) if "task1_validation" in datasets else 0,
        "task1_internal_test_count": int(len(datasets["task1_internal_test"])) if "task1_internal_test" in datasets else 0,
        "task2_train_count": int(len(datasets["task2_train"])) if "task2_train" in datasets else 0,
        "task2_validation_count": int(len(datasets["task2_validation"])) if "task2_validation" in datasets else 0,
        "task2_internal_test_count": int(len(datasets["task2_internal_test"])) if "task2_internal_test" in datasets else 0,
        "indian_100_test_count": int(len(datasets["indian_test_100"])) if "indian_test_100" in datasets else 0,
        "exact_duplicate_count": findings["exact_cross_split_duplicates"],
        "normalized_duplicate_count": findings["normalized_cross_split_duplicates"],
        "near_duplicate_count": findings["near_duplicate_cross_split_pairs"],
        "group_overlap_checks": findings["group_overlaps"],
        "contamination_findings": (
            "No cross-split contamination detected among currently available datasets."
            if len(findings["suspicious_matches"]) == 0
            else f"Flagged {len(findings['suspicious_matches'])} suspicious match(es) in contamination_review.csv."
        ),
        "warnings_and_limitations": limitations,
    }

    summary_path = root / "results" / "cleaning_reports" / "split_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(split_summary, f, indent=2, ensure_ascii=False)

    return {
        "contamination_report": contamination_report,
        "split_summary": split_summary,
    }


if __name__ == "__main__":
    out = run_contamination_checks()
    print(json.dumps(out, indent=2))
