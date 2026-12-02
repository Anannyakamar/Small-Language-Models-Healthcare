"""Reproducible dataset splitting script for Task 1 and Task 2.

Phase 5 — Dataset Splitting and Contamination Prevention.

Key guarantees:
- Fixed random seed (default 42) for reproducible 80/10/10 splits.
- Group-based splitting when source/document/article identifiers exist so
  related records never leak across train, validation, and internal test.
- Stratified fallback (or random fallback if rare classes prevent stratification)
  when group identifiers are unavailable, with explicit limitation logging.
- The 100-item Indian clinical abbreviation test set is NEVER used in training,
  validation, or internal test splits; its SHA-256 hash and count are locked
  in ``data/splits/split_manifest.json``.
- Never fabricates Task 1 or Task 2 data if cleaned datasets do not exist yet.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit, StratifiedShuffleSplit

DEFAULT_SEED = 42
TASK2_REQUIRED_COLUMNS = [
    "original_instruction",
    "simplified_english",
    "bengali_translation",
    "source_id",
    "verification_status",
]


def get_project_root() -> Path:
    """Return the configurable project root directory."""
    env_root = os.environ.get("HEALTHCARESLM_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parent.parent


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _detect_group_column(df: pd.DataFrame) -> str | None:
    """Find a source/document/article grouping column if present."""
    candidates = (
        "abstract_id",
        "document_id",
        "doc_id",
        "article_id",
        "pmid",
        "source_id",
        "group_id",
        "patient_id",
    )
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in lower_map:
            col = lower_map[cand]
            if df[col].notna().any() and df[col].nunique(dropna=True) >= 3:
                return col
    return None


def _detect_label_column(df: pd.DataFrame) -> str | None:
    """Find a target label column for optional stratification."""
    lower_map = {c.lower(): c for c in df.columns}
    for cand in ("label", "expansion", "answer", "correct_expansion"):
        if cand in lower_map:
            return lower_map[cand]
    return None


def split_dataframe_80_10_10(
    df: pd.DataFrame,
    seed: int = DEFAULT_SEED,
    group_col: str | None = None,
    stratify_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split a DataFrame into ~80% train, ~10% validation, ~10% internal test.

    Prefers group-based splitting when ``group_col`` is available. Falls back
    to stratified splitting when ``stratify_col`` has >= 2 samples per class
    across splits, or reproducible random splitting otherwise.
    """
    if len(df) < 10:
        raise ValueError(f"Need at least 10 rows to create 80/10/10 splits; got {len(df)}.")

    df = df.reset_index(drop=True).copy()
    metadata: dict[str, Any] = {
        "seed": seed,
        "grouping_strategy": "none",
        "group_column": group_col,
        "stratify_column": None,
        "limitations": [],
    }

    if group_col and group_col in df.columns:
        groups = df[group_col].fillna("MISSING_GROUP").astype(str)
        if groups.nunique() >= 3:
            gss1 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
            train_idx, temp_idx = next(gss1.split(df, groups=groups))
            train_df = df.iloc[train_idx].copy()
            temp_df = df.iloc[temp_idx].copy()

            temp_groups = groups.iloc[temp_idx]
            if temp_groups.nunique() >= 2:
                gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
                val_rel_idx, test_rel_idx = next(gss2.split(temp_df, groups=temp_groups))
                val_df = temp_df.iloc[val_rel_idx].copy()
                test_df = temp_df.iloc[test_rel_idx].copy()
                metadata["grouping_strategy"] = f"group_shuffle_split({group_col})"
                return train_df, val_df, test_df, metadata

    # Fallback: try stratified split if label column has enough samples per class
    metadata["limitations"].append(
        "No usable document/source group identifier found; sentence-level or source-level leakage remains possible."
    )
    if stratify_col and stratify_col in df.columns:
        labels = df[stratify_col].fillna("MISSING_LABEL").astype(str)
        min_class_count = int(labels.value_counts().min())
        if min_class_count >= 5:
            sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
            train_idx, temp_idx = next(sss1.split(df, labels))
            temp_labels = labels.iloc[temp_idx]
            if int(temp_labels.value_counts().min()) >= 2:
                sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
                val_rel_idx, test_rel_idx = next(sss2.split(df.iloc[temp_idx], temp_labels))
                train_df = df.iloc[train_idx].copy()
                val_df = df.iloc[temp_idx].iloc[val_rel_idx].copy()
                test_df = df.iloc[temp_idx].iloc[test_rel_idx].copy()
                metadata["grouping_strategy"] = f"stratified_shuffle_split({stratify_col})"
                metadata["stratify_column"] = stratify_col
                return train_df, val_df, test_df, metadata
        metadata["limitations"].append(
            f"Stratification skipped because rarest class in '{stratify_col}' has {min_class_count} sample(s) (<5)."
        )

    ss1 = ShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    train_idx, temp_idx = next(ss1.split(df))
    ss2 = ShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_rel_idx, test_rel_idx = next(ss2.split(df.iloc[temp_idx]))
    metadata["grouping_strategy"] = "random_shuffle_split"
    return (
        df.iloc[train_idx].copy(),
        df.iloc[temp_idx].iloc[val_rel_idx].copy(),
        df.iloc[temp_idx].iloc[test_rel_idx].copy(),
        metadata,
    )


def _record_indian_test_set_lock(project_root: Path) -> dict[str, Any]:
    """Record the locked Indian 100-item test set hash and count."""
    indian_path = (
        project_root
        / "data"
        / "annotations"
        / "indian_abbreviations"
        / "indian_abbreviation_test_100.csv"
    )
    if not indian_path.is_file():
        raise FileNotFoundError(f"Locked Indian test set not found: {indian_path}")

    df = pd.read_csv(indian_path, dtype={"id": str})
    status_counts = (
        df["verification_status"].value_counts().to_dict()
        if "verification_status" in df.columns
        else {}
    )
    return {
        "file_path": indian_path.relative_to(project_root).as_posix(),
        "record_count": int(len(df)),
        "sha256": compute_sha256(indian_path),
        "isolation_status": "LOCKED_FINAL_EVALUATION_ONLY",
        "verification_status_counts": status_counts,
        "review_required_handling": (
            "Examples marked 'Review required' are reported separately during final evaluation "
            "and must not be treated as clinician-validated ground truth."
        ),
    }


def create_task1_splits(
    project_root: Path,
    seed: int = DEFAULT_SEED,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Create Task 1 splits from ``data/processed/task1/medal_cleaned.csv`` if present."""
    cleaned_path = project_root / "data" / "processed" / "task1" / "medal_cleaned.csv"
    splits_dir = project_root / "data" / "splits" / "task1"

    if not cleaned_path.is_file():
        return {
            "task": "Task 1 — Clinical Abbreviation Resolution",
            "source_dataset": "MeDAL (data/processed/task1/medal_cleaned.csv)",
            "status": "not_created_source_missing",
            "split_files": {},
            "record_counts": {"train": 0, "validation": 0, "internal_test": 0},
            "split_percentages": {"train": 0.0, "validation": 0.0, "internal_test": 0.0},
            "random_seed": seed,
            "grouping_strategy": "pending_source_data",
            "source_identifier_used": None,
            "file_hashes": {},
            "limitations": [
                "Cleaned MeDAL file (data/processed/task1/medal_cleaned.csv) does not exist yet; "
                "no fabricated splits were created."
            ],
        }

    target_files = [
        splits_dir / "train.csv",
        splits_dir / "validation.csv",
        splits_dir / "internal_test.csv",
    ]
    if not overwrite and any(p.exists() for p in target_files):
        raise FileExistsError(
            f"Existing split files found in {splits_dir}. Pass overwrite=True only with explicit user approval."
        )

    df = pd.read_csv(cleaned_path)
    if "record_id" not in df.columns:
        df.insert(0, "record_id", [f"medal_{i:07d}" for i in range(len(df))])

    group_col = _detect_group_column(df)
    label_col = _detect_label_column(df)
    train_df, val_df, test_df, split_meta = split_dataframe_80_10_10(
        df, seed=seed, group_col=group_col, stratify_col=label_col
    )

    splits_dir.mkdir(parents=True, exist_ok=True)
    train_path = splits_dir / "train.csv"
    val_path = splits_dir / "validation.csv"
    test_path = splits_dir / "internal_test.csv"
    train_df.to_csv(train_path, index=False, encoding="utf-8")
    val_df.to_csv(val_path, index=False, encoding="utf-8")
    test_df.to_csv(test_path, index=False, encoding="utf-8")

    total = len(df)
    return {
        "task": "Task 1 — Clinical Abbreviation Resolution",
        "source_dataset": cleaned_path.relative_to(project_root).as_posix(),
        "status": "created",
        "split_files": {
            "train": train_path.relative_to(project_root).as_posix(),
            "validation": val_path.relative_to(project_root).as_posix(),
            "internal_test": test_path.relative_to(project_root).as_posix(),
        },
        "record_counts": {
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "internal_test": int(len(test_df)),
            "total": int(total),
        },
        "split_percentages": {
            "train": round(100.0 * len(train_df) / total, 2),
            "validation": round(100.0 * len(val_df) / total, 2),
            "internal_test": round(100.0 * len(test_df) / total, 2),
        },
        "random_seed": seed,
        "grouping_strategy": split_meta["grouping_strategy"],
        "source_identifier_used": group_col,
        "file_hashes": {
            "train": compute_sha256(train_path),
            "validation": compute_sha256(val_path),
            "internal_test": compute_sha256(test_path),
        },
        "limitations": split_meta["limitations"],
    }


def create_task2_splits(
    project_root: Path,
    seed: int = DEFAULT_SEED,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Create Task 2 JSONL splits only if genuine aligned English/Bengali data exists."""
    aligned_candidates = [
        project_root / "data" / "processed" / "task2" / "aligned_discharge_instructions.jsonl",
        project_root / "data" / "processed" / "task2" / "aligned_discharge_instructions.csv",
    ]
    existing_source = next((p for p in aligned_candidates if p.is_file()), None)
    if existing_source is None:
        return {
            "task": "Task 2 — Simplifying Discharge Instructions & Bengali Translation",
            "source_dataset": "None found under data/processed/task2/",
            "status": "not_created_no_aligned_data",
            "split_files": {},
            "record_counts": {"train": 0, "validation": 0, "internal_test": 0},
            "split_percentages": {"train": 0.0, "validation": 0.0, "internal_test": 0.0},
            "random_seed": seed,
            "grouping_strategy": "pending_aligned_data",
            "source_identifier_used": None,
            "file_hashes": {},
            "limitations": [
                "No genuine aligned Task 2 dataset (original instruction, simplified English, Bengali translation, "
                "source_id, verification_status) exists yet. No empty or fabricated splits were created."
            ],
        }

    if existing_source.suffix.lower() == ".jsonl":
        df = pd.read_json(existing_source, lines=True)
    else:
        df = pd.read_csv(existing_source)

    missing_cols = [c for c in TASK2_REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Task 2 dataset missing required columns: {missing_cols}")

    splits_dir = project_root / "data" / "splits" / "task2"
    target_files = [
        splits_dir / "train.jsonl",
        splits_dir / "validation.jsonl",
        splits_dir / "internal_test.jsonl",
    ]
    if not overwrite and any(p.exists() for p in target_files):
        raise FileExistsError(
            f"Existing Task 2 split files found in {splits_dir}. Pass overwrite=True only with approval."
        )

    group_col = "source_id" if df["source_id"].nunique() >= 3 else _detect_group_column(df)
    train_df, val_df, test_df, split_meta = split_dataframe_80_10_10(
        df, seed=seed, group_col=group_col
    )

    splits_dir.mkdir(parents=True, exist_ok=True)
    train_path, val_path, test_path = target_files
    train_df.to_json(train_path, orient="records", lines=True, force_ascii=False)
    val_df.to_json(val_path, orient="records", lines=True, force_ascii=False)
    test_df.to_json(test_path, orient="records", lines=True, force_ascii=False)

    total = len(df)
    return {
        "task": "Task 2 — Simplifying Discharge Instructions & Bengali Translation",
        "source_dataset": existing_source.relative_to(project_root).as_posix(),
        "status": "created",
        "split_files": {
            "train": train_path.relative_to(project_root).as_posix(),
            "validation": val_path.relative_to(project_root).as_posix(),
            "internal_test": test_path.relative_to(project_root).as_posix(),
        },
        "record_counts": {
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "internal_test": int(len(test_df)),
            "total": int(total),
        },
        "split_percentages": {
            "train": round(100.0 * len(train_df) / total, 2),
            "validation": round(100.0 * len(val_df) / total, 2),
            "internal_test": round(100.0 * len(test_df) / total, 2),
        },
        "random_seed": seed,
        "grouping_strategy": split_meta["grouping_strategy"],
        "source_identifier_used": group_col,
        "file_hashes": {
            "train": compute_sha256(train_path),
            "validation": compute_sha256(val_path),
            "internal_test": compute_sha256(test_path),
        },
        "limitations": split_meta["limitations"],
    }


def run_split_pipeline(
    project_root: Path | None = None,
    seed: int = DEFAULT_SEED,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generate Task 1/Task 2 splits (when available) and write ``split_manifest.json``."""
    root = project_root or get_project_root()
    indian_lock = _record_indian_test_set_lock(root)
    task1_info = create_task1_splits(root, seed=seed, overwrite=overwrite)
    task2_info = create_task2_splits(root, seed=seed, overwrite=overwrite)

    manifest = {
        "manifest_version": "1.0",
        "creation_date_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": seed,
        "indian_test_set_lock": indian_lock,
        "task1": task1_info,
        "task2": task2_info,
    }

    manifest_path = root / "data" / "splits" / "split_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    return manifest


if __name__ == "__main__":
    output = run_split_pipeline()
    print(json.dumps(output, indent=2))
