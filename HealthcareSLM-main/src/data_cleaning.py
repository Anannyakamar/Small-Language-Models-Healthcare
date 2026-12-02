"""Reusable data inspection, cleaning, duplicate detection, and manifest utilities.

Phase 3 — Data Cleaning and Validation.

Safety guarantees:
- Original raw files under ``data/raw/`` are NEVER modified, renamed, or deleted.
- Invalid or ambiguous records are NEVER silently discarded; they are flagged
  and exported to separate review files.
- Near-duplicates are reported separately and NEVER automatically removed.
- All paths are configurable via arguments or the ``HEALTHCARESLM_ROOT`` env var.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any, Iterable

import pandas as pd

CLEANING_SCRIPT_VERSION = "0.1.0-phase3"


def get_project_root() -> Path:
    """Return the configurable project root directory."""
    env_root = os.environ.get("HEALTHCARESLM_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parent.parent


def get_data_dir(project_root: Path | None = None) -> Path:
    """Return the configurable ``data/`` directory path."""
    root = project_root or get_project_root()
    return root / "data"


def get_reports_dir(project_root: Path | None = None) -> Path:
    """Return the configurable ``results/cleaning_reports/`` directory path."""
    root = project_root or get_project_root()
    return root / "results" / "cleaning_reports"


# ---------------------------------------------------------------------------
# File reading helpers (read-only)
# ---------------------------------------------------------------------------

def read_csv_file(file_path: Path, **kwargs: Any) -> pd.DataFrame:
    """Read a CSV file into a pandas DataFrame with clear error handling.

    Args:
        file_path: Path to the CSV file.
        **kwargs: Optional keyword arguments forwarded to ``pandas.read_csv``.

    Returns:
        Loaded DataFrame.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
        ValueError: If the CSV file is empty or cannot be parsed.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")
    try:
        return pd.read_csv(path, **kwargs)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"CSV file is empty: {path}") from exc
    except Exception as exc:
        raise ValueError(f"Failed to read CSV file {path}: {exc}") from exc


def read_json_file(file_path: Path) -> Any:
    """Read a standard JSON file safely.

    Args:
        file_path: Path to the JSON file.

    Returns:
        Parsed JSON object (dict or list).
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"JSON file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc


def read_jsonl_file(file_path: Path) -> pd.DataFrame:
    """Read a JSON Lines (``.jsonl``) file into a pandas DataFrame.

    Args:
        file_path: Path to the JSONL file.

    Returns:
        DataFrame with one row per JSON line.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"JSONL file not found: {path}")

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_num} of {path}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object on line {line_num} of {path}")
            records.append(obj)
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Validation, missing values, and whitespace checks
# ---------------------------------------------------------------------------

def check_required_columns(df: pd.DataFrame, required_columns: Iterable[str]) -> list[str]:
    """Return a list of any required columns missing from ``df``."""
    existing = set(df.columns)
    return [col for col in required_columns if col not in existing]


def detect_missing_values(df: pd.DataFrame) -> dict[str, int]:
    """Count missing (NaN/None) or whitespace-only string values per column."""
    missing_counts: dict[str, int] = {}
    for col in df.columns:
        null_mask = df[col].isna()
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            blank_mask = df[col].fillna("").astype(str).str.strip().eq("")
            missing_counts[col] = int((null_mask | blank_mask).sum())
        else:
            missing_counts[col] = int(null_mask.sum())
    return missing_counts


def detect_empty_records(df: pd.DataFrame, columns: Iterable[str] | None = None) -> pd.Series:
    """Return a boolean mask where all checked columns are null or blank."""
    cols = list(columns) if columns is not None else list(df.columns)
    if not cols or df.empty:
        return pd.Series(False, index=df.index, dtype=bool)

    empty_mask = pd.Series(True, index=df.index, dtype=bool)
    for col in cols:
        is_blank = df[col].isna() | df[col].astype(str).str.strip().eq("")
        empty_mask = empty_mask & is_blank
    return empty_mask


def strip_string_whitespace(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with leading/trailing whitespace stripped from string columns."""
    cleaned = df.copy()
    for col in cleaned.columns:
        if cleaned[col].dtype == object or pd.api.types.is_string_dtype(cleaned[col]):
            cleaned[col] = cleaned[col].apply(
                lambda val: val.strip() if isinstance(val, str) else val
            )
    return cleaned


# ---------------------------------------------------------------------------
# Duplicate detection
# ---------------------------------------------------------------------------

def _normalize_whitespace(value: Any) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value).strip())


def detect_exact_duplicates(df: pd.DataFrame, subset: list[str] | None = None) -> pd.Series:
    """Return a boolean mask marking exact duplicate rows (excluding first occurrence)."""
    if df.empty:
        return pd.Series(False, index=df.index, dtype=bool)
    return df.duplicated(subset=subset, keep="first")


def detect_normalized_duplicates(
    df: pd.DataFrame,
    columns: list[str],
    lowercase: bool = True,
) -> pd.Series:
    """Return a boolean mask of duplicates after whitespace (and optional case) normalization."""
    if df.empty or not columns:
        return pd.Series(False, index=df.index, dtype=bool)

    norm_df = pd.DataFrame(index=df.index)
    for col in columns:
        series = df[col].apply(_normalize_whitespace)
        if lowercase:
            series = series.str.lower()
        norm_df[col] = series
    return norm_df.duplicated(keep="first")


def detect_near_duplicates(
    df: pd.DataFrame,
    text_column: str,
    similarity_threshold: float = 0.85,
    max_rows: int = 2000,
) -> list[dict[str, Any]]:
    """Identify candidate near-duplicate pairs using token Jaccard similarity.

    Near-duplicates are NEVER automatically removed; this function returns a
    list of candidate pairs for optional manual inspection.
    """
    if df.empty or text_column not in df.columns:
        return []

    sample_df = df.head(max_rows)
    token_sets: list[tuple[Any, set[str]]] = []
    for idx, raw_val in sample_df[text_column].items():
        norm = _normalize_whitespace(raw_val).lower()
        tokens = set(re.findall(r"\w+", norm))
        if tokens:
            token_sets.append((idx, tokens))

    pairs: list[dict[str, Any]] = []
    for i in range(len(token_sets)):
        idx_a, set_a = token_sets[i]
        for j in range(i + 1, len(token_sets)):
            idx_b, set_b = token_sets[j]
            if set_a == set_b:
                continue  # Exact normalized match handled separately
            union_len = len(set_a | set_b)
            if union_len == 0:
                continue
            sim = len(set_a & set_b) / union_len
            if sim >= similarity_threshold:
                pairs.append(
                    {
                        "index_a": int(idx_a) if isinstance(idx_a, (int,)) else str(idx_a),
                        "index_b": int(idx_b) if isinstance(idx_b, (int,)) else str(idx_b),
                        "jaccard_similarity": round(sim, 4),
                    }
                )
    return pairs


# ---------------------------------------------------------------------------
# Reporting, exporting, and manifest versioning
# ---------------------------------------------------------------------------

def build_cleaning_report(
    dataset_name: str,
    source_location: str,
    original_count: int,
    valid_count: int,
    invalid_count: int,
    missing_values: dict[str, int],
    exact_duplicates: int,
    whitespace_normalized_duplicates: int,
    case_normalized_duplicates: int,
    near_duplicate_pairs_count: int,
    flagged_for_review_count: int,
    cleaning_operations: list[str],
    output_files: list[str],
    warnings: list[str],
    status: str = "completed",
) -> dict[str, Any]:
    """Construct a structured cleaning audit report dictionary."""
    return {
        "dataset_name": dataset_name,
        "status": status,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_location": source_location,
        "original_record_count": original_count,
        "valid_record_count": valid_count,
        "invalid_record_count": invalid_count,
        "missing_value_counts": missing_values,
        "exact_duplicate_count": exact_duplicates,
        "whitespace_normalized_duplicate_count": whitespace_normalized_duplicates,
        "case_normalized_duplicate_count": case_normalized_duplicates,
        "near_duplicate_pairs_count": near_duplicate_pairs_count,
        "records_flagged_for_review": flagged_for_review_count,
        "cleaning_operations_performed": cleaning_operations,
        "output_files": output_files,
        "warnings_and_limitations": warnings,
    }


def save_cleaning_report(report: dict[str, Any], output_path: Path) -> Path:
    """Save a cleaning audit report as formatted JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return path


def export_dataframe_csv(df: pd.DataFrame, output_path: Path) -> Path:
    """Export a DataFrame to CSV without modifying any raw source files."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def get_git_commit_hash(project_root: Path | None = None) -> str:
    """Return the current Git commit hash, or 'unknown' if unavailable."""
    root = project_root or get_project_root()
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


def build_dataset_manifest(
    project_root: Path | None = None,
    output_files: list[Path] | None = None,
) -> dict[str, Any]:
    """Create a reproducibility manifest for raw inputs and processed outputs."""
    root = project_root or get_project_root()
    raw_dir = root / "data" / "raw"

    raw_files_info: list[dict[str, Any]] = []
    if raw_dir.exists():
        for file_path in sorted(p for p in raw_dir.rglob("*") if p.is_file()):
            raw_files_info.append(
                {
                    "file_name": file_path.name,
                    "relative_path": file_path.relative_to(root).as_posix(),
                    "file_size_bytes": file_path.stat().st_size,
                    "sha256": compute_sha256(file_path),
                }
            )

    processed_outputs_info: list[dict[str, Any]] = []
    for out_path in output_files or []:
        p = Path(out_path)
        if p.is_file():
            try:
                rel = p.relative_to(root).as_posix()
            except ValueError:
                rel = str(p)
            processed_outputs_info.append(
                {
                    "file_name": p.name,
                    "relative_path": rel,
                    "file_size_bytes": p.stat().st_size,
                    "sha256": compute_sha256(p),
                }
            )

    return {
        "manifest_version": "1.0",
        "processing_date_utc": datetime.now(timezone.utc).isoformat(),
        "cleaning_script_version": CLEANING_SCRIPT_VERSION,
        "git_commit": get_git_commit_hash(root),
        "raw_files": raw_files_info,
        "processed_outputs": processed_outputs_info,
    }


def save_dataset_manifest(manifest: dict[str, Any], output_path: Path) -> Path:
    """Write ``dataset_manifest.json`` to disk."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return path


# ---------------------------------------------------------------------------
# Dataset-specific inspection & cleaning pipelines
# ---------------------------------------------------------------------------

def _map_medal_columns(columns: Iterable[str]) -> dict[str, str]:
    """Map actual MeDAL column names to canonical roles without guessing values."""
    lower_to_actual = {c.lower(): c for c in columns}
    mapping: dict[str, str] = {}

    for candidate in ("text", "sentence", "abstract", "context"):
        if candidate in lower_to_actual:
            mapping["sentence"] = lower_to_actual[candidate]
            break
    for candidate in ("location", "abbr_location", "abbreviation", "abbr", "target"):
        if candidate in lower_to_actual:
            mapping["abbreviation_or_location"] = lower_to_actual[candidate]
            break
    for candidate in ("label", "expansion", "answer"):
        if candidate in lower_to_actual:
            mapping["label"] = lower_to_actual[candidate]
            break
    for candidate in ("candidates", "expansions", "options"):
        if candidate in lower_to_actual:
            mapping["candidates"] = lower_to_actual[candidate]
            break
    return mapping


def clean_medal_dataset(
    raw_medal_dir: Path,
    output_dir: Path,
    report_path: Path,
) -> dict[str, Any]:
    """Inspect and clean MeDAL CSV files for Task 1, flagging questionable rows."""
    csv_files = sorted(raw_medal_dir.rglob("*.csv")) if raw_medal_dir.exists() else []
    if not csv_files:
        report = build_cleaning_report(
            dataset_name="MeDAL",
            source_location=str(raw_medal_dir),
            original_count=0,
            valid_count=0,
            invalid_count=0,
            missing_values={},
            exact_duplicates=0,
            whitespace_normalized_duplicates=0,
            case_normalized_duplicates=0,
            near_duplicate_pairs_count=0,
            flagged_for_review_count=0,
            cleaning_operations=["Inspected raw directory; no CSV files found."],
            output_files=[],
            warnings=[
                "No MeDAL CSV files found under data/raw/meDAL/. Download MeDAL before cleaning."
            ],
            status="not_downloaded",
        )
        save_cleaning_report(report, report_path)
        return report

    frames = [read_csv_file(p) for p in csv_files]
    raw_df = pd.concat(frames, ignore_index=True)
    original_count = len(raw_df)

    col_map = _map_medal_columns(raw_df.columns)
    warnings: list[str] = []
    if "sentence" not in col_map or "label" not in col_map:
        warnings.append(
            f"Expected sentence/label columns not found in schema {list(raw_df.columns)}."
        )

    cleaned_df = strip_string_whitespace(raw_df)
    missing_counts = detect_missing_values(cleaned_df)

    # Flag invalid/questionable rows instead of silently discarding them
    review_reasons = pd.Series("", index=cleaned_df.index, dtype=object)

    def _add_reason(mask: pd.Series, reason: str) -> None:
        nonlocal review_reasons
        review_reasons = review_reasons.where(
            ~mask,
            review_reasons.apply(lambda s: f"{s}; {reason}".lstrip("; ")),
        )

    empty_mask = detect_empty_records(cleaned_df)
    _add_reason(empty_mask, "empty_record")

    for role in ("sentence", "abbreviation_or_location", "label", "candidates"):
        if role in col_map:
            col = col_map[role]
            blank = cleaned_df[col].isna() | cleaned_df[col].astype(str).str.strip().eq("")
            _add_reason(blank, f"missing_{role}")

    exact_dup_mask = detect_exact_duplicates(cleaned_df)
    ws_dup_mask = detect_normalized_duplicates(
        cleaned_df, list(cleaned_df.columns), lowercase=False
    )
    case_dup_mask = detect_normalized_duplicates(
        cleaned_df, list(cleaned_df.columns), lowercase=True
    )
    _add_reason(exact_dup_mask, "exact_duplicate")

    near_pairs: list[dict[str, Any]] = []
    if "sentence" in col_map:
        near_pairs = detect_near_duplicates(cleaned_df, col_map["sentence"])

    flagged_mask = review_reasons.ne("")
    review_df = cleaned_df[flagged_mask].copy()
    review_df["review_reason"] = review_reasons[flagged_mask]
    valid_df = cleaned_df[~flagged_mask].copy()

    cleaned_out = output_dir / "medal_cleaned.csv"
    review_out = output_dir / "medal_review_required.csv"
    export_dataframe_csv(valid_df, cleaned_out)
    export_dataframe_csv(review_df, review_out)

    report = build_cleaning_report(
        dataset_name="MeDAL",
        source_location=str(raw_medal_dir),
        original_count=original_count,
        valid_count=len(valid_df),
        invalid_count=len(review_df),
        missing_values=missing_counts,
        exact_duplicates=int(exact_dup_mask.sum()),
        whitespace_normalized_duplicates=int(ws_dup_mask.sum()),
        case_normalized_duplicates=int(case_dup_mask.sum()),
        near_duplicate_pairs_count=len(near_pairs),
        flagged_for_review_count=len(review_df),
        cleaning_operations=[
            f"Loaded {len(csv_files)} CSV file(s) with mapped schema: {col_map}",
            "Stripped leading/trailing whitespace on string columns",
            "Flagged empty records, missing required fields, and exact duplicates to review file",
        ],
        output_files=[str(cleaned_out), str(review_out)],
        warnings=warnings,
        status="completed",
    )
    save_cleaning_report(report, report_path)
    return report


def inspect_mtsamples_dataset(
    raw_mtsamples_dir: Path,
    output_dir: Path,
    report_path: Path,
) -> dict[str, Any]:
    """Inspect MTSamples without mislabeling general transcriptions as discharge instructions."""
    csv_files = sorted(raw_mtsamples_dir.rglob("*.csv")) if raw_mtsamples_dir.exists() else []
    if not csv_files:
        report = build_cleaning_report(
            dataset_name="MTSamples",
            source_location=str(raw_mtsamples_dir),
            original_count=0,
            valid_count=0,
            invalid_count=0,
            missing_values={},
            exact_duplicates=0,
            whitespace_normalized_duplicates=0,
            case_normalized_duplicates=0,
            near_duplicate_pairs_count=0,
            flagged_for_review_count=0,
            cleaning_operations=["Inspected raw directory; no CSV files found."],
            output_files=[],
            warnings=[
                "No MTSamples CSV files found under data/raw/MTSamples/. Manual download required."
            ],
            status="not_downloaded",
        )
        save_cleaning_report(report, report_path)
        return report

    frames = [read_csv_file(p) for p in csv_files]
    df = strip_string_whitespace(pd.concat(frames, ignore_index=True))
    missing_counts = detect_missing_values(df)
    exact_dups = int(detect_exact_duplicates(df).sum())
    ws_dups = int(detect_normalized_duplicates(df, list(df.columns), lowercase=False).sum())
    case_dups = int(detect_normalized_duplicates(df, list(df.columns), lowercase=True).sum())

    # Look conservatively for records mentioning discharge/patient/follow-up instructions
    text_cols = [c for c in df.columns if "transcription" in c.lower() or "text" in c.lower()]
    specialty_cols = [c for c in df.columns if "specialty" in c.lower() or "category" in c.lower()]

    candidate_mask = pd.Series(False, index=df.index, dtype=bool)
    pattern = r"\b(discharge\s+instructions?|patient\s+instructions?|follow[- ]?up\s+instructions?)\b"
    for col in text_cols:
        candidate_mask = candidate_mask | df[col].fillna("").astype(str).str.contains(
            pattern, case=False, regex=True
        )

    output_files: list[str] = []
    warnings: list[str] = []
    candidate_df = df[candidate_mask].copy()
    if not candidate_df.empty:
        out_path = output_dir / "mtsamples_candidate_discharge_sources.csv"
        export_dataframe_csv(candidate_df, out_path)
        output_files.append(str(out_path))
    else:
        warnings.append("No candidate discharge-instruction records matched keyword filter.")

    if specialty_cols:
        warnings.append(
            f"Categories observed in {specialty_cols[0]}: "
            f"{df[specialty_cols[0]].dropna().value_counts().head(15).to_dict()}"
        )

    report = build_cleaning_report(
        dataset_name="MTSamples",
        source_location=str(raw_mtsamples_dir),
        original_count=len(df),
        valid_count=len(candidate_df),
        invalid_count=0,
        missing_values=missing_counts,
        exact_duplicates=exact_dups,
        whitespace_normalized_duplicates=ws_dups,
        case_normalized_duplicates=case_dups,
        near_duplicate_pairs_count=0,
        flagged_for_review_count=len(candidate_df),
        cleaning_operations=[
            f"Inspected {len(csv_files)} CSV file(s) with columns {list(df.columns)}",
            "Identified candidate records containing discharge/patient/follow-up instructions for manual curation",
        ],
        output_files=output_files,
        warnings=warnings,
        status="completed",
    )
    save_cleaning_report(report, report_path)
    return report


def inspect_medmcqa_dataset(
    raw_medmcqa_dir: Path,
    report_path: Path,
) -> dict[str, Any]:
    """Inspect MedMCQA files for integrity, missing fields, and duplicates."""
    data_files = (
        sorted(
            p
            for p in raw_medmcqa_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in {".csv", ".json", ".jsonl"}
        )
        if raw_medmcqa_dir.exists()
        else []
    )
    if not data_files:
        report = build_cleaning_report(
            dataset_name="MedMCQA",
            source_location=str(raw_medmcqa_dir),
            original_count=0,
            valid_count=0,
            invalid_count=0,
            missing_values={},
            exact_duplicates=0,
            whitespace_normalized_duplicates=0,
            case_normalized_duplicates=0,
            near_duplicate_pairs_count=0,
            flagged_for_review_count=0,
            cleaning_operations=["Inspected raw directory; no CSV/JSON/JSONL files found."],
            output_files=[],
            warnings=[
                "No MedMCQA data files found under data/raw/MedMCQA/. Download MedMCQA first."
            ],
            status="not_downloaded",
        )
        save_cleaning_report(report, report_path)
        return report

    frames: list[pd.DataFrame] = []
    for p in data_files:
        suffix = p.suffix.lower()
        if suffix == ".csv":
            frames.append(read_csv_file(p))
        elif suffix == ".jsonl":
            frames.append(read_jsonl_file(p))
        elif suffix == ".json":
            loaded = read_json_file(p)
            frames.append(pd.DataFrame(loaded if isinstance(loaded, list) else [loaded]))

    df = strip_string_whitespace(pd.concat(frames, ignore_index=True))
    missing_counts = detect_missing_values(df)
    exact_dups = int(detect_exact_duplicates(df).sum())
    ws_dups = int(detect_normalized_duplicates(df, list(df.columns), lowercase=False).sum())
    case_dups = int(detect_normalized_duplicates(df, list(df.columns), lowercase=True).sum())

    report = build_cleaning_report(
        dataset_name="MedMCQA",
        source_location=str(raw_medmcqa_dir),
        original_count=len(df),
        valid_count=len(df) - exact_dups,
        invalid_count=0,
        missing_values=missing_counts,
        exact_duplicates=exact_dups,
        whitespace_normalized_duplicates=ws_dups,
        case_normalized_duplicates=case_dups,
        near_duplicate_pairs_count=0,
        flagged_for_review_count=0,
        cleaning_operations=[
            f"Inspected {len(data_files)} file(s) with columns {list(df.columns)}"
        ],
        output_files=[],
        warnings=[
            "Supporting medical terminology dataset only; not a replacement for MeDAL or discharge rewriting."
        ],
        status="completed",
    )
    save_cleaning_report(report, report_path)
    return report


def inspect_references_directory(
    raw_references_dir: Path,
    report_path: Path,
) -> dict[str, Any]:
    """Inspect medical reference files under ``data/raw/References/`` without modifying them."""
    ref_files = (
        sorted(p for p in raw_references_dir.rglob("*") if p.is_file())
        if raw_references_dir.exists()
        else []
    )
    if not ref_files:
        report = build_cleaning_report(
            dataset_name="Medical References (ICD10, RxNorm, WHO, ICMR, MoHFW)",
            source_location=str(raw_references_dir),
            original_count=0,
            valid_count=0,
            invalid_count=0,
            missing_values={},
            exact_duplicates=0,
            whitespace_normalized_duplicates=0,
            case_normalized_duplicates=0,
            near_duplicate_pairs_count=0,
            flagged_for_review_count=0,
            cleaning_operations=["Inspected References subdirectories; no files found."],
            output_files=[],
            warnings=[
                "No reference documents found under data/raw/References/. Manual downloads pending."
            ],
            status="not_downloaded",
        )
        save_cleaning_report(report, report_path)
        return report

    readable_count = 0
    unreadable_files: list[str] = []
    for p in ref_files:
        try:
            with p.open("rb") as f:
                f.read(64)
            readable_count += 1
        except OSError:
            unreadable_files.append(str(p))

    warnings = [
        f"Unreadable files: {unreadable_files}"
    ] if unreadable_files else []

    report = build_cleaning_report(
        dataset_name="Medical References (ICD10, RxNorm, WHO, ICMR, MoHFW)",
        source_location=str(raw_references_dir),
        original_count=len(ref_files),
        valid_count=readable_count,
        invalid_count=len(unreadable_files),
        missing_values={},
        exact_duplicates=0,
        whitespace_normalized_duplicates=0,
        case_normalized_duplicates=0,
        near_duplicate_pairs_count=0,
        flagged_for_review_count=len(unreadable_files),
        cleaning_operations=[f"Verified readability of {len(ref_files)} reference file(s)."],
        output_files=[],
        warnings=warnings,
        status="completed",
    )
    save_cleaning_report(report, report_path)
    return report


def run_phase3_inspection_and_cleaning(project_root: Path | None = None) -> dict[str, Any]:
    """Run all Phase 3 inspections, cleaning pipelines, audit reports, and manifest."""
    root = project_root or get_project_root()
    data_dir = get_data_dir(root)
    reports_dir = get_reports_dir(root)

    medal_report = clean_medal_dataset(
        raw_medal_dir=data_dir / "raw" / "meDAL",
        output_dir=data_dir / "processed" / "task1",
        report_path=reports_dir / "medal_cleaning_report.json",
    )
    mtsamples_report = inspect_mtsamples_dataset(
        raw_mtsamples_dir=data_dir / "raw" / "MTSamples",
        output_dir=data_dir / "processed" / "task2",
        report_path=reports_dir / "mtsamples_inspection_report.json",
    )
    medmcqa_report = inspect_medmcqa_dataset(
        raw_medmcqa_dir=data_dir / "raw" / "MedMCQA",
        report_path=reports_dir / "medmcqa_inspection_report.json",
    )
    references_report = inspect_references_directory(
        raw_references_dir=data_dir / "raw" / "References",
        report_path=reports_dir / "references_inspection_report.json",
    )

    output_paths = [
        Path(p)
        for rep in (medal_report, mtsamples_report, medmcqa_report, references_report)
        for p in rep.get("output_files", [])
    ]
    manifest = build_dataset_manifest(project_root=root, output_files=output_paths)
    manifest_path = save_dataset_manifest(manifest, data_dir / "processed" / "dataset_manifest.json")

    return {
        "reports": {
            "medal": medal_report,
            "mtsamples": mtsamples_report,
            "medmcqa": medmcqa_report,
            "references": references_report,
        },
        "manifest_path": str(manifest_path),
    }
      
if __name__ == "__main__":
    summary = run_phase3_inspection_and_cleaning()
    print(json.dumps(summary, indent=2))
    