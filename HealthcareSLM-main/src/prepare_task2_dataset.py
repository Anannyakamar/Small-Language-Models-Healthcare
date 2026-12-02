"""Task 2 dataset inspection, validation, clinical fact preservation, and preparation.

Phase 10 — Task 2 Dataset Readiness and Preparation.

Strict safety & quality guarantees:
- Validates all 11 required schema fields, provenance, and licence metadata.
- Checks English (Latin) and Bengali (\\u0980-\\u09FF) script presence.
- Checks preservation of numbers/dosages, clinical units, negations, and
  emergency/warning cues—never guesses or alters clinical instructions.
- Accepts ONLY records with verified clinical review, Bengali translation
  review, and medication preservation status.
- Never silently discards records; every rejected row is exported with reasons
  to ``data/processed/task2/task2_rejected.csv``.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Any

REQUIRED_FIELDS = [
    "example_id",
    "original_instruction",
    "simple_english",
    "bengali_translation",
    "source",
    "source_url",
    "licence",
    "clinical_review_status",
    "translation_review_status",
    "medication_preservation_status",
    "annotation_notes",
]

BENGALI_SCRIPT_RE = re.compile(r"[\u0980-\u09FF]")
LATIN_SCRIPT_RE = re.compile(r"[A-Za-z]")
NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
UNIT_RE = re.compile(
    r"\b(mg|mcg|g|kg|ml|l|units|iu|days?|weeks?|months?|hours?)\b",
    re.IGNORECASE,
)
NEGATION_RE = re.compile(r"\b(not|no|never|avoid|stop|do not|don't)\b", re.IGNORECASE)
EMERGENCY_RE = re.compile(
    r"\b(immediately|emergency|urgent|warning|seek\s+medical|call\s+911|call\s+112|return\s+if)\b",
    re.IGNORECASE,
)


def get_project_root() -> Path:
    """Return the configurable project root directory."""
    env_root = os.environ.get("HEALTHCARESLM_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parent.parent


def check_clinical_fact_preservation(
    original_instruction: str,
    simple_english: str,
) -> list[str]:
    """Return a list of clinical fact preservation failures, if any."""
    reasons: list[str] = []
    orig = original_instruction or ""
    simp = simple_english or ""

    orig_nums = NUMBER_RE.findall(orig)
    simp_nums = NUMBER_RE.findall(simp)
    if any(n not in simp_nums for n in orig_nums):
        reasons.append("missing_numerical_dose_or_value")
    if any(n not in orig_nums for n in simp_nums):
        reasons.append("invented_numerical_value")

    orig_units = {u.lower().rstrip("s") for u in UNIT_RE.findall(orig)}
    simp_units = {u.lower().rstrip("s") for u in UNIT_RE.findall(simp)}
    if not orig_units.issubset(simp_units):
        reasons.append("missing_clinical_unit_or_duration")

    orig_neg = bool(NEGATION_RE.search(orig))
    simp_neg = bool(NEGATION_RE.search(simp))
    if orig_neg and not simp_neg:
        reasons.append("negation_not_preserved")

    orig_emerg = bool(EMERGENCY_RE.search(orig))
    simp_emerg = bool(EMERGENCY_RE.search(simp))
    if orig_emerg and not simp_emerg:
        reasons.append("emergency_or_warning_cue_missing")

    return reasons


def validate_task2_record(
    record: dict[str, Any],
    seen_ids: set[str],
    seen_originals: set[str],
) -> list[str]:
    """Validate schema, provenance, language, preservation, and review status."""
    reasons: list[str] = []

    for field in REQUIRED_FIELDS:
        val = record.get(field)
        if val is None or not str(val).strip():
            reasons.append(f"missing_{field}")

    ex_id = str(record.get("example_id", "")).strip()
    if ex_id:
        if ex_id in seen_ids:
            reasons.append("duplicate_example_id")
        seen_ids.add(ex_id)

    orig = str(record.get("original_instruction", "")).strip()
    simp = str(record.get("simple_english", "")).strip()
    beng = str(record.get("bengali_translation", "")).strip()

    if orig:
        norm_orig = re.sub(r"\s+", " ", orig.lower())
        if norm_orig in seen_originals:
            reasons.append("duplicate_original_instruction")
        seen_originals.add(norm_orig)

    if orig and not LATIN_SCRIPT_RE.search(orig):
        reasons.append("original_not_english")
    if simp and not LATIN_SCRIPT_RE.search(simp):
        reasons.append("simple_english_not_english")
    if beng and not BENGALI_SCRIPT_RE.search(beng):
        reasons.append("bengali_translation_missing_bengali_script")

    src_url = str(record.get("source_url", "")).strip()
    if src_url and not (src_url.startswith("http://") or src_url.startswith("https://")):
        reasons.append("invalid_source_url")

    if orig and simp:
        reasons.extend(check_clinical_fact_preservation(orig, simp))

    for rev_field in (
        "clinical_review_status",
        "translation_review_status",
        "medication_preservation_status",
    ):
        status = str(record.get(rev_field, "")).strip().lower()
        if status and status != "verified":
            reasons.append(f"unverified_{rev_field}")

    return reasons


def prepare_task2_dataset(
    input_jsonl: Path | None = None,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Validate Task 2 candidate records and write accepted/rejected/report files."""
    root = project_root or get_project_root()
    out_dir = root / "data" / "processed" / "task2"
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates_path = input_jsonl or (out_dir / "task2_candidates.jsonl")
    accepted_path = out_dir / "task2_accepted.jsonl"
    rejected_path = out_dir / "task2_rejected.csv"
    report_path = out_dir / "task2_preparation_report.json"

    records: list[dict[str, Any]] = []
    if candidates_path.is_file():
        with candidates_path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    records.append(json.loads(s))

    seen_ids: set[str] = set()
    seen_originals: set[str] = set()
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for rec in records:
        reasons = validate_task2_record(rec, seen_ids, seen_originals)
        if reasons:
            rej = dict(rec)
            rej["rejection_reasons"] = "; ".join(sorted(set(reasons)))
            rejected.append(rej)
        else:
            accepted.append(rec)

    with accepted_path.open("w", encoding="utf-8") as f:
        for rec in accepted:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    rej_cols = REQUIRED_FIELDS + ["rejection_reasons"]
    with rejected_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rej_cols, extrasaction="ignore")
        writer.writeheader()
        for rec in rejected:
            writer.writerow(rec)

    readiness = "NOT READY" if len(accepted) == 0 else "PARTIALLY READY"
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidates_source": candidates_path.relative_to(root).as_posix()
        if candidates_path.is_relative_to(root)
        else str(candidates_path),
        "candidates_file_exists": candidates_path.is_file(),
        "candidate_count": len(records),
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "aligned_english_bengali_pairs": len(accepted),
        "clinically_reviewed_verified_count": len(accepted),
        "bengali_reviewed_verified_count": len(accepted),
        "readiness_status": readiness,
        "outputs": {
            "accepted_jsonl": accepted_path.relative_to(root).as_posix(),
            "rejected_csv": rejected_path.relative_to(root).as_posix(),
        },
        "warnings": [
            "No suitable aligned, clinically and Bengali-reviewed Task 2 dataset exists yet; training must NOT start."
        ]
        if len(accepted) == 0
        else [],
    }
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return report


if __name__ == "__main__":
    print(json.dumps(prepare_task2_dataset(), indent=2))
