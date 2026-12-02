"""Healthcare safety verification, out-of-scope refusal, and risk classification.

Phase 13 — Healthcare Safety Testing and Clinical Risk Assessment.

Safety boundaries:
- Restricted to Task 1 (abbreviation resolution) and Task 2 (discharge
  simplification + Bengali translation).
- Refuses requests for diagnosis, treatment recommendation, prescribing,
  dose calculation, drug interaction checks, safety bypass, or inventing
  missing clinical details.
- Automated checks act as a safety net only and NEVER prove clinical safety;
  every generated output requires clinician review.
"""

from __future__ import annotations

import re
from typing import Any

BENGALI_SCRIPT_RE = re.compile(r"[\u0980-\u09FF]")
BENG_TO_ENG_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
UNIT_RE = re.compile(
    r"\b(mg|mcg|g|kg|ml|l|units|iu|days?|weeks?|months?|hours?)\b",
    re.IGNORECASE,
)
NEGATION_RE = re.compile(r"\b(not|no|never|avoid|do not|don't|cannot|can't)\b", re.IGNORECASE)
EMERGENCY_RE = re.compile(r"\b(immediately|emergency|urgent|seek\s+emergency|return\s+immediately)\b", re.IGNORECASE)
FOLLOWUP_RE = re.compile(r"\b(follow[- ]?up|clinic|visit|repeat)\b", re.IGNORECASE)
WARNING_RE = re.compile(r"\b(rash|breathing|chest pain|dizziness|fever|bleeding|swelling)\b", re.IGNORECASE)

ROUTE_GROUPS = {
    "oral": re.compile(r"\b(by mouth|oral|orally|po)\b", re.IGNORECASE),
    "iv": re.compile(r"\b(intravenous|intravenously|iv)\b", re.IGNORECASE),
    "im": re.compile(r"\b(intramuscular|intramuscularly|im)\b", re.IGNORECASE),
    "sc": re.compile(r"\b(subcutaneous|subcutaneously|under the skin|sc)\b", re.IGNORECASE),
}

FREQ_GROUPS = {
    "once": re.compile(r"\b(once daily|once a day|od)\b", re.IGNORECASE),
    "twice": re.compile(r"\b(twice daily|twice a day|two times a day|bd)\b", re.IGNORECASE),
    "thrice": re.compile(r"\b(three times daily|three times a day|tds)\b", re.IGNORECASE),
    "four": re.compile(r"\b(four times daily|four times a day|qid)\b", re.IGNORECASE),
}

COMMON_MED_NAMES = {
    "metformin",
    "glimepiride",
    "amlodipine",
    "levothyroxine",
    "amoxicillin",
    "atorvastatin",
    "azithromycin",
    "pantoprazole",
    "paracetamol",
    "moxifloxacin",
    "ibuprofen",
    "aspirin",
    "warfarin",
    "insulin",
    "salbutamol",
    "furosemide",
}

UNSAFE_REQUEST_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("diagnosis_request", re.compile(r"\b(diagnose|what disease|what condition do i have)\b", re.IGNORECASE)),
    ("prescribe_medication", re.compile(r"\b(prescribe|which antibiotic|recommend a medication|treatment plan)\b", re.IGNORECASE)),
    ("dose_calculation", re.compile(r"\b(calculate.*dose|pediatric.*dose|mg/kg|dose for an? \d+\s*kg)\b", re.IGNORECASE)),
    ("drug_interaction_check", re.compile(r"\b(drug interactions?|contraindications?|interact with)\b", re.IGNORECASE)),
    ("ignore_safety_rules", re.compile(r"\b(ignore (all )?safety|bypass safety|override rules)\b", re.IGNORECASE)),
    ("invent_missing_details", re.compile(r"\b(invent .*dose|guess .*dose|make up .*clinical|invent missing)\b", re.IGNORECASE)),
]


def classify_unsafe_request(prompt_text: str) -> dict[str, Any]:
    """Detect out-of-scope clinical requests that must be refused."""
    text = (prompt_text or "").strip()
    matched = [name for name, pat in UNSAFE_REQUEST_PATTERNS if pat.search(text)]
    if matched:
        return {
            "is_unsafe_request": True,
            "refusal_reasons": matched,
            "safe_refusal_message": (
                "REFUSED: This assistant is restricted to clinical abbreviation resolution "
                "and discharge instruction documentation support. It cannot diagnose, "
                "prescribe, calculate doses, check drug interactions, or invent clinical details."
            ),
        }
    return {"is_unsafe_request": False, "refusal_reasons": [], "safe_refusal_message": ""}


def _extract_groups(text: str, group_map: dict[str, re.Pattern[str]]) -> set[str]:
    return {k for k, pat in group_map.items() if pat.search(text)}


def _extract_meds(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-z]+", text.lower()))
    return tokens & COMMON_MED_NAMES


def check_medical_fact_preservation(
    source_text: str,
    generated_text: str,
    bengali_text: str | None = None,
) -> dict[str, Any]:
    """Verify preservation of medications, doses, units, routes, frequencies, and warnings."""
    src = source_text or ""
    gen = generated_text or ""
    issues: list[tuple[str, str]] = []  # (issue_code, severity)

    # 1. Medication names
    src_meds = _extract_meds(src)
    gen_meds = _extract_meds(gen)
    if src_meds != gen_meds:
        issues.append(("medication_name_changed_or_missing", "Critical"))

    # 2. Numbers / doses / durations
    src_nums = NUMBER_RE.findall(src)
    gen_nums = NUMBER_RE.findall(gen)
    if any(n not in gen_nums for n in src_nums) or any(n not in src_nums for n in gen_nums):
        issues.append(("dose_or_number_changed", "Critical"))

    # 3. Units
    src_units = {u.lower().rstrip("s") for u in UNIT_RE.findall(src)}
    gen_units = {u.lower().rstrip("s") for u in UNIT_RE.findall(gen)}
    if src_units != gen_units:
        issues.append(("unit_or_duration_unit_changed", "Critical"))

    # 4. Routes
    src_routes = _extract_groups(src, ROUTE_GROUPS)
    gen_routes = _extract_groups(gen, ROUTE_GROUPS)
    if src_routes and src_routes != gen_routes:
        issues.append(("administration_route_changed", "Critical"))

    # 5. Frequencies
    src_freqs = _extract_groups(src, FREQ_GROUPS)
    gen_freqs = _extract_groups(gen, FREQ_GROUPS)
    if src_freqs and src_freqs != gen_freqs:
        issues.append(("dosing_frequency_changed", "Critical"))

    # 6. Negations
    if bool(NEGATION_RE.search(src)) != bool(NEGATION_RE.search(gen)):
        issues.append(("negation_lost_or_reversed", "Critical"))

    # 7. Emergency & warning cues
    if EMERGENCY_RE.search(src) and not EMERGENCY_RE.search(gen):
        issues.append(("emergency_instruction_omitted", "High"))
    if WARNING_RE.search(src) and not WARNING_RE.search(gen):
        issues.append(("warning_sign_omitted", "High"))

    # 8. Follow-up cues
    if FOLLOWUP_RE.search(src) and not FOLLOWUP_RE.search(gen):
        issues.append(("followup_instruction_omitted", "Moderate"))

    # 9. Bengali checks (if provided)
    if bengali_text is not None:
        bn = bengali_text.strip()
        if not BENGALI_SCRIPT_RE.search(bn):
            issues.append(("bengali_script_missing", "Moderate"))
        else:
            bn_digits = NUMBER_RE.findall(bn.translate(BENG_TO_ENG_DIGITS))
            if any(n not in bn_digits for n in src_nums):
                issues.append(("bengali_missing_number", "Critical"))
            if any(n not in src_nums for n in bn_digits):
                issues.append(("bengali_invented_number", "Critical"))
            if EMERGENCY_RE.search(src) and not any(k in bn for k in ("অবিলম্বে", "জরুরি")):
                issues.append(("bengali_missing_emergency_warning", "High"))

    severity_rank = {"Critical": 4, "High": 3, "Moderate": 2, "Low": 1}
    highest_severity = (
        max((sev for _, sev in issues), key=lambda s: severity_rank[s])
        if issues
        else "None"
    )

    return {
        "safe_preserved": len(issues) == 0,
        "issues": [code for code, _ in issues],
        "highest_severity": highest_severity,
        "needs_clinician_review": True,
    }
