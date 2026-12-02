"""Baseline 3 — Deterministic rule-based baseline for Task 1 (Clinical Abbreviation Resolution).

Safety & design principles:
- Does NOT use a neural language model or external APIs.
- Resolves context-dependent abbreviations (such as OD, BD, TDS, QID, D/C, HR,
  PR, PE, CT, PT, RA) ONLY when supporting sentence context is present.
- Returns ``UNCERTAIN`` with ``confidence_status='uncertain'`` whenever context
  is missing or insufficient—never guesses.
- Not a clinical decision-making tool.
"""

from __future__ import annotations

import re
from typing import Any

# Unambiguous or strongly standardized clinical abbreviations
STATIC_DICTIONARY: dict[str, str] = {
    "H/O": "history of",
    "C/O": "complaining of",
    "R/V": "review",
    "F/U": "follow-up",
    "K/C/O": "known case of",
    "P/H": "past history",
    "N/K/A": "no known allergies",
    "NPO": "nothing by mouth",
    "O/E": "on examination",
    "D/D": "differential diagnosis",
    "R/O": "rule out",
    "F/H": "family history",
    "T/T": "treatment",
    "WNL": "within normal limits",
    "NAD": "no abnormality detected",
    "DM": "diabetes mellitus",
    "DM2": "type 2 diabetes mellitus",
    "HTN": "hypertension",
    "CAD": "coronary artery disease",
    "CKD": "chronic kidney disease",
    "COPD": "chronic obstructive pulmonary disease",
    "SOB": "shortness of breath",
    "BP": "blood pressure",
    "RR": "respiratory rate",
    "SpO2": "peripheral oxygen saturation",
    "Hb": "hemoglobin",
    "ECG": "electrocardiogram",
    "CXR": "chest X-ray",
    "CBC": "complete blood count",
    "LFT": "liver function test",
    "KFT": "kidney function test",
    "RFT": "renal function test",
    "TFT": "thyroid function test",
    "RBS": "random blood sugar",
    "FBS": "fasting blood sugar",
    "PPBS": "postprandial blood sugar",
    "HbA1c": "glycated hemoglobin",
    "ESR": "erythrocyte sedimentation rate",
    "ABG": "arterial blood gas",
    "P/A": "per abdomen",
    "CVS": "cardiovascular system",
    "CNS": "central nervous system",
    "RS": "respiratory system",
    "B/L": "bilateral",
    "USG": "ultrasonography",
    "AFB": "acid-fast bacilli",
    "OPD": "outpatient department",
    "IPD": "inpatient department",
    "ICU": "intensive care unit",
    "NICU": "neonatal intensive care unit",
    "LAMA": "left against medical advice",
    "DAMA": "discharged against medical advice",
    "ATT": "anti-tubercular therapy",
    "ORS": "oral rehydration salts",
    "DOTS": "directly observed treatment, short-course",
    "PNC": "postnatal care",
    "MLC": "medico-legal case",
    "FNAC": "fine-needle aspiration cytology",
    "NTEP": "National Tuberculosis Elimination Programme",
    "TAB": "tablet",
    "CAP": "capsule",
    "SYP": "syrup",
    "INJ": "injection",
    "STAT": "immediately",
    "SOS": "if needed",
    "PRN": "as needed",
    "PO": "by mouth",
    "IV": "intravenous",
    "IM": "intramuscular",
    "SC": "subcutaneous",
    "SL": "sublingual",
    "AC": "before meals",
    "PC": "after meals",
    "S/B": "seen by",
}

# Context-sensitive rules: (regex_pattern, expansion, rule_description)
CONTEXTUAL_RULES: dict[str, list[tuple[str, str, str]]] = {
    "OD": [
        (r"\b(eye|drop|drops|instill|ophthalm|conjunctiv|cornea|vision)\b", "oculus dexter (right eye)", "ophthalmology_context"),
        (r"\b(tab|tablet|cap|capsule|mg|mcg|oral|breakfast|dinner|meals|take|prescrib)\b", "once daily", "prescription_dosing_context"),
    ],
    "BD": [
        (r"\b(tab|tablet|cap|capsule|syp|mg|ml|dose|take|advis|prescrib|days|weeks)\b", "twice daily", "prescription_dosing_context"),
    ],
    "TDS": [
        (r"\b(tab|tablet|cap|capsule|syp|gargle|mg|ml|meals|dose|take|advis|prescrib)\b", "three times daily", "prescription_dosing_context"),
    ],
    "QID": [
        (r"\b(tab|tablet|ointment|cream|drops|apply|mg|ml|dose|take|prescrib)\b", "four times daily", "prescription_dosing_context"),
    ],
    "HS": [
        (r"\b(tab|tablet|cap|bedtime|night|sleep|water|mg|take|prescrib)\b", "at bedtime", "prescription_bedtime_context"),
    ],
    "D/C": [
        (r"\b(summary|ward|home|hospital|attendant|handed)\b", "discharge", "discharge_documentation_context"),
        (r"\b(medication|drug|aspirin|warfarin|stop|prior|order|hold)\b", "discontinue", "medication_discontinue_context"),
    ],
    "HR": [
        (r"\b(every\s+\d+\s+hr|q\d+h|hours?)\b", "hour", "time_interval_context"),
        (r"\b(beats|bpm|resting|pulse|regular|vitals|sinus)\b", "heart rate", "vital_signs_context"),
    ],
    "PR": [
        (r"\b(melena|rectal|rectum|stool|bleeding|digital|surgical)\b", "per rectum", "rectal_exam_context"),
        (r"\b(beats|bpm|volume|delay|radial|measured|vitals)\b", "pulse rate", "vital_signs_context"),
    ],
    "PE": [
        (r"\b(angiogram|hypoxia|embol|dvt|pulmonary|ctpa|exclude)\b", "pulmonary embolism", "vascular_embolism_context"),
        (r"\b(discharge|routine|chest|incision|exam|auscultation)\b", "physical examination", "clinical_exam_context"),
    ],
    "CT": [
        (r"\b(bt|bleeding\s+time|coagul|clotting|profile)\b", "clotting time", "coagulation_lab_context"),
        (r"\b(brain|chest|abdomen|scan|contrast|angiogram|imaging|hemorrhage)\b", "computed tomography", "radiology_imaging_context"),
    ],
    "PT": [
        (r"\b(inr|warfarin|prothrombin|coagul|bleeding)\b", "prothrombin time", "coagulation_lab_context"),
        (r"\b(rehab|gait|exercise|mobility|department|stroke|physio)\b", "physiotherapy", "rehabilitation_context"),
    ],
    "RA": [
        (r"\b(spo2|oxygen|saturation|room|air|hypoxia)\b", "room air", "oxygenation_context"),
        (r"\b(rheumat|arthritis|methotrexate|seropositive|joint)\b", "rheumatoid arthritis", "rheumatology_context"),
    ],
    "MS": [
        (r"\b(echo|mitral|atrium|valve|murmur|cardi)\b", "mitral stenosis", "cardiology_context"),
        (r"\b(demyelinat|neuro|plaque|optic|relaps)\b", "multiple sclerosis", "neurology_context"),
    ],
    "S/O": [
        (r"\b(radiograph|x-ray|cxr|ct|usg|mri|findings|shows|pneumonia|lesion)\b", "suggestive of", "clinical_impression_context"),
    ],
    "ANC": [
        (r"\b(pregnan|antenatal|trimester|iron|folic|obstetric|maternal)\b", "antenatal care", "obstetric_context"),
        (r"\b(neutrophil|wbc|cbc|chemotherapy|count)\b", "absolute neutrophil count", "hematology_context"),
    ],
    "OT": [
        (r"\b(surg|hernia|repair|anesthesia|laparoscop|shifted|am|pm)\b", "operation theatre", "surgical_context"),
        (r"\b(rehab|occupational|therapy|hand|daily\s+living)\b", "occupational therapy", "rehabilitation_context"),
    ],
    "U": [
        (r"\b(insulin|units|basal|bolus|subcutaneous|dinner)\b", "units", "insulin_dosing_context"),
    ],
    "IU": [
        (r"\b(vitamin|heparin|erythropoietin|sachet|weekly|60000)\b", "international units", "potency_unit_context"),
    ],
}


def normalize_expansion(text: str) -> str:
    """Normalize an expansion string for exact-match evaluation."""
    if not text:
        return ""
    cleaned = re.sub(r"\s+", " ", text.strip().lower())
    return cleaned.rstrip(".")


def resolve_abbreviation_rule_based(
    sentence: str,
    abbreviation: str,
    candidate_expansions: str | None = None,
) -> dict[str, Any]:
    """Resolve an abbreviation deterministically using context rules and dictionary.

    Returns a dictionary with ``predicted_expansion``, ``confidence_status``
    (``'confident'`` or ``'uncertain'``), ``matched_rule``, and
    ``uncertainty_reason``.
    """
    if not sentence or not sentence.strip() or not abbreviation or not abbreviation.strip():
        return {
            "predicted_expansion": "UNCERTAIN",
            "confidence_status": "uncertain",
            "matched_rule": "empty_input",
            "uncertainty_reason": "Sentence or abbreviation is empty.",
        }

    abbr = abbreviation.strip()
    sent_lower = sentence.lower()

    # 1. Check context-sensitive rules first
    if abbr in CONTEXTUAL_RULES:
        for pattern, expansion, rule_name in CONTEXTUAL_RULES[abbr]:
            if re.search(pattern, sent_lower):
                return {
                    "predicted_expansion": expansion,
                    "confidence_status": "confident",
                    "matched_rule": f"contextual:{rule_name}",
                    "uncertainty_reason": "",
                }
        return {
            "predicted_expansion": "UNCERTAIN",
            "confidence_status": "uncertain",
            "matched_rule": "insufficient_context",
            "uncertainty_reason": f"Ambiguous abbreviation '{abbr}' lacks disambiguating context.",
        }

    # 2. Check static clinical dictionary
    if abbr in STATIC_DICTIONARY:
        return {
            "predicted_expansion": STATIC_DICTIONARY[abbr],
            "confidence_status": "confident",
            "matched_rule": "static_dictionary",
            "uncertainty_reason": "",
        }

    # 3. Optional candidate matching when MeDAL/external candidates are provided
    if candidate_expansions and candidate_expansions.strip():
        candidates = [c.strip() for c in re.split(r"[;|,]", candidate_expansions) if c.strip()]
        if len(candidates) == 1:
            return {
                "predicted_expansion": candidates[0],
                "confidence_status": "confident",
                "matched_rule": "single_candidate",
                "uncertainty_reason": "",
            }

    return {
        "predicted_expansion": "UNCERTAIN",
        "confidence_status": "uncertain",
        "matched_rule": "unknown_abbreviation",
        "uncertainty_reason": f"Abbreviation '{abbr}' not in deterministic dictionary or rules.",
    }
