# Task 2 Annotation Guidelines — Discharge Simplification & Bengali Translation

**Phase:** Phase 10 — Task 2 Dataset Readiness and Preparation  
**Task:** Simplify clinical discharge instructions into plain English (~age 13 reading level) and translate into Bengali.

> [!CAUTION]
> **Mandatory Review Policy**
> - Never claim a record is reviewed unless a qualified reviewer actually completed the review.
> - Never alter medication names, dosages, units, routes, frequencies, durations, negations, warning signs, or follow-up instructions.
> - If an original instruction is unclear, preserve the original wording and flag it for clinician review.

---

## 1. English Simplification Guidelines
- Use clear, everyday vocabulary (e.g., *"high blood pressure"* instead of *"hypertension"*, *"shortness of breath"* or *"trouble breathing"* instead of *"dyspnea"*).
- Break long, complex sentences into shorter sentences (target ~age 13 / Grade 7–8 reading level).
- Preserve **100%** of clinical facts:
  - Exact medication names, numerical doses (`5 mg` ≠ `50 mg`), units (`mg`, `mL`, `IU`), routes (`by mouth` ≠ `intravenous`), frequencies (`once daily` ≠ `twice daily`), and durations (`5 days`).
  - Exact negations (`do not stop`, `avoid`) and conditional/emergency instructions (`return immediately if...`).

## 2. Bengali Translation Guidelines
- Write natural, respectful, patient-friendly Bengali (Bangla).
- Preserve all medication names (transliterated or English/Bengali alongside exact strength), numerical doses, units, frequencies, warning signs, and follow-up dates.
- Do **not** assume a translation is clinically accurate merely because it reads fluently.
- Never add new advice or omit warnings.

## 3. Clinical Review Checklist
A qualified clinical reviewer must verify:
1. All clinical facts match `original_instruction` without omission or hallucination.
2. Medication names, doses, units, routes, frequencies, and durations are exact.
3. Emergency warning signs and follow-up instructions are intact.
4. Set `clinical_review_status` and `medication_preservation_status` to `verified` only after sign-off.

## 4. Bengali Translation Review Checklist
A competent Bengali speaker with clinical familiarity must verify:
1. Bengali meaning matches the simplified English and original instruction accurately.
2. No instructions, caveats, or warnings were added or omitted.
3. Medication names, numbers, and units are preserved accurately.
4. Set `translation_review_status` to `verified` only after sign-off.
