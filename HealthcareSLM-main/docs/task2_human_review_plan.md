# Task 2 Human Review Coordination Plan — HealthcareSLM

**Phase:** Phase 10E — Task 2 Human Review Coordination and Dataset Expansion  
**Current Pilot Volume:** `15` synthetic AI-generated drafts (`pending_review`)

---

## 1. Reviewer Qualification Requirements
- **Clinical Review (`data/annotations/rewrite_evaluation/task2_clinical_review_sheet.csv`):**
  - Must be performed by a **qualified healthcare professional** (e.g., licensed physician, clinical pharmacist, or registered nurse).
  - Verifies: clinical meaning, medication names, doses and units, routes/frequencies/durations, negations, warning/emergency instructions, and follow-up instructions.
  - Records `decision` (`approve`, `reject`, or `needs_correction`), `reviewer_qualification`, `review_date`, and `comments`.
- **Bengali Language Review (`data/annotations/rewrite_evaluation/task2_bengali_review_sheet.csv`):**
  - Must be performed by a **competent Bengali speaker familiar with healthcare terminology**, consulting a clinician whenever medical phrasing is uncertain.
  - Verifies: translation meaning accuracy, natural Bengali wording, zero omissions, zero added medical advice, and accurate medication instructions.
  - Records `decision` (`approve`, `reject`, or `needs_correction`), `reviewer_qualification`, `review_date`, and `comments`.

## 2. Strict Governance Rules
- If qualified reviewers are unavailable, all records **must remain `pending_review`**.
- **Never** invent reviewer names, qualifications, dates, or approval statuses.
- **Never** mark AI-generated examples as human-verified.
- Only examples receiving `approve` from **both** reviewers may be promoted to `verified` in `src/prepare_task2_dataset.py`.
