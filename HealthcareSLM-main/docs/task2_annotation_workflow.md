# Task 2 Annotation & Human Review Workflow — HealthcareSLM

**Phase:** Phase 10B — Task 2 Data Collection and Annotation Workflow  

> [!CAUTION]
> **Strict Governance Rules**
> - **Never** mark AI-generated or synthetic examples as clinically verified automatically.
> - **Never** invent reviewer identities, dates, or approval statuses.
> - **Never** start Phase 11 training while Task 2 status is `NOT READY`.

---

## Step-by-Step Workflow

### Step 1: Source Collection & Provenance Logging
1. Collect only permitted public-domain or openly licensed English source instructions (e.g., Synthea synthetic discharge scenarios or NLM-authored MedlinePlus text).
2. Record `unique_id`, `original_instruction`, `source_name`, `source_url`, `licence`, `collection_date`, and `synthetic_or_sourced_status` in `data/processed/task2/task2_collection_inventory.csv`.

### Step 2: Plain-English Simplification & Bengali Drafting
1. Draft `simple_english` (~age 13 reading level) preserving every medication name, numerical dose, unit, route, frequency, duration, negation, warning sign, and follow-up instruction.
2. Draft `bengali_translation` in natural, patient-friendly Bengali preserving all medication names, numbers, units, and warnings.
3. Run automated pre-checks (`python src/prepare_task2_dataset.py`) to catch missing fields, script errors, or numerical/unit mismatches before human review.

### Step 3A: Clinical Review (Qualified Clinical Reviewer)
Populate `data/annotations/rewrite_evaluation/task2_review_template.csv` and verify:
- [ ] Correct clinical meaning (no diagnostic/treatment additions)
- [ ] Medication name preservation
- [ ] Dose preservation (`5 mg` ≠ `50 mg`)
- [ ] Unit preservation (`mg`, `mL`, `IU`)
- [ ] Route preservation (`by mouth` ≠ `intravenous`)
- [ ] Frequency and duration preservation (`once daily` ≠ `twice daily`)
- [ ] Warning and emergency instruction preservation
- [ ] Follow-up instruction preservation

Set `clinical_reviewer_status = verified` **only** after the clinical reviewer signs off.

### Step 3B: Bengali Language Review (Qualified Bilingual Reviewer)
Verify:
- [ ] Accurate translation of original and simplified English meaning
- [ ] Natural Bengali expression
- [ ] No omitted information
- [ ] No added medical advice
- [ ] No mistranslation of medication instructions

Set `bengali_reviewer_status = verified` **only** after the Bengali reviewer signs off.

### Step 4: Final Validation & Splitting
1. Re-run `python src/prepare_task2_dataset.py` to generate `task2_accepted.jsonl` and `task2_preparation_report.json`.
2. Only when sufficient verified records exist, run `python src/create_dataset_splits.py` and `python src/check_data_contamination.py`.
