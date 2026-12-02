# Task 2 Pilot Dataset Report — HealthcareSLM

**Phase:** Phase 10C — Task 2 Pilot Dataset Creation and Validation  
**Readiness Classification:** **NOT READY**

---

## 1. Source Inspection & Provenance
- **Local raw datasets inspected:** `data/raw/` (`meDAL/`, `MTSamples/`, `MedMCQA/`, `References/`, `Synthea/`) — **0 raw files on disk**.
- **Pilot dataset created:** `15` synthetic clinical discharge instructions (`data/processed/task2/task2_pilot_dataset.jsonl` and `data/processed/task2/task2_collection_inventory.csv`).
- **Explicit labelling:** Every pilot record is explicitly marked `synthetic_or_sourced_status: "synthetic"` and `AI-generated simplification and Bengali translation; pending_review` under `CC0-1.0`. None are presented as real hospital records or clinician-approved data.

## 2. Validation Results (`src/prepare_task2_dataset.py`)
- **Historical Phase 10 backup:** Archived under `data/processed/task2/history/phase10/`.
- **Candidate records:** `15`
- **Accepted records (`task2_accepted.jsonl`):** `0`
- **Rejected / Pending-review records (`task2_rejected.csv`):** `15`
- **Clinical review completed:** `0` (`15` `pending_review`)
- **Bengali review completed:** `0` (`15` `pending_review`)
- **Fact-preservation & schema check:** All `15` records passed schema, English/Bengali script, provenance, numerical/unit preservation, negation, and emergency-warning preservation checks; all `15` were held back from `task2_accepted.jsonl` solely because human clinical and Bengali reviews are `pending_review`.

## 3. Dataset Splitting Status
- **No splits created** (`data/splits/task2/` remains empty).
- Splitting requires human-reviewed accepted records and sufficient volume beyond a small synthetic pilot.

## 4. Remaining Blockers & Next Steps
1. Have a qualified clinical reviewer inspect all `15` items using `data/annotations/rewrite_evaluation/task2_review_template.csv` and `docs/task2_annotation_workflow.md`.
2. Have a qualified bilingual Bengali reviewer inspect all `15` Bengali translations.
3. Expand the corpus with additional sourced/synthetic + human-reviewed examples before running `src/create_dataset_splits.py` and Phase 11 QLoRA fine-tuning.
