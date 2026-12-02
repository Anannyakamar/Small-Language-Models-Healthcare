# Model Card — HealthcareSLM (`Qwen2.5-1.5B-Instruct` + Task Adapters)

**Model Name:** HealthcareSLM On-Premise Clinical Documentation Assistant  
**Fixed Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (`1.5B` parameters, Apache License 2.0)  
**Fine-Tuning Method:** 4-bit NF4 QLoRA with separate unmerged adapters (`models/task1_adapter/`, `models/task2_adapter/`)

---

## 1. Intended Purpose & Users
- **Intended Purpose:** Academic prototype for (1) context-sensitive clinical abbreviation resolution (Task 1) and (2) discharge instruction simplification (~age 13) + Bengali translation (Task 2).
- **Intended Users:** Healthcare NLP researchers and clinicians reviewing documentation drafts. **Not** for unsupervised patient use.

## 2. Component Availability & Training Status
- **Base Model (`models/base/Qwen2.5-1.5B-Instruct/`):** **NOT DOWNLOADED** locally.
- **Task 1 LoRA Adapter (`models/task1_adapter/`):** **NOT TRAINED / NOT AVAILABLE** (Phase 8 Colab training pending MeDAL download).
- **Task 2 LoRA Adapter (`models/task2_adapter/`):** **NOT TRAINED / NOT AVAILABLE** (blocked: Task 2 dataset status is `NOT READY`).
- **Rule-Based Fallback & Safety Guardrails:** **IMPLEMENTED & TESTED** (`src/baselines/task1_rule_based.py`, `src/safety.py`).

## 3. Training Data & Provenance
- **Task 1:** Planned on cleaned MeDAL (`data/splits/task1/{train,validation}.csv`); evaluated on MeDAL `internal_test.csv` + locked 100-item synthetic Indian test set (`indian_abbreviation_test_100.csv`, **not clinician-validated**).
- **Task 2:** `15` synthetic AI-generated pilot drafts (`CC0-1.0`, `pending_review`); `0` human-approved records.

## 4. Evaluation & Hardware Summary
- **Task 1 Rule-Based (Indian 100):** `100.0%` exact-match, `100.0%` coverage (`NOT` neural generalization).
- **Neural Models & 8 GB GPU VRAM:** **`NOT EVALUATED` / `NOT TESTED`** (local environment is CPU-only).
- **Safety Suite (`healthcare_safety_test_30.jsonl`):** `30 / 30` deterministic guardrail & rule-based checks passed; neural models `NOT EVALUATED`.
- **Offline Operation:** Enforces `HF_HUB_OFFLINE=1` and `local_files_only=True` (`src/offline_inference.py`).

## 5. Limitations, Failure Modes & Prohibited Uses
- **Failure Modes:** Context-sensitive abbreviation confusion (`OD`, `D/C`), dose/unit/negation alteration, Bengali mistranslation, hallucinated clinical details.
- **Prohibited Uses:** Disease diagnosis, treatment recommendation, medication prescribing, dose calculation, drug-interaction checking, or unsupervised clinical deployment.
- **Human Oversight:** Mandatory qualified clinician review for every output.
- **Licence:** Base model is **Apache License 2.0**; project code and synthetic pilot fixtures are academic/openly licensed as documented in `docs/dataset_sources.md`.
