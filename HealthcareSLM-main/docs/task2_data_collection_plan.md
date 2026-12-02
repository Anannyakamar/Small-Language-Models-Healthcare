# Task 2 Data Collection Plan — HealthcareSLM

**Phase:** Phase 10B — Task 2 Data Collection and Annotation Workflow  
**Base Model:** `Qwen/Qwen2.5-1.5B-Instruct`  
**Current Readiness Status:** **NOT READY** (`0` aligned, clinically & Bengali-reviewed examples)

---

## 1. Source Suitability & Licensing Audit

| Source | Official URL | Licence & Permitted Uses | Redistribution Allowed? | Actual Discharge Instructions? | English Simplifications? | Bengali Translations? | Human Clinical Review Documented? |
|---|---|---|---|---|---|---|---|
| **MedlinePlus** (NLM / NIH) | https://medlineplus.gov/ | Public domain for NLM-authored text (attribution required); third-party content (e.g., A.D.A.M., ASHP) retains separate copyright | Yes for NLM-authored public-domain text; **No** for third-party content without permission | No (patient education articles) | Plain-English patient wording | No (English/Spanish only) | Yes (NLM editorial review) |
| **Government Health Education** (MoHFW / ICMR / WHO / CDC) | https://www.mohfw.gov.in / https://stw.icmr.org.in / https://www.who.int/ / https://www.cdc.gov/ | CDC: Public domain; MoHFW/ICMR: Gov. of India attribution; WHO: CC BY-NC-SA 3.0 IGO (Non-Commercial) | Varies by agency (check each PDF; WHO requires ShareAlike + Non-Commercial) | Rarely (mostly clinician STWs/STGs or public-health advisories) | Limited | Rarely | Yes (agency/expert committees) |
| **PLOS Simplification Resources** | https://plos.org/ | CC BY 4.0 | Yes, with attribution | No (biomedical research abstracts/articles) | Yes | No | Academic peer review |
| **Synthea** | https://github.com/synthetichealth/synthea | Apache License 2.0 | Yes | Synthetic clinical/discharge scenarios (must be labelled synthetic) | No | No | No (synthetic generator) |
| **MediBeng** | https://huggingface.co/datasets/pr0mila-gh0sh/MediBeng | CC BY 4.0 | Yes, with attribution | No (synthetic clinical dialogues) | No | Yes (synthetic code-switched Bengali-English) | No |

> [!WARNING]
> **Unsuitable Sources Excluded from Training:**
> - **FLORES+ / Samanantar:** General-domain parallel corpora; **never** use as clinical discharge instruction training data.
> - **MedMCQA:** Medical entrance exam MCQs; unsuitable for discharge simplification.
> - **MTSamples:** General medical transcriptions; only manually curated discharge/patient-instruction excerpts could serve as raw English source material if licence is verified per file.

---

## 2. Pilot 50-Example Annotation Dataset Design
- **Target:** `50` pilot examples stored in `data/processed/task2/task2_collection_inventory.csv`.
- **Required Columns (12):** `unique_id`, `original_instruction`, `simple_english`, `bengali_translation`, `source_name`, `source_url`, `licence`, `collection_date`, `synthetic_or_sourced_status`, `clinical_reviewer_status`, `bengali_reviewer_status`, `review_comments`.
- **Current Count:** **`0` examples** (left empty; no invented examples added).
- **Recommended Source Mix for Pilot:**
  - `30` synthetic discharge instructions generated via **Synthea** (Apache 2.0, clearly labelled `synthetic`).
  - `20` public-domain patient-facing instructions from **NLM MedlinePlus** (strictly excluding third-party copyrighted articles, clearly labelled `sourced`).

---

## 3. Dataset Separation & Split Strategy
- Once examples pass **both** Clinical Review and Bengali Language Review, `src/create_dataset_splits.py` will split by `source_id` (group-based splitting) into:
  - **Training (~80%)** -> `data/splits/task2/train.jsonl`
  - **Validation (~10%)** -> `data/splits/task2/validation.jsonl`
  - **Final Held-Out Test (~10%)** -> `data/splits/task2/internal_test.jsonl`
- **Small-Dataset Limitation:** A 50-example pilot (~40 train / 5 val / 5 test) is **too small** for standalone QLoRA fine-tuning or statistically reliable evaluation claims. It should be used first to validate the annotation workflow and safety checks, and then expanded with additional human-reviewed examples before Phase 11 fine-tuning.
