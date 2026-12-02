# Task 2 Dataset Readiness Report — HealthcareSLM

**Phase:** Phase 10 — Task 2 Dataset Readiness and Preparation  
**Readiness Classification:** **NOT READY**

---

## 1. Local Dataset Inspection Results
- `data/raw/` (`meDAL/`, `MTSamples/`, `MedMCQA/`, `References/`, `Synthea/`): **Empty** (no raw files downloaded yet).
- `data/processed/task2/`: **0** candidate records, **0** accepted records, **0** rejected records.
- `data/splits/task2/`: **No splits** (`train.jsonl`, `validation.jsonl`, `internal_test.jsonl` do not exist).
- `data/annotations/rewrite_evaluation/`: Contains only the blank `task2_review_template.csv`.

## 2. Public Dataset Investigation Summary

| Source | Publisher | Official URL | Licence | Aligned English+Bengali? | Clinical Review? | Role / Limitations |
|---|---|---|---|---|---|---|
| **MTSamples** | MTSamples.com | https://www.mtsamples.com | Educational / CC0 (community CSVs; verify file) | No (English only) | No | General transcriptions; not an aligned discharge simplification corpus. |
| **MedMCQA** | AIIMS/NEET-PG (OpenLifeScienceAI) | https://huggingface.co/datasets/openlifescienceai/medmcqa | MIT / Apache 2.0 | No (English MCQs) | Exam keys | Medical QA only; unsuitable for discharge rewriting. |
| **Synthea** | The MITRE Corporation | https://github.com/synthetichealth/synthea | Apache 2.0 | No (English FHIR/C-CDA) | Synthetic | Can generate synthetic discharge scenarios (clearly labelled synthetic). |
| **MedlinePlus** | NLM / NIH | https://medlineplus.gov/ | Public domain (third-party caveats) | No Bengali discharge alignment | Editorial | Good reference for plain-English patient wording; check third-party copyrights. |
| **PLOS Simplification** | PLOS | https://plos.org/ | CC BY 4.0 | No (English/Spanish) | Academic | Useful simplification reference, not discharge-specific or Bengali. |
| **MediBeng** | Community / Hugging Face | https://huggingface.co/datasets/pr0mila-gh0sh/MediBeng | CC BY 4.0 | Synthetic Bengali-English dialogues | No | Dialogue, not discharge instruction rewriting. |
| **FLORES+ / Samanantar** | OLDI / AI4Bharat | https://huggingface.co/datasets/openlanguagedata/flores_plus | CC BY-SA 4.0 / CC0 1.0 | General English-Bengali | No | General domain parallel text, not clinical discharge instructions. |

## 3. Actual Task 2 Counts
- **Candidate records:** `0`
- **Accepted records:** `0`
- **Rejected records:** `0`
- **Aligned English–Bengali pairs:** `0`
- **Clinically reviewed records:** `0`
- **Bengali-reviewed records:** `0`

## 4. Training-Readiness Decision: **NOT READY**
- No suitable, reviewed, aligned `(original_instruction, simple_english, bengali_translation)` dataset exists yet.
- Per project rules, **Task 2 QLoRA fine-tuning must NOT start**.

## 5. Recommended Data-Collection & Human-Annotation Workflow
1. Generate synthetic clinical discharge scenarios using **Synthea** (Apache 2.0, clearly labelled synthetic) and/or extract verified public-domain patient-education passages (e.g., NLM MedlinePlus public-domain text).
2. Draft plain-English rewrites (~age 13 reading level) preserving every medication name, dose, unit, route, frequency, duration, negation, warning sign, and follow-up instruction.
3. Produce candidate Bengali translations and log all records in `data/processed/task2/task2_candidates.jsonl`.
4. Have qualified clinical and Bengali reviewers complete `data/annotations/rewrite_evaluation/task2_review_template.csv` before running `python src/prepare_task2_dataset.py` and `python src/create_dataset_splits.py`.
