# Verified Execution Plan — HealthcareSLM

**Project:** HealthcareSLM — An On-Premise Clinical Documentation Assistant  
**Fixed Base Model:** `Qwen/Qwen2.5-1.5B-Instruct`  
**Verification Basis:** Independent inspection of `data/raw/`, `data/splits/`, `models/`, `data/processed/task2/task2_accepted.jsonl`, `docs/`, `results/`, and `tests/` (`41` unit tests: `40` passed, `0` failed, `1` skipped).

---

## 1. Verified Phase Status Table (Phases 1–17)

| # | Phase | Verified Status | Evidence & Remaining Gap |
|---|---|---|---|
| 1 | Project setup | **COMPLETE** | Directory layout, `.gitignore`, `requirements.txt`, `README.md`, `demo.py` verified. |
| 2 | Dataset collection & source documentation | **PARTIALLY COMPLETE** | `docs/dataset_sources.md` & `data/dataset_inventory.csv` valid; `data/raw/` has `0` downloaded files. |
| 3 | Dataset cleaning & validation | **PARTIALLY COMPLETE** | `src/data_cleaning.py` + 4 unit tests pass; `0` raw records cleaned yet. |
| 4 | Indian 100-item abbreviation test set | **COMPLETE** | `indian_abbreviation_test_100.csv` (`100` items), `13/13` validator checks pass (clinician validation pending). |
| 5 | Dataset splitting & contamination checks | **PARTIALLY COMPLETE** | Splitting & contamination scripts + 3 unit tests pass; `0` MeDAL/Task 2 splits exist. |
| 6 | Baseline development & evaluation | **PARTIALLY COMPLETE** | Rule-based Baseline 3 measured (`100.0%` on Indian 100); `Qwen2.5-1.5B` & `7B` base models `NOT EVALUATED`. |
| 7 | Model configuration & training preparation | **COMPLETE** | 6 YAML configs, `model_loader.py`, `check_hardware.py`, `hardware_report.json` + 7 unit tests pass. |
| 8 | Task 1 QLoRA training | **PARTIALLY COMPLETE** | `prepare_task1_training.py`, `train_task1.py`, `task1_qlora_training.ipynb` + 3 unit tests pass; Colab GPU training not run. |
| 9 | Task 1 evaluation | **PARTIALLY COMPLETE** | `evaluate_task1.py`, `analyze_task1_errors.py` + 4 unit tests pass; neural models & MeDAL `internal_test` missing. |
| 10 | Task 2 dataset preparation | **PARTIALLY COMPLETE** | `prepare_task2_dataset.py`, 15 synthetic pilot items, guidelines + 5 unit tests pass; `0` accepted (`NOT READY`). |
| 11 | Task 2 human review & readiness verification | **PARTIALLY COMPLETE** | Clinical & Bengali review sheets + `task2_phase10F_readiness_report.json` exist; `0/15` human reviews completed. |
| 12 | Task 2 QLoRA training | **BLOCKED** | Blocked at mandatory readiness check (`NOT READY`); `models/task2_adapter/` is empty. |
| 13 | Task 2 evaluation | **BLOCKED** | Blocked at mandatory prerequisite check; no Task 2 adapter or held-out test set exists. |
| 14 | Healthcare safety testing | **PARTIALLY COMPLETE** | `src/safety.py`, 30-case suite, `safety_tests.py` + 4 unit tests pass (`30/30` deterministic); neural models `NOT EVALUATED`. |
| 15 | Offline application | **COMPLETE** | `offline_inference.py`, `src/app.py` (Streamlit), `demo.py`, `offline_demo_guide.md` + 3 unit tests pass. |
| 16 | GPU benchmarking & deployment verification | **PARTIALLY COMPLETE** | `gpu_memory_benchmark.py`, `inference_speed_benchmark.py`, `final_benchmark.py` + 2 unit tests pass; 8 GB CUDA VRAM `NOT TESTED`. |
| 17 | Final documentation & submission preparation | **PARTIALLY COMPLETE** | `final_research_report.md`, `model_card.md`, `reproducibility_checklist.md`, `final_project_audit.md`, `submission/` ready; PDF export & live GPU metrics pending. |

---

## 2. Prioritized Execution Plan

### P0 — Critical Blockers (Must Be Addressed First)

1. **P0.1 — Download MeDAL Dataset**
   - **Phase:** 2
   - **Missing requirement:** Raw MeDAL dataset files on disk.
   - **Exact file/evidence needed:** `data/raw/meDAL/full_data.csv` (or `train.csv`, `valid.csv`, `test.csv`).
   - **Recommended action:** Download MeDAL from Zenodo (`https://zenodo.org/record/4482922`) or Hugging Face (`McGill-NLP/medal`) into `data/raw/meDAL/` and update `data/dataset_inventory.csv`.
   - **Dependencies:** None.
   - **Expected output:** Verified raw MeDAL CSV file(s) in `data/raw/meDAL/`.
   - **Verification method:** `Get-ChildItem data\raw\meDAL` shows non-empty CSVs; SHA-256 recorded by `src/data_cleaning.py`.

2. **P0.2 — Clean, Split & Check Contamination for Task 1**
   - **Phase:** 3, 5, 8 (data prep)
   - **Missing requirement:** Cleaned MeDAL CSV, reproducible 80/10/10 splits, contamination check against `indian_abbreviation_test_100.csv`, and formatted JSONL files.
   - **Exact file/evidence needed:** `data/processed/task1/medal_cleaned.csv`, `data/splits/task1/{train,validation,internal_test}.csv`, `data/processed/task1/task1_{train,validation}_formatted.jsonl`.
   - **Recommended action:** Run `python src/data_cleaning.py`, `python src/create_dataset_splits.py`, `python src/check_data_contamination.py`, and `python src/prepare_task1_training.py`.
   - **Dependencies:** P0.1.
   - **Expected output:** Non-empty Task 1 splits and `0` overlap in `results/cleaning_reports/contamination_report.json`.
   - **Verification method:** Inspect `results/cleaning_reports/split_summary.json` and `data/processed/task1/task1_preparation_report.json`.

3. **P0.3 — Complete Task 2 Human Clinical & Bengali Reviews + Corpus Expansion**
   - **Phase:** 10B–10F (prerequisite for Phase 11/12)
   - **Missing requirement:** Qualified clinical & Bengali sign-off on pilot items and expansion to a defensible dataset size (`150–300` reviewed examples).
   - **Exact file/evidence needed:** Completed `task2_clinical_review_sheet.csv` and `task2_bengali_review_sheet.csv`, `data/processed/task2/task2_accepted.jsonl` (`>0` rows), and `task2_phase10F_readiness_report.json` reporting `READY`.
   - **Recommended action:** Conduct qualified human reviews, expand sourced/synthetic examples, run `python src/prepare_task2_dataset.py` and `python src/create_dataset_splits.py`. *(Do NOT start Task 2 training until readiness explicitly states `READY`.)*
   - **Dependencies:** Qualified clinical & Bengali reviewers.
   - **Expected output:** `data/splits/task2/{train,validation,internal_test}.jsonl` and `READY` status.
   - **Verification method:** `task2_preparation_report.json` shows `accepted_count > 0` and `readiness_status != "NOT READY"`.

---

### P1 — Required Implementation & Evaluation Work

1. **P1.1 — Train Task 1 QLoRA Adapter in Google Colab**
   - **Phase:** 8
   - **Missing requirement:** Trained `Qwen2.5-1.5B-Instruct` Task 1 LoRA adapter and training logs.
   - **Exact file/evidence needed:** `models/task1_adapter/adapter_config.json`, `adapter_model.safetensors`, `results/metrics/task1_training/training_summary.json`.
   - **Recommended action:** Execute `notebooks/task1_qlora_training.ipynb` in Google Colab on a CUDA GPU.
   - **Dependencies:** P0.2.
   - **Expected output:** Saved unmerged Task 1 adapter and recorded train/eval loss.
   - **Verification method:** `evaluate_task1.check_finetuned_adapter_ready()` returns `True`.

2. **P1.2 — Evaluate Neural Baselines & Fine-Tuned Task 1 Model**
   - **Phase:** 6, 9
   - **Missing requirement:** Exact-match accuracy, coverage, abstention, and error analysis for `Qwen2.5-1.5B-Instruct` base, `Qwen2.5-7B-Instruct`, and Task 1 LoRA on MeDAL `internal_test` + Indian 100.
   - **Exact file/evidence needed:** `results/metrics/task1_evaluation/eval_<ts>/task1_comparison_results.csv` and `task1_error_analysis.csv`.
   - **Recommended action:** Run `python evaluation/evaluate_task1.py --run-models` and `python evaluation/analyze_task1_errors.py --eval-dir <dir>` on GPU.
   - **Dependencies:** P1.1.
   - **Expected output:** Populated comparison table and per-model prediction CSVs.
   - **Verification method:** All 4 models show measured accuracy/coverage in `task1_evaluation_summary.json`.

3. **P1.3 — Task 2 QLoRA Training & Evaluation (Conditional on P0.3 `READY`)**
   - **Phase:** 12, 13 (Roadmap 12–13)
   - **Missing requirement:** `src/prepare_task2_training.py`, `training/train_task2.py`, `notebooks/task2_qlora_training.ipynb`, `models/task2_adapter/`, and Task 2 evaluation metrics.
   - **Exact file/evidence needed:** `models/task2_adapter/` weights + `results/metrics/task2_metrics.json`.
   - **Recommended action:** Implement and run Task 2 QLoRA training and evaluation **only after** P0.3 achieves `READY` and `data/splits/task2/` exists.
   - **Dependencies:** P0.3 (`READY` status strictly required).
   - **Expected output:** Saved Task 2 adapter, readability, fact-preservation, and Bengali human-review metrics.
   - **Verification method:** `docs/training_task2.md` and `docs/task2_evaluation.md` populated with actual run metrics.

4. **P1.4 — Neural Safety Evaluation & 8 GB GPU VRAM Verification**
   - **Phase:** 14, 16 (Roadmap 14 & 16)
   - **Missing requirement:** Live neural model safety pass/fail counts and measured peak VRAM (`<= 8192 MB`) + tokens/sec.
   - **Exact file/evidence needed:** Updated `results/metrics/safety_test_results.json`, `results/metrics/deployment_8gb_report.json`, and `results/metrics/final_benchmark.json`.
   - **Recommended action:** Run `python evaluation/safety_tests.py` and `python evaluation/final_benchmark.py` on an 8 GB+ CUDA GPU with local base weights and adapters.
   - **Dependencies:** P1.1 (and P1.3 if Task 2 ready).
   - **Expected output:** `PASS`/`FAIL` 8 GB VRAM status and measured latency/tokens-per-second.
   - **Verification method:** `deployment_8gb_report.json` shows `overall_8gb_verification_status == "MEASURED"`.

---

### P2 — Documentation & Submission Improvements

1. **P2.1 — Independent Clinician Validation of Indian 100-Item Test Set**
   - **Phase:** 4
   - **Missing requirement:** Clinician sign-off on `indian_abbreviation_test_100.csv` (especially the 11 `review_required.csv` items).
   - **Exact file/evidence needed:** Updated `verification_status` and clinician review log.
   - **Recommended action:** Have a qualified clinician review `indian_abbreviation_test_100.csv`.
   - **Dependencies:** None.
   - **Expected output:** Clinician-validated evaluation benchmark.
   - **Verification method:** `python src/validate_indian_abbreviation_test.py` passes with updated audit log.

2. **P2.2 — Update Final Report & Export Submission PDF**
   - **Phase:** 17
   - **Missing requirement:** Final measured GPU/Colab numbers in `final_research_report.md` and exported `submission/final_research_report.pdf`.
   - **Exact file/evidence needed:** `submission/final_research_report.pdf` (<= 4 pages).
   - **Recommended action:** Update `docs/report/final_research_report.md` and `submission/evaluation_summary.md` after P1.2/P1.4, then run `pandoc docs/report/final_research_report.md -o submission/final_research_report.pdf`.
   - **Dependencies:** P1.2, P1.4.
   - **Expected output:** Complete PDF report in `submission/`.
   - **Verification method:** Confirm PDF exists, is <= 4 pages, and `submission/submission_manifest.json` is updated.

---

## 3. Single Recommended Next Action
**Download the MeDAL dataset into `data/raw/meDAL/`** from Zenodo (`https://zenodo.org/record/4482922`) or Hugging Face (`McGill-NLP/medal`).

*(Why this single action first: it is the root P0 blocker with zero dependencies that unlocks Phase 3 cleaning, Phase 5 splitting, Phase 8 Task 1 QLoRA training, and Phase 9 Task 1 evaluation.)*

---

## 4. Acceptance Criteria (Before Final Submission)
- `data/splits/task1/{train,validation,internal_test}.csv` exist with `0` contamination overlap.
- `models/task1_adapter/` contains trained weights and `results/metrics/task1_evaluation/` contains measured metrics for all 4 Task 1 models.
- `results/metrics/deployment_8gb_report.json` records measured peak VRAM (`<= 8192 MB`) on a CUDA GPU.
- `submission/final_research_report.pdf` is exported (<= 4 pages) and `python -m unittest discover -s tests -v` passes with `0` failures.
