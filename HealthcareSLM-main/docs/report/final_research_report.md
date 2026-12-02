# Small Language Models — Healthcare: An On-Premise Clinical Documentation Assistant

**Course / Academic Project Final Research Report**  
**Fixed Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (Apache License 2.0)  
**Target Deployment:** Fully Offline / On-Premise (`<= 8 GB` GPU VRAM target)

---

## A. Abstract
This project develops the software architecture, data governance, safety guardrails, and evaluation framework for an on-premise clinical documentation assistant built around **`Qwen/Qwen2.5-1.5B-Instruct`** with separate 4-bit QLoRA adapters for two tasks: **(1) Task 1 — Clinical Abbreviation Resolution** and **(2) Task 2 — Discharge Instruction Simplification (~age 13 reading level) and Bengali Translation**. Across Phases 1–15, we implemented end-to-end data cleaning, contamination prevention, a 100-item synthetic Indian clinical abbreviation test set, a 15-item synthetic Task 2 pilot dataset, a 30-case adversarial safety suite (`30/30` guardrail & rule-based pass), an offline Streamlit application, and 41 unit tests (`40` passed, `1` optional live-download skipped). Because raw datasets (MeDAL) have not been downloaded locally, Task 2 human clinical/Bengali reviews remain `pending_review` (`NOT READY`), and the local environment is CPU-only, QLoRA fine-tuning and neural 8 GB GPU VRAM measurements are **`NOT EVALUATED`**.

## B. Introduction
Clinical documentation frequently contains ambiguous abbreviations (e.g., `OD` meaning *once daily* in oral prescriptions vs. *oculus dexter / right eye* in ophthalmology) and dense discharge instructions that patients struggle to understand. Cloud-based large language models pose privacy, latency, and cost barriers for hospitals. Small language models (`1.5B` parameters) quantized to 4-bit NF4 offer a promising path toward **on-premise, offline** documentation assistance—provided strict safety guardrails and clinician oversight are enforced.

## C. Dataset Work
| Dataset / Artifact | Source & Licence | Status | Role & Human Review |
|---|---|---|---|
| **MeDAL** | Zenodo / McGill-NLP (MIT code; NLM text terms) | `Not downloaded` (`0` rows) | Primary Task 1 training & internal test |
| **Indian 100-Item Test** | Synthetic (`data/annotations/indian_abbreviations/`) | `100` rows (`89` ref-verified, `11` `Review required`) | Locked Task 1 evaluation; **not clinician-validated** |
| **Task 2 Pilot** | Synthetic AI-generated (`CC0-1.0`, `2026-11-29`) | `15` candidates, `0` accepted, **`NOT READY`** | `0/15` clinical & Bengali reviews completed |
| **Safety Test Suite** | Synthetic (`healthcare_safety_test_30.jsonl`) | `30` adversarial & control cases | Guardrail verification only |
| **MTSamples / MedMCQA / Refs** | Public portals (`docs/dataset_sources.md`) | `Not downloaded` | Supporting terminology / reference only |

Raw files under `data/raw/` are immutable; `src/data_cleaning.py` preserves invalid rows in separate review files, `src/create_dataset_splits.py` uses seed `42` with group-based splitting (`GroupShuffleSplit`), and `src/check_data_contamination.py` checks exact, normalized, and character 4-gram TF-IDF (`>= 0.85`) overlaps.

## D. Methodology
- **Base Model & Quantization:** `Qwen/Qwen2.5-1.5B-Instruct` (`revision: main`, Apache 2.0) configured for 4-bit NF4 double quantization (`float16` compute dtype) in `configs/quantization_config.yaml`.
- **Separate LoRA Adapters:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05` targeting attention and MLP projections (`models/task1_adapter/` and `models/task2_adapter/`), with completion-only loss masking (`-100` on prompt tokens) and `paged_adamw_8bit`.
- **Training Environment:** Configured for Google Colab CUDA GPU (`notebooks/task1_qlora_training.ipynb`); local machine is CPU-only (`torch 2.7.1+cpu`).

## E. Baselines & F. Evaluation

| System | MeDAL Exact-Match | Indian 100 Accuracy | Coverage | Task 2 Metrics | Status / Notes |
|---|---:|---:|---:|---:|---|
| **Rule-Based (Model A)** | `NOT AVAILABLE` | `100.0%` (`100/100`) | `100.0%` | N/A | Expected on curated dictionary; unvalidated Indian set |
| **`Qwen2.5-1.5B-Instruct` Base (B)** | `NOT EVALUATED` | `NOT EVALUATED` | `NOT EVALUATED` | `NOT EVALUATED` | No local weights / CPU-only |
| **`Qwen2.5-7B-Instruct` Larger (C)** | `NOT EVALUATED` | `NOT EVALUATED` | `NOT EVALUATED` | `NOT EVALUATED` | No local weights / CPU-only |
| **`Qwen2.5-1.5B` + Task 1 LoRA (D)** | `NOT EVALUATED` | `NOT EVALUATED` | `NOT EVALUATED` | N/A | Phase 8 Colab training pending |
| **`Qwen2.5-1.5B` + Task 2 LoRA** | N/A | N/A | N/A | `NOT EVALUATED` | Phase 11 blocked (Task 2 `NOT READY`) |

- **Task 2 Metrics (Readability, Fact Preservation, Omission, Hallucination, Bengali Review):** All **`NOT EVALUATED`** because Task 2 has `0` human-approved aligned examples.
- **Safety Evaluation (`evaluation/safety_tests.py`):** `30 / 30` deterministic guardrail & rule-based cases passed (`0` failures after fixing `"Do not stop"` negation and plural `"drug interactions"`). Neural models remain `NOT EVALUATED`.

## G. Efficiency & 8 GB Deployment Verification
- **Observed Local Hardware:** Windows 10, Python `3.11.9`, `16` CPU cores, `15.4 GB` RAM, `68.79 GB` free disk, `cuda_available: false`.
- **Speed:** App startup `0.0011s`; Rule-based Task 1 `0.0054s` for 100 items (`0.0538 ms`/example).
- **8 GB GPU Fit (`results/metrics/deployment_8gb_report.json`):** **`NOT TESTED`** across all 4 neural configurations (`peak_vram_mb: null`). Offline enforcement (`HF_HUB_OFFLINE=1`, `local_files_only=True`) and adapter routing are verified via `tests/test_offline_app.py`.

## H. Safety & Limitations
- **Clinical Boundaries:** The system refuses diagnosis, prescribing, dose calculation, drug-interaction checks, safety bypass, and inventing clinical details.
- **Key Risks:** Ambiguous abbreviations (`OD`, `U`, `IU`, `D/C`), medication/dose/negation drift, Bengali translation errors, unvalidated Indian test items, and lack of clinical certification. **Every output requires clinician review.**

## I. Conclusion & Future Work
All code, safety guardrails, offline Streamlit UI, reproducible configs, and 41 unit tests are complete. Completing the academic deliverable requires: (1) downloading MeDAL and running Task 1 QLoRA training/evaluation in Google Colab, (2) completing human clinical & Bengali reviews and expanding Task 2 data before Task 2 training, and (3) measuring actual peak VRAM on an 8 GB CUDA GPU.
