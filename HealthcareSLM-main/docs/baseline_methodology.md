# Baseline Methodology & Reproducibility — HealthcareSLM

**Phase:** Phase 6 — Baseline Model Development and Evaluation  
**Random Seed:** `42`  

---

## 1. Three Required Baselines

| Baseline | Name | Model / Approach | Licence | Fine-Tuned? |
|---|---|---|---|---|
| **Baseline 1** | Base Small Model | `Qwen/Qwen2.5-1.5B-Instruct` (`revision: main`) | Apache License 2.0 | No |
| **Baseline 2** | Larger Open Instruction Model | `Qwen/Qwen2.5-7B-Instruct` (`revision: main`) | Apache License 2.0 | No |
| **Baseline 3** | Deterministic No-Model Baseline | Rule-based dictionary + context patterns (`src/baselines/task1_rule_based.py`) | Project Code | N/A |

## 2. Generation Settings (Deterministic)
- `do_sample: false`
- `temperature: 0.0`
- `top_p: 1.0`
- `max_new_tokens_task1: 48`
- `max_new_tokens_task2: 384`
- `random_seed: 42`

Prompts are defined in `configs/baseline_config.yaml` and kept identical across Baseline 1 and Baseline 2. Prompts are **never** tuned on the final test set.

## 3. Evaluation Methodology
- **Task 1 (Clinical Abbreviation Resolution):**
  - Metrics: exact-match accuracy (normalized), correct count, incorrect count, uncertain count.
  - Datasets: MeDAL held-out `internal_test.csv` (when available) and the locked 100-item Indian test set (`data/annotations/indian_abbreviations/indian_abbreviation_test_100.csv`), reported separately.
  - For the Indian test set, `89` reference-verified items and `11` `Review required` items are both scored and reported transparently without silently excluding difficult items.
- **Task 2 (Simplifying Discharge Instructions & Bengali Translation):**
  - Metrics: English Flesch-Kincaid Grade Level, numerical/unit/route/frequency/duration preservation, medication name preservation, omission & hallucination rates, and Bengali human-review status.
  - **Limitation:** No reviewed, aligned Task 2 evaluation dataset exists yet; therefore quantitative Task 2 baseline scores are marked `not_measured`.

## 4. Hardware Environment Observed
- **OS:** `Windows-10-10.0.26300-SP0`
- **Python:** `3.11.9`
- **CPU:** `16` logical cores
- **PyTorch:** `2.7.1+cpu` (no CUDA GPU in local workspace)
- **Transformers:** `4.41.1`
- **Accelerate / bitsandbytes:** Not installed locally (4-bit QLoRA/NF4 inference requires a CUDA GPU environment such as Google Colab).

## 5. Reproduction Instructions
```bash
# Run Task 1 evaluation (executes Baseline 3 immediately; runs Baseline 1/2 if --run-models is passed with local weights/GPU)
python evaluation/evaluate_task1.py

# Run Task 2 evaluation (reports missing aligned evaluation data honestly)
python evaluation/evaluate_task2.py
```
