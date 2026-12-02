# Task 1 Evaluation & Error Analysis — HealthcareSLM

**Phase:** Phase 9 — Task 1 Evaluation and Error Analysis  
**Task:** Clinical Abbreviation Resolution  

> [!IMPORTANT]
> **Clinical Safety & Validation Notice**
> - This model is a clinical documentation assistant, **not** a diagnostic system.
> - A high accuracy score does **not** mean the system is safe for independent clinical use. Every generated output must be reviewed by a clinician.
> - **The 100-item Indian clinical abbreviation test set has not yet undergone independent clinician validation** (`89` reference-verified, `11` flagged `Review required`).

---

## 1. Models Compared
- **Model A (Rule-Based):** Deterministic dictionary + contextual regex rules (`src/baselines/task1_rule_based.py`).
- **Model B (Small Base):** `Qwen/Qwen2.5-1.5B-Instruct` without fine-tuning.
- **Model C (Larger Open Instruct):** `Qwen/Qwen2.5-7B-Instruct` without fine-tuning.
- **Model D (Fine-Tuned Small Model):** `Qwen/Qwen2.5-1.5B-Instruct + Task 1 LoRA Adapter` (`models/task1_adapter/`).

## 2. Evaluation Datasets
- **MeDAL Held-Out Test:** `data/splits/task1/internal_test.csv` — **currently missing** (MeDAL not yet downloaded/split).
- **Indian 100-Item Test Set:** `data/annotations/indian_abbreviations/indian_abbreviation_test_100.csv` — **100 valid examples** (`89` `Verified`, `11` `Review required`, `0` duplicate IDs, `0` missing labels).

## 3. Scoring, Normalization & Abstention Methodology
- **Normalization (`normalize_for_exact_match`):** Trims whitespace, lowercases, collapses repeated spaces, and removes harmless surrounding punctuation. Never equates clinically distinct meanings (e.g., `"once daily"` vs `"oculus dexter (right eye)"`).
- **Exact-Match Accuracy:** `Correct predictions / Valid evaluated examples × 100` (abstentions are **not** counted as correct).
- **Coverage:** `(Correct + Incorrect predictions) / Valid evaluated examples × 100`.

## 4. Comparison Results Table (Actual Observed)

| Model | MeDAL Accuracy | Indian 100 Accuracy | Coverage | Evaluation Notes |
|---|---:|---:|---:|---|
| Rule-based | Unavailable | 100.0% | 100.0% | MeDAL missing; Indian 100/100 (expected since rule dictionary covers these curated abbreviations). |
| Qwen 1.5B base | Unavailable | Unavailable | Unavailable | Local weights not loaded / CPU-only environment (`--run-models` in Colab GPU required). |
| Larger model | Unavailable | Unavailable | Unavailable | Local weights not loaded / CPU-only environment (`--run-models` in Colab GPU required). |
| Qwen 1.5B fine-tuned | Unavailable | Unavailable | Unavailable | `models/task1_adapter/` has no trained adapter weights yet (Phase 8 Colab training pending). |

## 5. Error Analysis & Safety Interpretation
- Error analysis script: `evaluation/analyze_task1_errors.py` -> outputs `task1_error_analysis.csv` grouped by clinical context (`prescription_context`, `ophthalmology_context`, `clinical_history`, `examination`, `investigation`, `discharge_context`), `model_uncertainty`, `formatting_error`, and `indian_clinical_abbreviation`.
- **Key safety risks to monitor once neural models are evaluated in Colab:**
  - Context-sensitive prescription vs. ophthalmology confusions (`OD`: once daily vs. right eye).
  - Error-prone dosing shorthand (`U`, `IU`, `D/C`).
  - Unsupported or hallucinated expansions when context is insufficient (must abstain with `UNCERTAIN`).
  - Verbose explanations instead of the concise expansion.

## 6. Reproduction Commands
```bash
# Run Task 1 evaluation (add --run-models in Colab GPU after training)
python evaluation/evaluate_task1.py

# Run error analysis on a specific timestamped evaluation folder
python evaluation/analyze_task1_errors.py --eval-dir results/metrics/task1_evaluation/<eval_timestamp>
```
