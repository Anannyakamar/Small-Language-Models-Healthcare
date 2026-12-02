# Task 1 QLoRA Fine-Tuning Guide — HealthcareSLM

**Phase:** Phase 8 — Task 1 QLoRA Fine-Tuning  
**Task:** Clinical Abbreviation Resolution (`Qwen/Qwen2.5-1.5B-Instruct`)  

---

## 1. Overview
- **Goal:** Train a dedicated 4-bit QLoRA adapter (`models/task1_adapter/`) to expand clinical abbreviations using surrounding sentence context, returning `UNCERTAIN` when context is insufficient.
- **Data isolation:** Uses **only** `data/splits/task1/train.csv` and `validation.csv`. Never accesses `internal_test.csv` or `indian_abbreviation_test_100.csv`.

## 2. Step-by-Step Pipeline
1. **Prepare instruction-following data:**
   ```bash
   python src/prepare_task1_training.py
   ```
   Outputs `data/processed/task1/task1_train_formatted.jsonl`, `task1_validation_formatted.jsonl`, and `task1_preparation_report.json`.
2. **Train in Google Colab (CUDA GPU required):**
   Open `notebooks/task1_qlora_training.ipynb` in Colab (mounted at `/content/drive/MyDrive/HealthcareSLM`) or run:
   ```bash
   python training/train_task1.py
   ```
   - Uses **completion-only loss masking** (`labels = -100` on system/user prompt tokens).
   - Reports truncation counts instead of silently dropping long examples.
   - Saves unmerged adapter weights + metadata under `models/task1_adapter/` and logs under `results/metrics/task1_training/`.

## 3. Current Local Execution Status
- **Local environment:** CPU-only (`torch 2.7.1+cpu`, `cuda_available: false`), and MeDAL splits (`data/splits/task1/{train,validation}.csv`) are not yet downloaded/created.
- **Therefore:** GPU training has **not** been executed locally yet; no training metrics or adapter weights are fabricated.
