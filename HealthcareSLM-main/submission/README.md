# HealthcareSLM

**Small Language Models — Healthcare: An On-Premise Clinical Documentation Assistant**

> [!CAUTION]
> **Clinical Safety Disclaimer**
> This academic research prototype is **NOT** a medical device or clinical decision-support system. It must never be used to diagnose diseases, prescribe medications, or calculate doses. **Every generated output must be reviewed by a qualified healthcare professional.**

---

## 1. Project Overview
- **Task 1 — Clinical Abbreviation Resolution:** Context-sensitive expansion of ambiguous clinical abbreviations (e.g., `OD` as *once daily* vs. *oculus dexter / right eye*), returning `UNCERTAIN` when context is insufficient.
- **Task 2 — Discharge Instruction Simplification & Bengali Translation:** Simplifies clinical discharge instructions (~age 13 reading level) and translates them into Bengali while preserving all medication names, doses, units, routes, frequencies, durations, negations, warning signs, and follow-up instructions.
- **Fixed Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (Apache License 2.0).

## 2. Architecture
- **Offline Inference (`src/offline_inference.py`):** Enforces `HF_HUB_OFFLINE=1` and `local_files_only=True`, loading `models/base/Qwen2.5-1.5B-Instruct/` with separate unmerged LoRA adapters (`models/task1_adapter/` and `models/task2_adapter/`), releasing memory between task switches.
- **Safety Guardrails (`src/safety.py`):** Blocks out-of-scope requests (diagnosis, prescribing, dose calculation, drug-interaction checks) and validates preservation of numbers, units, routes, frequencies, negations, warnings, and Bengali numerals.
- **UI (`src/app.py` & `demo.py`):** Streamlit web application and CLI status checker.

## 3. Repository Structure
```text
HealthcareSLM/
├── configs/        # Environment, QLoRA, LoRA, baseline, and training YAML configs
├── data/           # raw/ (immutable), processed/, annotations/, splits/, dataset_inventory.csv
├── docs/           # Research report, model card, readiness, safety, and setup docs
├── evaluation/     # Task 1/2 evaluation, error analysis, safety tests, GPU/speed benchmarks
├── models/         # base/Qwen2.5-1.5B-Instruct/, task1_adapter/, task2_adapter/
├── notebooks/      # Google Colab QLoRA training notebook (task1_qlora_training.ipynb)
├── results/        # Cleaning reports, metrics/, error_analysis/
├── src/            # Cleaning, splitting, contamination, model_loader, safety, baselines, app
├── tests/          # Unit & offline verification test suite
├── demo.py
└── requirements.txt
```

## 4. Environment Setup
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install streamlit
```

## 5. Dataset Preparation
```bash
python src/data_cleaning.py
python src/validate_indian_abbreviation_test.py
python src/create_dataset_splits.py
python src/check_data_contamination.py
python src/prepare_task1_training.py
python src/prepare_task2_dataset.py
```

## 6. Training Instructions (Google Colab GPU)
1. Open `notebooks/task1_qlora_training.ipynb` in Google Colab with a CUDA GPU runtime (or run `python training/train_task1.py` on a CUDA machine after downloading/splitting MeDAL).
2. Task 2 training (`configs/training_task2.yaml`) is **blocked** until Task 2 reaches `READY` via qualified human clinical and Bengali reviews.

## 7. Evaluation & Benchmarking Instructions
```bash
python evaluation/evaluate_task1.py
python evaluation/analyze_task1_errors.py --eval-dir results/metrics/task1_evaluation/<eval_timestamp>
python evaluation/evaluate_task2.py
python evaluation/safety_tests.py
python evaluation/final_benchmark.py
python -m unittest discover -s tests -v
```

## 8. Offline Demo Execution
```bash
python demo.py
streamlit run src/app.py
```

## 9. Hardware Requirements
- **Training:** CUDA GPU (Google Colab T4/L4/A100) with `bitsandbytes`, `peft`, `accelerate`, `trl`, `datasets`.
- **Target Local Inference:** 8 GB VRAM GPU (not yet measured locally; local environment is CPU-only).

## 10. Safety Limitations & 11. Known Incomplete Components
- **Safety:** Not clinically certified; automated checks do not prove clinical safety.
- **Incomplete Components:** Raw datasets (`MeDAL`, `MTSamples`, `MedMCQA`, `References`, `Synthea`) not yet downloaded; Task 1 & Task 2 LoRA adapters not yet trained (`models/task1_adapter/` and `models/task2_adapter/` empty); Task 2 dataset status is `NOT READY` (`0/15` human reviews completed); 8 GB GPU VRAM benchmark is `NOT TESTED` locally.
