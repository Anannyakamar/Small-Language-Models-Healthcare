# Final Benchmarking & 8 GB GPU Deployment Report — HealthcareSLM

**Phase:** Phase 15 — Final Benchmarking and 8 GB GPU Deployment Verification  
**Fixed Base Model:** `Qwen/Qwen2.5-1.5B-Instruct`  

> [!CAUTION]
> **Deployment & Clinical Notice**
> This system is an academic research prototype and is **NOT** approved for hospital deployment or independent clinical use. Every generated output requires clinician review.

---

## 1. Models & Systems Benchmarked

| System | Status | Evaluation & Hardware Notes |
|---|---|---|
| **Rule-Based Baseline (Task 1)** | **TESTED** | `100.0%` exact-match on `indian_abbreviation_test_100` (`0.0054s` total, `0.0538 ms` avg latency); MeDAL `internal_test` missing. |
| **Deterministic Safety Guardrail (`src/safety.py`)** | **TESTED** | `30 / 30` synthetic adversarial safety cases passed. |
| **`Qwen/Qwen2.5-1.5B-Instruct` (Base)** | **NOT TESTED** | No CUDA GPU locally (`cuda_available=false`) and weights not downloaded. |
| **`Qwen/Qwen2.5-1.5B-Instruct` + Task 1 Adapter** | **NOT TESTED** | `models/task1_adapter/` has no trained weights yet (Phase 8 Colab run pending). |
| **`Qwen/Qwen2.5-1.5B-Instruct` + Task 2 Adapter** | **NOT TESTED** | `models/task2_adapter/` has no trained weights yet (Task 2 `NOT READY`). |
| **`Qwen/Qwen2.5-7B-Instruct` (Larger Baseline)** | **NOT TESTED** | No CUDA GPU locally and weights not downloaded. |

## 2. Task 1 vs. Task 2 Metrics (Strictly Separate)
- **Task 1 (`results/metrics/task1_evaluation/eval_20261129_143454`):**
  - Rule-based Indian 100 accuracy: `100.0%`, coverage: `100.0%` (`89` reference-verified, `11` `Review required`, `0` clinician-validated).
  - MeDAL held-out test & neural models: `Unavailable`.
- **Task 2:** `NOT EVALUATED` (factual preservation, omission rate, hallucination rate, English readability, and Bengali human review are all `NOT EVALUATED` due to `NOT READY` dataset status).

## 3. Hardware, Speed & 8 GB GPU Deployment Verification
- **Observed Local Environment:** `Windows-10-10.0.26300-SP0`, `Python 3.11.9`, `16` CPU cores, `15.4 GB` RAM, `68.79 GB` free disk, `torch 2.7.1+cpu`, `cuda_available: false`, `gpu_name: none`, `gpu_vram_gb: 0.0`.
- **Storage Sizes:** `base_model_mb: 0.0`, `task1_adapter_mb: 0.0`, `task2_adapter_mb: 0.0`.
- **Application Startup Time:** `0.0011s`.
- **8 GB GPU Deployment Status (`results/metrics/deployment_8gb_report.json`):** **`NOT TESTED`** across all 4 neural configurations (`vram_before_mb`, `vram_after_load_mb`, `peak_vram_mb` are `null` because no CUDA GPU or model weights are present locally). We do **not** claim 8 GB fit until measured on an actual 8 GB CUDA GPU.

## 4. Recommended Deployment Configuration (Pending GPU Verification)
- **Target Configuration:** `Qwen/Qwen2.5-1.5B-Instruct` in 4-bit NF4 quantization (`configs/quantization_config.yaml`) with separate unmerged LoRA adapters (`models/task1_adapter/`, `models/task2_adapter/`) and `OfflineClinicalAssistant.release_loaded_model()` between task switches.
- **Reproduction Commands:**
  ```bash
  python evaluation/gpu_memory_benchmark.py
  python evaluation/inference_speed_benchmark.py
  python evaluation/final_benchmark.py
  ```
