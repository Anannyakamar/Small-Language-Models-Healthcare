# Model Execution Environment Plan — HealthcareSLM

**Project:** HealthcareSLM — An On-Premise Clinical Documentation Assistant  
**Fixed Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (Apache License 2.0)

---

## 1. Hardware Assessment (Observed Local Windows Machine)
- **OS & CPU:** `Windows-10-10.0.26300-SP0` | `AMD Ryzen 7 5800HS with Radeon Graphics` (`16` logical cores)
- **RAM & Disk:** `15.4 GB` total (`4.97 GB` currently available) | `68.76 GB` free on `C:`
- **GPU:** `NVIDIA GeForce RTX 2050` (`4096 MiB` / `4 GB` VRAM, Driver `566.07`, Driver CUDA `12.7`)
- **Current PyTorch:** `2.7.1+cpu` (`torch.cuda.is_available(): False`); `accelerate`, `peft`, `bitsandbytes`, `trl`, `datasets` not installed locally.

## 2. Local Windows vs. Google Colab GPU Comparison

| Dimension | Local Windows (`RTX 2050 4 GB` + `4.97 GB` Free RAM) | Google Colab GPU (`T4 16 GB` / `L4 24 GB`) |
|---|---|---|
| **Base Model Download (~3.0–3.2 GB est.)** | Feasible (`68.76 GB` free disk) | Fast & cached in Colab / Google Drive |
| **4-bit QLoRA Training** | **Not recommended** (4 GB VRAM too tight for optimizer states + activations; Windows `bitsandbytes` setup friction) | **Recommended** (16 GB+ VRAM, Linux CUDA natively supported by `bitsandbytes`) |
| **Neural Evaluation (1.5B + 7B)** | 7B cannot fit in 4 GB VRAM; 1.5B requires CUDA PyTorch + 4-bit NF4 | **Recommended** (16 GB+ VRAM can evaluate both 1.5B and 7B in 4-bit) |
| **Final Offline Inference** | **Target environment** (once CUDA PyTorch + `peft` + `accelerate` + `bitsandbytes` are installed in `.venv` and 4-bit VRAM is measured `<= 4096 MB`) | Not offline/on-premise |

## 3. Recommended Environment by Stage
1. **Base Model Download (for offline demo):** Local Windows (`models/base/Qwen2.5-1.5B-Instruct/`) **after** user approval, AND Colab cache during training.
2. **4-bit QLoRA Training (Task 1, and Task 2 only after `READY`):** **Google Colab CUDA GPU** (`notebooks/task1_qlora_training.ipynb`).
3. **Model Evaluation (Task 1, Baselines 1–2, 8 GB/4 GB VRAM benchmarks):** **Google Colab CUDA GPU** first, followed by local RTX 2050 4-bit measurement.
4. **Final Offline Inference (`src/app.py`):** **Local Windows** inside a dedicated `.venv` with CUDA PyTorch + `HF_HUB_OFFLINE=1`.

## 4. Exact Compatible Dependencies (`configs/environment.yaml`)
- **Python:** `>= 3.10` (local `3.11.9`)
- **PyTorch (CUDA 12.1/12.4 wheel for RTX 2050):** `torch>=2.2.0`
- **Core Stack:** `transformers>=4.41.0,<5.0.0`, `datasets>=2.19.0`, `accelerate>=0.30.0`, `peft>=0.11.0`, `trl>=0.8.6`, `bitsandbytes>=0.43.1`, `sentencepiece>=0.2.0`, `streamlit>=1.35.0`

## 5. Reproducible End-to-End Workflow
1. **Model Download Procedure (Local or Colab):**
   ```python
   from huggingface_hub import snapshot_download
   snapshot_download(
       repo_id="Qwen/Qwen2.5-1.5B-Instruct",
       revision="main",
       local_dir="models/base/Qwen2.5-1.5B-Instruct",
   )
   ```
2. **Training Procedure (Google Colab):**
   - Mount Google Drive at `/content/drive/MyDrive/HealthcareSLM`.
   - Prepare MeDAL splits (`data_cleaning.py` -> `create_dataset_splits.py` -> `prepare_task1_training.py`).
   - Run `notebooks/task1_qlora_training.ipynb` (4-bit NF4, `r=16`, `lora_alpha=32`, `seed=42`, completion-only `-100` masking).
3. **Adapter Export Procedure:**
   - `training/train_task1.py` saves unmerged LoRA weights (`adapter_config.json`, `adapter_model.safetensors`, tokenizer, `experiment_metadata.json`) to `models/task1_adapter/` and logs to `results/metrics/task1_training/`.
   - Copy `models/task1_adapter/` and `results/metrics/` from Google Drive into `C:\GitHub\HealthcareSLM\`.
4. **Local Inference Integration Plan (`src/app.py`):**
   - Create `.venv`, install CUDA-enabled PyTorch + `accelerate` + `peft` + `bitsandbytes`, and verify `torch.cuda.is_available() == True`.
   - With `models/base/Qwen2.5-1.5B-Instruct/` and `models/task1_adapter/` present, `OfflineClinicalAssistant` (`src/offline_inference.py`) automatically switches from Rule-Based fallback to `finetuned_task1_lora` under `HF_HUB_OFFLINE=1`.

## 6. Risks & Limitations
- **4 GB RTX 2050 VRAM:** Tighter than the 8 GB project target; 4-bit NF4 inference must be measured locally before claiming fit.
- **4.97 GB Free System RAM:** Close background applications before loading models locally.
- **Task 2 Blocked:** Task 2 training remains blocked (`NOT READY`, `0/15` human reviews completed).

## 7. Exact Next Action Requiring User Approval
1. **Approve creating a local `.venv` with CUDA-enabled PyTorch + `peft` + `accelerate` + `bitsandbytes` (or approve downloading `Qwen/Qwen2.5-1.5B-Instruct` to `models/base/Qwen2.5-1.5B-Instruct/`)**, and/or
2. **Download MeDAL into `data/raw/meDAL/`** so Task 1 QLoRA training can run in Google Colab.
