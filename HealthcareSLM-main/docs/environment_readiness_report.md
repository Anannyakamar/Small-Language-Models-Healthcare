# Environment Readiness Audit Report — HealthcareSLM

**Project:** HealthcareSLM — An On-Premise Clinical Documentation Assistant  
**Target Base Model:** `Qwen/Qwen2.5-1.5B-Instruct`  
**Overall Classification:** **`READY WITH LIMITATIONS`**

---

## 1. Hardware Summary
- **Operating System:** `Windows-10-10.0.26300-SP0`
- **CPU:** `AMD Ryzen 7 5800HS with Radeon Graphics` (`16` logical cores)
- **System RAM:** `15.4 GB` total | **`4.97 GB` currently available**
- **Storage (Drive `C:`):** **`68.76 GB` free** / `248.03 GB` total
- **Dedicated GPU:** **`NVIDIA GeForce RTX 2050`** (`4096 MiB` / `4 GB` dedicated VRAM)

## 2. GPU / CUDA & Driver Status
- **NVIDIA Driver:** `566.07` (`nvidia-smi` reports Driver CUDA `12.7`)
- **PyTorch CUDA Status:** **`torch.cuda.is_available(): False`** (`torch.version.cuda: None`) because the CPU-only build (`torch 2.7.1+cpu`) is installed.

## 3. Software & Dependency Summary
- **Python:** `3.11.9` (`C:\Users\Anannya Kamar\AppData\Local\Programs\Python\Python311\python.exe`)
- **Virtual Environment:** `False` (global Python installation)

| Package | Installed Version | Status |
|---|---|---|
| `torch` | `2.7.1+cpu` | CPU-only (needs CUDA build for RTX 2050) |
| `transformers` | `4.41.1` | Compatible (`Qwen2.5` needs `>= 4.37.0`) |
| `streamlit` | `1.35.0` | Installed |
| `sentencepiece` | `0.2.0` | Installed |
| `accelerate` | `NOT_INSTALLED` | Missing |
| `peft` | `NOT_INSTALLED` | Missing (required for LoRA adapters) |
| `bitsandbytes` | `NOT_INSTALLED` | Missing (required for 4-bit NF4 quantization) |

## 4. Model Download & Storage Readiness
- **Existing Weights under `models/`:** `0` files.
- **Estimated Disk Space Needed *(Estimate)*:** **~3.0–3.2 GB** for `Qwen/Qwen2.5-1.5B-Instruct` (16-bit `safetensors` + tokenizer).
- **Download Readiness:** **Ready** (`68.76 GB` free disk space on `C:` easily accommodates ~3.2 GB).

## 5. Inference Readiness & Practicality
- **CPU Inference:** **Impractical / high OOM risk** right now. Available RAM is `4.97 GB`, whereas `float32` CPU loading of a 1.5B model requires ~6 GB RAM (causing heavy disk paging or failure) and slow generation.
- **GPU Inference (RTX 2050, 4 GB VRAM):** **Not currently usable** with `torch 2.7.1+cpu`. Even after installing CUDA PyTorch, 16-bit weights (~3.1 GB) leave minimal room for KV cache inside 4 GB VRAM; **4-bit NF4 quantization** (~1.0–1.5 GB weights, *estimate*) is recommended for 4 GB VRAM inference, while QLoRA **training** should remain in Google Colab (16 GB+ T4/L4).

## 6. Risks & Recommendations
1. **Create a dedicated `.venv`** instead of installing into global Python.
2. **Install CUDA-enabled PyTorch** (matching CUDA 12.x) plus `accelerate`, `peft`, and `bitsandbytes` if you want local 4-bit GPU inference on your RTX 2050.
3. **Free up system RAM** (close heavy browser/background apps) before attempting any local model loading.
4. **Keep QLoRA training in Google Colab** because 4 GB VRAM on the RTX 2050 is below the 8 GB target and too small for comfortable QLoRA fine-tuning.
