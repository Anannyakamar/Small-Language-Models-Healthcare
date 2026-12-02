# Local Model Environment Readiness Report — HealthcareSLM

**Target Base Model:** `Qwen/Qwen2.5-1.5B-Instruct`  
**Official Repository:** https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct  
**Licence:** Apache License 2.0  

---

## 1. Model Directory Inspection
- `models/base/Qwen2.5-1.5B-Instruct/`: **Empty** (`0` files)
- `models/task1_adapter/`: **Empty** (`0` files)
- `models/task2_adapter/`: **Empty** (`0` files)

## 2. Observed Hardware & OS Details
- **Operating System:** `Windows-10-10.0.26300-SP0`
- **CPU:** `16` logical cores
- **System RAM:** `15.4 GB`
- **Available Disk Space:** `68.7 GB`
- **CUDA GPU:** **Unavailable** (`cuda_available: false`, `gpu_name: none`, `gpu_vram_gb: 0.0`, `cuda_version: unavailable`)

## 3. Software & Dependency Compatibility
| Package | Observed Version | Compatibility with `Qwen2.5-1.5B-Instruct` |
|---|---|---|
| **Python** | `3.11.9` | Compatible (`>= 3.10`) |
| **PyTorch** | `2.7.1+cpu` | CPU-only; CUDA GPU inference/QLoRA unavailable locally |
| **Transformers** | `4.41.1` | Compatible (`Qwen2.5` requires `>= 4.37.0`) |
| **huggingface_hub** | `0.34.3` | Compatible for local snapshot download |
| **sentencepiece** | `0.2.0` | Installed |
| **peft** | `not_installed` | **Required** before loading Task 1 / Task 2 LoRA adapters |
| **accelerate** | `not_installed` | Recommended for `device_map="auto"` loading |
| **bitsandbytes** | `not_installed` | **Required** for 4-bit NF4 QLoRA (requires CUDA GPU) |

## 4. Storage Estimate & Recommended Download / Loading Approach
- **Estimated Model Storage Requirement *(Estimate)*:** **~3.0–3.2 GB** on disk for `Qwen/Qwen2.5-1.5B-Instruct` weights (`safetensors` in 16-bit) and tokenizer files. With `68.7 GB` free disk space, storage is sufficient.
- **Recommended Download Approach (When Approved):**
  Use `huggingface_hub.snapshot_download(repo_id="Qwen/Qwen2.5-1.5B-Instruct", local_dir="models/base/Qwen2.5-1.5B-Instruct")` on a network-enabled terminal, then switch back to `HF_HUB_OFFLINE=1` for offline inference.
- **Recommended Loading Approach:**
  - **Local CPU (current machine):** Load with `torch_dtype=torch.float32` (or `bfloat16` if supported by CPU ops) and `device_map=None` / `"cpu"` (since `accelerate` is not installed, `device_map="auto"` requires `pip install accelerate`).
  - **CUDA GPU (Colab / 8 GB GPU target):** Load with 4-bit NF4 (`configs/quantization_config.yaml`) + `peft` + `accelerate` + `bitsandbytes`.

## 5. Local Inference Feasibility Assessment
- **CPU Inference:** **Feasible for small-scale functional testing** (`15.4 GB` RAM can hold the 1.5B model in `float16`/`bfloat16` ~3 GB or `float32` ~6 GB, though generation latency will be slow).
- **4-bit QLoRA / 8 GB GPU Inference:** **Not feasible locally** (`cuda_available: false`, `bitsandbytes` and `peft` not installed); requires a CUDA GPU environment such as Google Colab or a local NVIDIA GPU.
- **LoRA Adapter Loading:** Requires `pip install peft` locally once trained adapters exist.
