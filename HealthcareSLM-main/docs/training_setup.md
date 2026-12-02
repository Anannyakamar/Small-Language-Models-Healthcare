# Model Configuration & Training Setup — HealthcareSLM

**Phase:** Phase 7 — Model Configuration and Training Preparation  
**Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (`revision: main`, **Apache License 2.0**)  

---

## 1. Why `Qwen/Qwen2.5-1.5B-Instruct` Was Selected
- **Parameter budget:** At 1.5B parameters, 4-bit NF4 quantization enables fine-tuning on a free/low-cost Colab GPU and local inference within an 8 GB VRAM budget (once measured on target GPU hardware).
- **Multilingual tokenizer:** Qwen2.5 uses a BPE tokenizer supporting English and Bengali text without switching models.
- **Permissive open licence:** Released under **Apache License 2.0** (https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).

## 2. Hardware Requirements & Local Environment
- **Target training environment:** Google Colab (T4 16 GB or similar CUDA GPU).
- **Target inference environment:** Local 8 GB GPU (memory usage must be measured before claiming fit).
- **Local environment observed (`results/metrics/hardware_report.json`):**
  - OS: `Windows-10-10.0.26300-SP0`, Python `3.11.9`, CPU `16` cores, RAM `15.4 GB`, Free Disk `67.94 GB`
  - PyTorch `2.7.1+cpu` (`cuda_available: false`, `gpu_name: none`)
  - `transformers: 4.41.1`, `sentencepiece: 0.2.0`
  - `datasets`, `accelerate`, `peft`, `trl`, `bitsandbytes`: **not installed locally**

## 3. 4-bit QLoRA & Quantization Explained
- **NF4 (`bnb_4bit_quant_type: nf4`):** 4-bit NormalFloat quantization designed for normally distributed neural network weights.
- **Double Quantization (`bnb_4bit_use_double_quant: true`):** Quantizes the quantization constants themselves to save ~0.4 bits per parameter.
- **Compute Dtype (`float16`):** Matrix multiplications run in 16-bit floating point (`bfloat16` can be used on Ampere+ GPUs).
- **LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`):** Trains small low-rank adapter matrices on attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and MLP (`gate_proj`, `up_proj`, `down_proj`) layers while keeping the 4-bit base model frozen.
- **Memory-saving training controls:** `gradient_checkpointing: true`, `gradient_accumulation_steps: 8` (Task 1) / `16` (Task 2), and `optim: paged_adamw_8bit`.

## 4. Separate Adapter Storage Strategy
```text
models/
├── base/
│   └── Qwen2.5-1.5B-Instruct/   # Frozen base weights (never committed to Git)
├── task1_adapter/               # LoRA adapter for Clinical Abbreviation Resolution
└── task2_adapter/               # LoRA adapter for Discharge Simplification & Bengali
```
Adapters remain separate from the base model and are not merged in Phase 7.

## 5. Task 1 & Task 2 Training Configurations
- **Task 1 (`configs/training_task1.yaml`):** Points to `data/splits/task1/train.csv` and `validation.csv`. **Status:** `ready_pending_medal_splits`. The 100-item Indian test set is strictly excluded.
- **Task 2 (`configs/training_task2.yaml`):** Points to `data/splits/task2/train.jsonl` and `validation.jsonl` with `completion_only` loss masking. **Status:** `pending_aligned_data` — do not launch training until reviewed English-Bengali aligned examples exist.

## 6. Installation & Hardware Check Commands (Colab GPU)
```bash
# In Google Colab with a CUDA GPU runtime:
pip install -U "transformers>=4.41.0,<5.0.0" "datasets>=2.19.0" "accelerate>=0.30.0" "peft>=0.11.0" "trl>=0.8.6" "bitsandbytes>=0.43.1" "sentencepiece>=0.2.0"

# Verify hardware and library compatibility:
python src/check_hardware.py
```

## 7. Known Risks & Limitations
- Local machine is CPU-only; QLoRA training must be executed in Colab or a CUDA GPU environment.
- Initial hyperparameters (`learning_rate`, `num_train_epochs`, `max_seq_length`) are conservative starting points and must be tuned using validation loss—never on the final test sets.
- Every future model output must undergo clinician review.
