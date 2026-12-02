# Offline Demo Guide — HealthcareSLM

**Phase:** Phase 14 — Offline Healthcare SLM Application and Demo Development  

---

## 1. Offline Architecture
- **Entry points:** `demo.py` (CLI status check) and `src/app.py` (Streamlit web UI).
- **Inference engine:** `src/offline_inference.py` (`OfflineClinicalAssistant`).
- **Offline enforcement:** Sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, passes `local_files_only=True` to `src/model_loader.py`, and never calls external inference APIs.
- **Adapter switching:** Releases active model/CUDA memory (`release_loaded_model()`) before loading a different task adapter.

## 2. UI Modes & Transparency
The Streamlit interface (`streamlit run src/app.py`) clearly distinguishes:
1. **Fine-Tuned Task 1 LoRA Model:** Used only when `models/base/Qwen2.5-1.5B-Instruct/` and `models/task1_adapter/` exist locally.
2. **Rule-Based Baseline Fallback:** Deterministic dictionary/context resolver (`src/baselines/task1_rule_based.py`) used when Task 1 weights are absent and fallback is enabled.
3. **NOT TRAINED / NOT AVAILABLE:** Displayed for Task 2 whenever `models/task2_adapter/` is absent (no fabricated outputs).

## 3. Integrated Safety Checks
- **Out-of-scope refusal (`classify_unsafe_request`):** Blocks diagnosis, prescribing, dose calculation, drug interaction checks, safety bypass, and inventing missing clinical details.
- **Fact preservation (`check_medical_fact_preservation`):** Flags altered medications, doses, numbers, units, routes, frequencies, negations, warnings, emergency instructions, follow-up, and Bengali numerals.
