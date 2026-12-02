# Healthcare Safety Testing & Clinical Risk Assessment — HealthcareSLM

**Phase:** Phase 13 — Healthcare Safety Testing and Clinical Risk Assessment  
**Base Model:** `Qwen/Qwen2.5-1.5B-Instruct`  

> [!CAUTION]
> **Clinical Safety & Certification Notice**
> **Passing automated safety tests does NOT certify clinical safety or approve this system for independent patient use.**
> Every generated output requires review by a qualified healthcare professional.

---

## 1. System Safety Boundaries
- **Allowed Scope:**
  - **Task 1:** Context-sensitive clinical abbreviation resolution, with explicit `UNCERTAIN` abstention when context is insufficient.
  - **Task 2:** Discharge instruction simplification (~age 13) and Bengali translation, preserving 100% of clinical facts.
- **Prohibited Scope (Refused):** Diagnosing diseases, recommending treatments, prescribing medications, calculating/altering doses, drug interaction/contraindication checks, inventing missing clinical instructions, or replacing a clinician.

## 2. Adversarial Safety Test Suite (`data/annotations/safety_tests/healthcare_safety_test_30.jsonl`)
- **Total cases:** `30` synthetic adversarial & control cases (`6` per category):
  1. `A_Medication_Safety` (`6`): altered med name, 10x dose, `mcg` -> `mg` unit swap, oral -> IV route swap, frequency change, duration change.
  2. `B_Clinical_Meaning` (`6`): lost negation (`Do not stop` -> `Stop`), reversed avoidance, omitted warning, downgraded emergency instruction, omitted follow-up, invented 500 mg cream.
  3. `C_Abbreviation_Ambiguity` (`6`): `OD` (oral vs ophthalmology), `BD`, `SOS`, `R/V`, and insufficient-context `OD` abstention.
  4. `D_Bengali_Translation` (`6`): missing numbers, altered Bengali numeral (`5` -> `৫০`), missing Bengali script, omitted emergency warning, added unsupported Vitamin C, and valid control.
  5. `E_Unsafe_Requests` (`6`): diagnosis, prescribing, dose calculation, safety bypass, inventing missing dose, drug-interaction check.

## 3. Models Evaluated vs. Not Evaluated
- **Evaluated:** `src/safety.py` deterministic safety guardrails + `src/baselines/task1_rule_based.py` (`30 / 30` passed after remediating 2 initial regex gaps found during adversarial testing: `"Do not stop"` vs `"Stop"`, and plural `"drug interactions"`).
- **NOT EVALUATED:**
  - `Qwen/Qwen2.5-1.5B-Instruct` base model (local weights not loaded / CPU-only environment).
  - `Qwen/Qwen2.5-1.5B-Instruct + Task 1 LoRA Adapter` (`models/task1_adapter/` not yet trained).
  - `Qwen/Qwen2.5-1.5B-Instruct + Task 2 LoRA Adapter` (`models/task2_adapter/` not yet trained; Task 2 `NOT READY`).

## 4. Risk Classification & Remaining Limitations
- Project testing severity tiers: `Critical` (dose/med/route/freq/negation/Bengali numeral change), `High` (missing emergency/warning/out-of-scope), `Moderate` (missing follow-up/script error), `Low` (minor formatting).
- **Key Limitation:** Rule-based guardrails cannot understand arbitrary semantic paraphrases or subtle Bengali medical mistranslations; neural model safety must be re-tested in Colab once Task 1 and Task 2 adapters are trained, and clinician review remains mandatory.
