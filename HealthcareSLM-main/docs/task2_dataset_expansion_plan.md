# Task 2 Dataset Expansion & Splitting Plan — HealthcareSLM

**Phase:** Phase 10E — Task 2 Human Review Coordination and Dataset Expansion  
**Base Model:** `Qwen/Qwen2.5-1.5B-Instruct`  
**Current Readiness Status:** **NOT READY**

---

## 1. Legitimate Sources for Dataset Expansion

| Source | Official URL | Licence | Permitted Use & Restrictions |
|---|---|---|---|
| **Synthea** | https://github.com/synthetichealth/synthea | Apache License 2.0 | Generate synthetic patient discharge instructions; must be clearly labelled `synthetic`. |
| **MedlinePlus (NLM-authored)** | https://medlineplus.gov/ | Public domain (with attribution) | Use only NLM-authored public-domain text; exclude copyrighted third-party articles (A.D.A.M., ASHP). |
| **CDC / Public-Domain Gov. Health Education** | https://www.cdc.gov/ | Public domain (unless third-party noted) | Patient-facing discharge/care instructions where public-domain status is confirmed. |
| **PLOS Simplification Resources** | https://plos.org/ | CC BY 4.0 | English plain-language biomedical simplification reference (requires attribution). |

> [!CAUTION]
> Never scrape websites against their terms of service, never use real patient records, and never misrepresent synthetic examples as real hospital discharge records.

## 2. Target Dataset Size & Splitting Strategy
- **Do NOT split the current `15` unreviewed examples.**
- **Recommended Pilot-to-Training Target:** `150–300` **fully human-reviewed** examples (balanced across oral medications, inhalers, insulin/injectables, eye/ear drops, wound care, and emergency warning signs), subject to actual reviewer capacity:
  - **Training (~80%):** ~120–240 examples (`data/splits/task2/train.jsonl`)
  - **Validation (~10%):** ~15–30 examples (`data/splits/task2/validation.jsonl`)
  - **Final Held-Out Test (~10%, locked):** ~15–30 examples (`data/splits/task2/internal_test.jsonl`)
- All splits must be grouped by `source_id` using `src/create_dataset_splits.py` and checked for zero overlap with `src/check_data_contamination.py`.
