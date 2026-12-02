# Data Splitting & Contamination Prevention — HealthcareSLM

**Phase:** Phase 5 — Dataset Splitting and Contamination Prevention  
**Random Seed:** `42`  

---

## 1. Why the Data Is Split
Splitting data into **training (80%)**, **validation (10%)**, and **internal test (10%)** ensures that:
- The model learns patterns from the **training** set.
- Hyperparameters and checkpoints are tuned only on the **validation** set.
- **Internal test** and the **100-item Indian clinical abbreviation test set** measure genuine generalization without memorization.

## 2. Why 80 / 10 / 10 Proportions Are Used
- **80% Training** gives the 1.5B parameter QLoRA model sufficient examples to learn clinical context.
- **10% Validation** provides a reliable signal for early stopping and checkpoint selection.
- **10% Internal Test** reserves an unseen in-domain benchmark alongside the external Indian test set.

## 3. How Group Separation Works
- When a source/document/article identifier (such as `abstract_id`, `document_id`, `pmid`, or `source_id`) is present, `src/create_dataset_splits.py` uses `GroupShuffleSplit` so all sentences from the same document stay in **only one** split.
- If no group identifier is available, the script falls back to `StratifiedShuffleSplit` (preserving label distribution where rare-class counts permit) or `ShuffleSplit`, and explicitly logs that sentence-level leakage remains possible.

## 4. Why the Indian 100-Item Test Set Is Locked
- `data/annotations/indian_abbreviations/indian_abbreviation_test_100.csv` (`100` synthetic examples: `89` reference-verified, `11` flagged `Review required`) is reserved **strictly for final evaluation**.
- Its SHA-256 hash and record count are recorded in `data/splits/split_manifest.json`.
- It is **never** included in `data/splits/`, never used for training, validation, prompt tuning, or data augmentation.

## 5. Task 2 Plan (Aligned Discharge Instructions & Bengali Translation)
- **Current status:** No genuine aligned Task 2 dataset (original clinical instruction + simplified English + Bengali translation + `source_id` + `verification_status`) exists yet under `data/processed/task2/`, so no empty or fabricated splits were created.
- **Next steps for Task 2 data:**
  1. Manually curate candidate discharge/patient-instruction texts from verified public sources (e.g., MTSamples `Discharge Summary` / `Consultations` or Synthea synthetic summaries).
  2. Author plain-English rewrites (~age 13 reading level) preserving all medication names, doses, units, routes, frequencies, durations, warning signs, and follow-up instructions.
  3. Translate into Bengali and have a competent Bengali speaker with clinical knowledge review every example before splitting 80/10/10 by `source_id`.

## 6. How Contamination Is Checked & Remaining Limitations
- `src/check_data_contamination.py` checks for:
  1. **Exact duplicates** across splits.
  2. **Normalized duplicates** (Unicode NFC + collapsed whitespace, preserving clinically meaningful doses/units/routes/negation).
  3. **Near-duplicates** using character 4-gram TF-IDF cosine similarity (`threshold = 0.85`), exporting candidates to `results/error_analysis/contamination_review.csv` for manual review instead of auto-deleting.
  4. **Group-ID overlaps** across train/validation/internal_test.
- **Limitations:** Because MeDAL and aligned Task 2 datasets have not been downloaded/created locally yet, cross-split contamination checks against those corpora must be re-run once they are added.
