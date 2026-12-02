# Indian Clinical Abbreviation Test Set (`indian_abbreviation_test_100.csv`)

This directory contains the **100-item synthetic Indian clinical abbreviation evaluation dataset** for **Task 1 (Clinical Abbreviation Resolution)**.

> [!CAUTION]
> **This test set has not yet undergone independent clinician validation.**
> It must be used **only for final evaluation** and must **never** be used for model training or training-data augmentation.

## Files in This Directory
- `indian_abbreviation_test_100.csv` — Complete 100-item test set (`id` `001`–`100`).
- `review_required.csv` — Subset of `11` examples flagged `Review required` (error-prone or high-ambiguity abbreviations needing clinician verification).
- `annotation_guidelines.md` — Full methodology, source verification, ambiguity handling, isolation rules, and limitations.
- `README.md` — This overview.

## Validation
Run the quality-control and contamination-check script from the repository root:

```bash
python src/validate_indian_abbreviation_test.py
```

Validation results are written to `results/cleaning_reports/indian_abbreviation_test_report.json`.
