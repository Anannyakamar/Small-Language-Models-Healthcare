# Annotation Guidelines — Indian Clinical Abbreviation Test Set (100 Items)

**Project:** Small Language Models — Healthcare: An On-Premise Clinical Documentation Assistant  
**Phase:** Phase 4 — Indian Clinical Abbreviation Test Set Creation  

> [!WARNING]
> **Human & Clinical Review Notice**
> **This test set has not yet undergone independent clinician validation.**
> All sentences are AI-generated synthetic examples paired with reference-verified abbreviation meanings. Do not treat this dataset as clinically approved until reviewed by qualified clinicians.

---

## 1. How Abbreviations Were Selected
Abbreviations were selected to reflect real-world Indian clinical documentation across five categories:
1. **Prescription & Frequency** (e.g., `OD`, `BD`, `TDS`, `QID`, `HS`, `SOS`, `PRN`, `AC`, `PC`, `STAT`, `TAB`, `CAP`, `SYP`, `INJ`, `U`, `IU`).
2. **Clinical History & Documentation** (e.g., `H/O`, `C/O`, `R/V`, `F/U`, `K/C/O`, `P/H`, `N/K/A`, `NPO`, `O/E`, `S/O`, `D/D`, `R/O`, `D/C`, `T/T`, `WNL`, `NAD`).
3. **Common Clinical Abbreviations** (e.g., `DM`, `DM2`, `HTN`, `CAD`, `CKD`, `COPD`, `SOB`, `BP`, `HR`, `RR`, `SpO2`, `Hb`, `ECG`, `CXR`, `CBC`, `LFT`, `KFT`, `RFT`, `TFT`, `RBS`, `FBS`, `PPBS`, `HbA1c`, `ESR`, `CRP`, `ABG`).
4. **Examination & Investigation** (e.g., `PR`, `PE`, `CT`, `PT`, `RA`, `MS`, `P/A`, `CVS`, `CNS`, `RS`, `B/L`, `USG`, `AFB`).
5. **Indian Clinical Usage** (e.g., `OPD`, `IPD`, `ICU`, `NICU`, `OT`, `LAMA`, `DAMA`, `ATT`, `ORS`, `DOTS`, `ANC`, `PNC`, `MLC`, `FNAC`, `S/B`, `NTEP`).

## 2. How Expansions Were Verified
Every abbreviation expansion was cross-checked against authoritative public references:
- **National Library of Medicine (MedlinePlus Appendix B):** https://medlineplus.gov/appendixb.html
- **Institute for Safe Medication Practices (ISMP Error-Prone Abbreviations):** https://www.ismp.org/node/8
- **ICMR Standard Treatment Workflows (STW):** https://stw.icmr.org.in
- **NHSRC / MoHFW Standard Treatment Guidelines Portal:** https://qps.nhsrcindia.org/
- **WHO Essential Medicines List (eEML):** https://list.essentialmeds.org/

No definitions or source URLs were invented.

## 3. How Ambiguous & Error-Prone Cases Were Handled
- Abbreviations with multiple valid medical meanings (`OD`, `HR`, `D/C`, `PR`, `PE`, `CT`, `PT`, `RA`) are tested in **distinct contexts** so the intended expansion is disambiguated by the sentence.
- High-risk, error-prone, or informal Indian shorthand abbreviations (`U`, `IU`, `OD` in ophthalmology, `D/C` as discontinue, `S/O`, `R/O`, `PR` as per rectum, `CT` as clotting time, `MS`, `B/L`, `S/B`) are explicitly marked as `Review required` and duplicated into `review_required.csv` for clinician sign-off.

## 4. How Synthetic Sentences Were Generated
- Every sentence is **100% synthetic** and contains **zero real patient data** or identifiable information.
- Sentences span varied clinical contexts (outpatient notes, prescriptions, examination findings, investigations, inpatient wards, discharge summaries, follow-up instructions) without repeating a single rigid template.
- No dose-calculation or diagnosis-recommendation tasks are included.

## 5. How Examples Were Reviewed
- **AI-generated synthetic examples:** All 100 sentences were authored synthetically.
- **Reference-verified meanings:** All 100 expansions are linked to authoritative public references (`source` + `source_url`).
- **Automated validation:** Verified via `src/validate_indian_abbreviation_test.py` (exact count, unique IDs `001`–`100`, non-empty fields, abbreviation presence, duplicate checks, and training-set contamination checks).
- **Clinician review:** Pending (`89` `Verified` against references; `11` `Review required`).

## 6. Isolation from Training Data
- Stored exclusively under `data/annotations/indian_abbreviations/`.
- **Never** placed in `data/raw/`, `data/processed/task1/`, or `data/splits/` training splits.
- **Never** used for training, fine-tuning, or hyperparameter tuning.

## 7. Limitations
- **This test set has not yet undergone independent clinician validation.**
- 100 examples cover high-frequency Indian clinical abbreviations but do not exhaustively cover every regional specialty shorthand.
- Training-set contamination checks depend on which training files are present locally in `data/processed/task1/` or `data/raw/meDAL/`.
