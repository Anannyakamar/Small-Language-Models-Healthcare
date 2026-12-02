# Dataset Sources and Documentation — HealthcareSLM

**Phase:** Phase 2 — Dataset Collection and Source Documentation  
**Project:** Small Language Models — Healthcare: An On-Premise Clinical Documentation Assistant  

> [!IMPORTANT]
> **Data Safety Rules**
> - Never use real patient data or private hospital records.
> - Keep all original downloaded files unchanged under `data/raw/`.
> - Do not mix training data and test data.
> - Only use datasets whose source and licence have been verified.

---

## 1. Master Dataset Summary Table

| Dataset | Official Source URL | Purpose | Licence / Terms | Version | Download Date | Status |
|---|---|---|---|---|---|---|
| **MeDAL** | https://github.com/McGill-NLP/medal / https://zenodo.org/record/4482922 | Clinical abbreviation disambiguation (Primary dataset for Task 1) | Code/Models: MIT License; Dataset text derived from NLM/MEDLINE/PubMed subject to NLM data usage terms | Unknown (verify on Zenodo/HF) | — | Not downloaded |
| **MTSamples** | https://www.mtsamples.com | Medical transcription reference text & terminology (supporting source only) | Website: Educational/reference use with attribution; Kaggle/community CSV compilations typically CC0: Public Domain (verify specific file) | Unknown | — | Manual download required |
| **MedMCQA** | https://github.com/medmcqa/medmcqa / https://huggingface.co/datasets/openlifescienceai/medmcqa | Indian medical exam MCQs for supporting medical terminology research | MIT License (GitHub) / Apache 2.0 (Hugging Face metadata) | Unknown | — | Not downloaded |
| **ICD-10** | https://www.who.int/classifications/classification-of-diseases | Standard diagnostic terminology reference | WHO Copyright — free for internal clinical/statistical lookup; reproduction/redistribution requires WHO permission; mandatory attribution | 10th Revision (ICD-10) | — | Manual download required |
| **RxNorm** | https://www.nlm.nih.gov/research/umls/rxnorm/rxnorm_files.html | Standard medication terminology (drug names, RXCUIs) | Full release requires free UMLS Metathesaurus License (UTS account); Prescribable Content subset (`RxNorm_full_prescribe_*.zip`) requires no license | Monthly/Weekly releases | — | Manual download required |
| **WHO References** | https://www.who.int/publications/guidelines / https://list.essentialmeds.org/ | Public health & clinical terminology, Essential Medicines List (EML) | Most WHO publications/EML: CC BY-NC-SA 3.0 IGO (Non-Commercial); eEML web DB may use CC BY 3.0 IGO (verify per document) | Varies by publication | — | Manual download required |
| **ICMR References** | https://www.icmr.gov.in/ | Indian clinical guidelines & Standard Treatment Workflows (STWs) | Government of India / ICMR copyright: free reproduction with accurate context & attribution; some STW volumes restrict transmission without permission | Varies by volume | — | Manual download required |
| **MoHFW References** | https://www.mohfw.gov.in / https://clinicalestablishments.mohfw.gov.in | Indian healthcare guidelines & Standard Treatment Guidelines (STGs) | Government of India public access for educational/clinical reference with attribution; verify per PDF | Varies by guideline | — | Manual download required |
| **Synthea** | https://github.com/synthetichealth/synthea | Synthetic patient record generator for controlled experiments | Apache License 2.0 (The MITRE Corporation) | Latest release on GitHub Releases | — | Not downloaded |

---

## 2. Detailed Dataset Roles, Contents, and Download Procedures

### Dataset 1: MeDAL
- **Destination:** `data/raw/meDAL/`
- **Official Sources:**
  - GitHub: https://github.com/McGill-NLP/medal
  - Zenodo: https://zenodo.org/record/4482922
  - Hugging Face: https://huggingface.co/datasets/McGill-NLP/medal
- **Intended Role:** Primary training and evaluation dataset for **Task 1 (Clinical Abbreviation Resolution)**.
- **Contents & Format:** Large-scale biomedical/clinical abbreviation disambiguation dataset derived from PubMed/MEDLINE abstracts. Typically distributed as CSV files (`full_data.csv`, `train.csv`, `valid.csv`, `test.csv`, or `pretrain_subset/`).
- **Licence & Restrictions:** Repository code is under MIT License; underlying text is derived from NLM/PubMed and governed by NLM data usage policies.
- **How to Download:**
  1. Visit https://zenodo.org/record/4482922 (or use the Hugging Face `datasets` library with `McGill-NLP/medal`).
  2. Download the dataset archive/CSVs into `data/raw/meDAL/`.
  3. Verify that `full_data.csv` (or `train.csv`, `valid.csv`, `test.csv`) opens cleanly and matches the Zenodo file checksums.

### Dataset 2: MTSamples
- **Destination:** `data/raw/MTSamples/`
- **Official Source:** https://www.mtsamples.com (community-compiled CSVs also exist on Kaggle).
- **Intended Role:** Supporting medical transcription text and terminology; potential source material for manually curated discharge-instruction examples. **Not** an automatic discharge-instruction corpus.
- **Contents & Format:** User-contributed sample medical transcription reports across specialties (e.g., Surgery, Discharge Summary, Consultations).
- **Licence & Restrictions:** MTSamples.com allows educational/reference use with attribution. Community CSV compilations on Kaggle are often marked `CC0: Public Domain`, but you should verify the exact dataset page licence before downloading.
- **How to Download (Manual):**
  1. Review the terms at https://www.mtsamples.com or sign in to Kaggle to download a verified compilation.
  2. Save the raw CSV/JSONL into `data/raw/MTSamples/`.
  3. Verify the file is non-empty and inspect the `medical_specialty` and `transcription` columns.

### Dataset 3: MedMCQA
- **Destination:** `data/raw/MedMCQA/`
- **Official Sources:**
  - GitHub: https://github.com/medmcqa/medmcqa
  - Hugging Face: https://huggingface.co/datasets/openlifescienceai/medmcqa
- **Intended Role:** Supporting Indian medical terminology and medical language research. **Do not** use directly as a discharge-instruction rewriting dataset.
- **Contents & Format:** Multiple-choice questions from Indian medical entrance examinations (AIIMS, NEET PG) in JSON/Parquet/Arrow format (`train`, `validation`, `test` splits with question, options, subject, topic, and explanation).
- **Licence & Restrictions:** MIT License (GitHub) / Apache 2.0 (Hugging Face metadata).
- **How to Download:**
  1. Download from https://huggingface.co/datasets/openlifescienceai/medmcqa or clone/follow instructions at https://github.com/medmcqa/medmcqa.
  2. Save raw files into `data/raw/MedMCQA/`.
  3. Verify row counts and JSON/Parquet readability.

### Dataset 4: ICD-10
- **Destination:** `data/raw/References/ICD10/`
- **Official Source:** https://www.who.int/classifications/classification-of-diseases
- **Intended Role:** Standard diagnostic terminology reference for fact-checking and terminology lookup.
- **Contents & Format:** International Statistical Classification of Diseases and Related Health Problems (10th Revision) codes and titles (CSV/XML/PDF depending on release).
- **Licence & Restrictions:** Copyright WHO. Free for internal clinical/statistical lookup; public redistribution or modification requires express WHO permission.
- **How to Download (Manual):**
  1. Visit the WHO ICD-10 portal, accept the WHO terms of use, and download the official tabulation/code files.
  2. Save them in `data/raw/References/ICD10/`.
  3. Verify the files are intact and record the exact edition/year.

### Dataset 5: RxNorm
- **Destination:** `data/raw/References/RxNorm/`
- **Official Source:** https://www.nlm.nih.gov/research/umls/rxnorm/rxnorm_files.html
- **Intended Role:** Standard medication terminology reference (drug names, RxNorm Concept Unique Identifiers / RXCUIs) for verifying medication preservation in Task 2.
- **Contents & Format:** RRF (Rich Release Format) pipe-delimited files inside a ZIP archive (e.g., `RXNCONSO.RRF`, `RXNSAT.RRF`).
- **Licence & Restrictions:** Full monthly/weekly releases require a free UMLS Metathesaurus License (UTS account at https://uts.nlm.nih.gov/). The **Current Prescribable Content** subset (`RxNorm_full_prescribe_*.zip`) does not require a license.
- **How to Download (Manual):**
  1. For full releases, register for a free UMLS account at https://www.nlm.nih.gov/databases/umls.html and sign in at https://uts.nlm.nih.gov/. Or download the no-license Current Prescribable Content ZIP from https://www.nlm.nih.gov/research/umls/rxnorm/rxnorm_files.html.
  2. Save the ZIP and SHA/MD5 checksum file into `data/raw/References/RxNorm/`.
  3. Verify the download against the official NLM checksum.

### Dataset 6: WHO References
- **Destination:** `data/raw/References/WHO/`
- **Official Sources:**
  - WHO Guidelines: https://www.who.int/publications/guidelines
  - WHO Essential Medicines List (EML): https://www.who.int/groups/expert-committee-on-selection-and-use-of-essential-medicines
  - Electronic EML (eEML): https://list.essentialmeds.org/
- **Intended Role:** Public health and clinical terminology reference; verifying generic medicine names and clinical phrasing.
- **Contents & Format:** Official WHO PDF guidelines and EML tables/exports.
- **Licence & Restrictions:** Most WHO publications use **CC BY-NC-SA 3.0 IGO** (Non-Commercial). Check the copyright page of each downloaded PDF.
- **How to Download (Manual):**
  1. Download the required WHO EML or clinical guideline PDFs from the official WHO portals.
  2. Save them in `data/raw/References/WHO/` and record each publication's exact title, year, and URL.

### Dataset 7: ICMR References
- **Destination:** `data/raw/References/ICMR/`
- **Official Source:** https://www.icmr.gov.in/ (Standard Treatment Workflows / STWs)
- **Intended Role:** Indian clinical guidelines and terminology reference (especially useful for Indian clinical context and abbreviations).
- **Contents & Format:** Official ICMR Standard Treatment Workflow PDFs across medical specialties.
- **Licence & Restrictions:** Government of India / ICMR copyright. Free reproduction with accurate context and attribution; check individual STW volumes for any transmission restrictions.
- **How to Download (Manual):**
  1. Visit https://www.icmr.gov.in/ and download the relevant STW PDFs.
  2. Save them in `data/raw/References/ICMR/` and log each document's title and publication date.

### Dataset 8: MoHFW References
- **Destination:** `data/raw/References/MoHFW/`
- **Official Sources:**
  - https://www.mohfw.gov.in
  - https://clinicalestablishments.mohfw.gov.in (Standard Treatment Guidelines)
  - https://nhsrcindia.org
- **Intended Role:** Indian healthcare guidelines and terminology reference.
- **Contents & Format:** Official specialty-wise Standard Treatment Guidelines (STGs) in PDF format.
- **Licence & Restrictions:** Government of India public-access clinical reference; requires accurate reproduction and attribution to MoHFW.
- **How to Download (Manual):**
  1. Download the required STG PDFs from the official MoHFW / Clinical Establishments portal.
  2. Save them in `data/raw/References/MoHFW/`.

### Dataset 9: Synthea
- **Destination:** `data/raw/Synthea/`
- **Official Source:** https://github.com/synthetichealth/synthea
- **Official Releases:** https://github.com/synthetichealth/synthea/releases
- **Intended Role:** Generate 100% synthetic patient records and discharge summaries for controlled experiments without ever using real patient data.
- **Contents & Format:** Java-based synthetic patient population simulator (`synthea-with-dependencies.jar`) outputting FHIR JSON, C-CDA XML, or CSV.
- **Licence & Restrictions:** Apache License 2.0 (The MITRE Corporation).
- **How to Download & Verify:**
  1. Download `synthea-with-dependencies.jar` from https://github.com/synthetichealth/synthea/releases into `data/raw/Synthea/`.
  2. Verify Java is installed (`java -version`) and run `java -jar synthea-with-dependencies.jar -p 10` in a test output folder to confirm synthetic generation works.

---

## 3. Excluded Credentialed Datasets
- **MIMIC-IV** and **n2c2** require formal credentialing and Data Use Agreements (DUAs). Per project rules, they are **not** included and must **not** be used without explicit authorization.
