# 🏥 Small Language Models for Healthcare
## An On-Premise Clinical Documentation Assistant

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Model](https://img.shields.io/badge/Model-Qwen2.5--1.5B-green)
![Framework](https://img.shields.io/badge/Framework-PyTorch-orange)
![Fine-Tuning](https://img.shields.io/badge/Fine--Tuning-QLoRA-purple)
![Deployment](https://img.shields.io/badge/Deployment-On--Premise-success)
![License](https://img.shields.io/badge/License-Research%20Project-lightgrey)

## 📌 Project Overview

Healthcare documentation frequently contains complex medical terminology, ambiguous abbreviations, and instructions that may be difficult for patients to understand.

This project develops a **Small Language Model (SLM)-based Clinical Documentation Assistant** designed to operate locally within hospital infrastructure.

The system focuses on two primary healthcare documentation tasks:

1. **Clinical Abbreviation Resolution:** Identifying the correct meaning of ambiguous medical abbreviations based on their surrounding clinical context.
2. **Clinical Instruction Simplification:** Rewriting complex discharge instructions into easy-to-understand English and Bengali while preserving clinically important information.

The project uses the **Qwen2.5-1.5B-Instruct** model with Parameter-Efficient Fine-Tuning (PEFT) techniques such as LoRA and QLoRA.

The primary objective is to develop a lightweight, privacy-conscious, and resource-efficient healthcare documentation assistant that supports clinician-reviewed documentation.

---

## 🎯 Objectives

- Develop a lightweight healthcare-specific Small Language Model.
- Resolve ambiguous medical abbreviations using contextual information.
- Simplify complex discharge instructions into patient-friendly English and Bengali.
- Preserve medication names, dosages, units, routes, and frequency instructions.
- Support offline and on-premise inference.
- Reduce computational requirements through parameter-efficient fine-tuning and quantization.
- Evaluate factual consistency, hallucination rate, omission rate, and computational efficiency.
- Ensure that generated outputs remain subject to human clinical review.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| Clinical Abbreviation Expansion | Contextual resolution of medical abbreviations. |
| Discharge Instruction Simplification | Converts complex medical instructions into simpler language. |
| English Support | Generates simplified English instructions. |
| Bengali Support | Generates simplified Bengali instructions. |
| Local Inference | Designed for on-premise execution. |
| Parameter-Efficient Fine-Tuning | Uses LoRA/QLoRA to reduce training requirements. |
| Medical Information Preservation | Maintains important medication and dosage information. |
| Safety Restrictions | Avoids diagnosis and independent treatment recommendations. |

---

## 🧠 Model Architecture

**Selected Base Model:** Qwen2.5-1.5B-Instruct

The project uses a lightweight instruction-tuned language model with separate task-specific fine-tuning configurations.

### Model Components

- Base Model: Qwen2.5-1.5B-Instruct
- Framework: PyTorch
- Model Integration: Hugging Face Transformers
- Fine-Tuning: PEFT
- Training Optimization: LoRA / QLoRA
- Quantization: 4-bit or 8-bit, subject to hardware compatibility
- Interface: Streamlit
- Programming Language: Python

### Task-Specific Adapters

**Task 1 – Clinical Abbreviation Resolution**

Uses clinical context to identify the correct expansion of ambiguous abbreviations.

Examples:
- SOB – Shortness of Breath
- DM2 – Type 2 Diabetes Mellitus
- PT – Physical Therapy / Prothrombin Time, depending on context
- PRN – As Needed

**Task 2 – Discharge Instruction Simplification**

Rewrites complex clinical discharge instructions into understandable English and Bengali.

The model must preserve:
- Medication names
- Dosages
- Units
- Routes of administration
- Frequency instructions
- Important warnings and follow-up instructions

Separate task-specific adapters are maintained to avoid mixing the two objectives.

---

## 📂 Dataset Sources

Only publicly available, appropriately licensed, de-identified, or synthetic resources are considered. No real patient records are used.

| Dataset / Resource | Purpose |
|---|---|
| MeDAL | Medical abbreviation disambiguation |
| MTSamples | Medical transcription and clinical text |
| MedMCQA | Indian medical terminology and knowledge |
| ICD-10 | Medical classification reference |
| RxNorm | Standardized medication terminology |
| WHO | Medical reference publications |
| ICMR | Indian medical research references |
| MoHFW | Official Indian healthcare guidelines |
| Synthea | Synthetic clinical records, if used |

**Dataset Policy:** Original datasets are maintained separately from processed datasets. Sources, download dates, versions, and applicable licences are documented. Redistribution is subject to the respective dataset terms.

---

## 🧹 Data Preprocessing

Data preprocessing is performed to improve dataset quality, consistency, and reliability.

The preprocessing pipeline includes:

1. Empty record removal.
2. Invalid record filtering.
3. Text normalization.
4. Clinical information preservation.
5. Exact duplicate removal.
6. Near-duplicate detection.
7. Format conversion into CSV and JSONL.
8. Training, validation, and test splitting.
9. Data contamination checking.
10. Final quality verification.

Duplicate removal is performed before dataset splitting to minimize overlap between training, validation, and test datasets.

An independent 100-item Indian clinical abbreviation test set is maintained for Task 1 evaluation.

**Task 2 Dataset Status:** The initial pilot dataset contains 15 synthetic examples for preliminary pipeline testing. These are not genuine patient discharge records. Additional validated examples and human review are required before final evaluation.

---

## ⚙️ Methodology

The project follows a structured development pipeline.

### Stage 1 – Data Preparation
Collect, clean, normalize, and validate publicly available medical datasets.

### Stage 2 – Model Selection
Select Qwen2.5-1.5B-Instruct as the base language model.

### Stage 3 – Fine-Tuning
Apply Parameter-Efficient Fine-Tuning using LoRA or QLoRA with separate task configurations.

### Stage 4 – Quantization
Evaluate 4-bit and 8-bit quantization to reduce memory requirements.

### Stage 5 – Local Inference
Run the model locally without requiring external inference APIs.

### Stage 6 – Human Review
Review generated outputs to ensure that clinical information has been preserved before any patient communication.

---

## 📊 Experimental Setup and Evaluation

The system is evaluated across two independent tasks.

### Task 1: Clinical Abbreviation Resolution

**Evaluation datasets:**
- MeDAL test dataset.
- Custom 100-item Indian clinical abbreviation test dataset.

**Evaluation metric:**
- Exact-Match Accuracy (%).

### Task 2: Discharge Instruction Simplification

**Output languages:**
- English
- Bengali

**Evaluation metrics:**

| Metric | Purpose |
|---|---|
| Readability | Measures the simplicity of generated instructions. |
| Factual Consistency | Measures preservation of original clinical meaning. |
| Omission Rate | Measures missing clinically important information. |
| Hallucination Rate | Measures unsupported generated information. |
| Instruction Preservation | Measures preservation of medication details and instructions. |

### Baseline Comparison

The fine-tuned SLM is compared against:

1. Rule-based baseline.
2. Base Qwen2.5-1.5B-Instruct.
3. Larger open-weight instruction-tuned model (subject to computational availability).
4. Fine-tuned Qwen2.5-1.5B-Instruct.

Actual experimental measurements will be reported after evaluation. No unverified performance values are claimed.

---

## 🛡️ Safety and Limitations

This project is strictly a clinical documentation assistant and is not a diagnostic or medical decision-making system.

The system is designed with the following restrictions:

- No disease diagnosis.
- No treatment recommendations.
- No medication dose calculation or modification.
- No drug interaction or contraindication assessment.
- No modification of medication names, doses, units, routes, or frequencies.
- No unsupported clinical information generation.
- Ambiguous or uncertain information should be flagged rather than guessed.
- Human clinical review is mandatory before generated instructions are communicated to patients.

The model may still generate incorrect or incomplete outputs. It must not replace qualified healthcare professionals or clinical judgement.

---

## 💻 Hardware Requirements

The development environment includes:

| Component | Specification |
|---|---|
| Operating System | Windows 11 |
| Processor | AMD Ryzen 7 5800HS |
| RAM | 16 GB |
| GPU | NVIDIA GeForce RTX 2050 |
| GPU Memory | 4 GB VRAM |
| Programming Language | Python 3.11 |

**Note:** The assignment targets inference within an 8 GB GPU memory constraint. Actual memory consumption and inference speed must be measured and documented. CPU-based inference is also supported by the development workflow.

---

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

### 2. Navigate to the Project Directory

```bash
cd HealthcareSLM
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 6. Run the Application

Launch the Streamlit application:

```bash
python -m streamlit run src/app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

### 7. Run the CLI Demo

```bash
python demo.py
```

**Note:** The model weights and required datasets must be available in their configured local directories before running model-dependent features.

---

## 📁 Project Structure

```text
HealthcareSLM/
│
├── data/
│   ├── raw/
│   │   ├── meDAL/
│   │   ├── MTSamples/
│   │   ├── MedMCQA/
│   │   ├── References/
│   │   └── Synthea/
│   │
│   ├── processed/
│   └── annotations/
│
├── models/
│   ├── base/
│   │   └── Qwen2.5-1.5B-Instruct/
│   └── adapters/
│
├── docs/
│
├── src/
│   └── app.py
│
├── demo.py
├── requirements.txt
├── README.md
└── .gitignore
```

*The structure above represents the intended project organization; individual folders and files may vary as development progresses.*

---

## 📈 Expected Outcomes

The project aims to demonstrate the feasibility of using a resource-efficient Small Language Model for specialized healthcare documentation tasks.

Expected deliverables include:

- A locally deployable healthcare documentation assistant.
- Contextual medical abbreviation resolution.
- English and Bengali discharge instruction simplification.
- Task-specific fine-tuned model adapters.
- Independent evaluation datasets.
- Quantitative performance and efficiency reports.
- Safety-focused error analysis.
- Documentation and reproducible execution instructions.

---

## 🔮 Future Scope

- Expand the Indian clinical abbreviation dataset.
- Improve Bengali medical language generation and evaluation.
- Introduce additional regional Indian languages.
- Increase the number of human-reviewed discharge instruction examples.
- Improve factual consistency and hallucination detection.
- Optimize local inference for low-memory hardware.
- Conduct further validation with qualified healthcare professionals.

---

## 📚 References

1. MeDAL – Medical Abbreviation Disambiguation Dataset.
2. MTSamples – Medical Transcription Samples.
3. MedMCQA – Medical Multiple-Choice Question Answering Dataset.
4. World Health Organization – ICD-10 Classification.
5. U.S. National Library of Medicine – RxNorm.
6. Indian Council of Medical Research (ICMR) – Official Publications.
7. Ministry of Health and Family Welfare, Government of India – Official Guidelines.
8. Synthea – Synthetic Patient Generator.
9. Qwen Team – Qwen2.5-1.5B-Instruct.

---

## 👨‍💻 Project Information

**Project Title:** Small Language Models for Healthcare: An On-Premise Clinical Documentation Assistant

**Domain:** Artificial Intelligence | Natural Language Processing | Healthcare

**Model:** Qwen2.5-1.5B-Instruct

**Primary Tasks:** Clinical Abbreviation Resolution and Discharge Instruction Simplification

**Languages:** English and Bengali

---

## ⚠️ Disclaimer

This project is developed for academic and research purposes. It is not intended to diagnose, treat, prevent, or manage any medical condition. All generated clinical documentation must be reviewed and approved by a qualified healthcare professional before use.
