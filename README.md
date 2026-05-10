# Bias Detection in News Headlines

## Overview
This project investigates how transformer-based language models detect bias in news headlines and articles. Beyond achieving high classification performance, the primary focus is on understanding **what actually drives bias predictions** — explicit keywords, named entities, or deeper contextual and structural patterns.

The project combines:
- Transformer-based bias classification
- Cross-domain evaluation
- Explainable AI techniques (SHAP)
- Lexical and NER-based masking experiments

---

## Objectives
- Train and compare transformer models for bias detection
- Evaluate generalization across multiple bias categories
- Analyze whether predictions depend on:
  - isolated keywords
  - named entities
  - framing and linguistic structure
- Build an interpretability pipeline for transformer-based NLP models

---

## Datasets Used

### 1. SemEval 2019 News Headline Dataset
Used for supervised training and evaluation of:
- BERT
- DeBERTa
- RoBERTa

Task:
- Binary classification:
  - Biased
  - Unbiased

### 2. MBIB (Multi-Domain Bias Dataset)
Used for cross-domain analysis across 8 bias categories:
- Political Bias
- Racial Bias
- Gender Bias
- Hate Speech
- Linguistic Bias
- Fake News
- Cognitive Bias
- Text-Level Bias

---

## Model Training

Three transformer architectures were trained and compared:

| Model | Accuracy | F1 Score |
|------|------|------|
| BERT | 0.8153 | 0.8168 |
| DeBERTa | 0.8610 | 0.8669 |
| RoBERTa | **0.8907** | **0.8904** |

RoBERTa achieved the best overall performance and was selected for all downstream analysis.

### Training Stack
- HuggingFace Transformers
- PyTorch
- Optuna Hyperparameter Optimization

### Hyperparameters Tuned
- Learning rate
- Batch size
- Weight decay
- Number of epochs

---

## Interpretability & Analysis

### SHAP-Based Analysis
SHAP (SHapley Additive Explanations) was used to:
- identify influential tokens
- measure token-level contribution
- analyze prediction behavior

### Masking Experiments
Different masking strategies were applied to evaluate causal influence:

- Lexical masking
- Identity masking
- Framing-word masking
- Toxic word masking
- Combined masking
- NER-based masking using spaCy

Metrics measured:
- Prediction Flip Rate
- Confidence Drop

---

## Key Findings

### Main Observation
Bias detection is **not purely keyword-driven**.

The experiments show that:
- explicit lexical triggers influence some bias categories
- structurally subtle bias types rely more on contextual encoding
- transformer models often depend on distributed semantic patterns rather than isolated tokens

### Important Insight
The model’s behavior varies across bias categories:
- Hate speech and racial bias show stronger keyword dependence
- Linguistic and text-level bias rely more on framing and contextual structure

---

## Technologies Used

- Python
- PyTorch
- HuggingFace Transformers
- SHAP
- spaCy
- Optuna
- Pandas
- NumPy
- Matplotlib
- Seaborn
