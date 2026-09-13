# 🛡️ FraudShield AI

### Beyond Accuracy. Detect What Matters.

FraudShield AI is a machine learning based fraud detection system developed for the GLS Nexus Hackathon 2026 under the NSIQ Infotech Machine Learning & System Design Challenge.

The project addresses the problem of a fraud detection model being optimized primarily for accuracy instead of recall.

---

## 🎯 Problem Statement

In highly imbalanced fraud detection datasets, accuracy alone can be misleading.

A model may achieve extremely high accuracy while still missing a significant number of fraudulent transactions.

FraudShield AI focuses on improving the recall of fraud detection while maintaining a practical precision–recall trade-off.

---

## 💡 Solution

The project follows this workflow:

1. Exploratory Data Analysis
2. Data preprocessing
3. Stratified train/validation/test split
4. Logistic Regression baseline
5. Random Forest comparison
6. Threshold analysis
7. Decision threshold optimization
8. Final evaluation on an untouched test set
9. Streamlit deployment
10. CSV-based fraud prediction

---

## 🤖 Models Evaluated

### Baseline
Logistic Regression

### Final Model
Random Forest Classifier

### Final Decision Threshold
0.30

The threshold was selected using the validation set and the final model was then evaluated on an untouched test set.

---

## 📊 Final Results

| Metric | Before — Logistic Regression | After — Random Forest + 0.30 |
|---|---:|---:|
| Accuracy | 99.918% | 99.941% |
| Precision | 84.62% | 84.85% |
| Recall | 61.97% | 78.87% |
| F1 Score | 71.54% | 81.75% |
| PR-AUC | 72.38% | 78.94% |

### Confusion Matrix

#### Logistic Regression

TN = 42,480  
FP = 8  
FN = 27  
TP = 44

#### Random Forest + Threshold 0.30

TN = 42,478  
FP = 10  
FN = 15  
TP = 56

The final model reduced false negatives from 27 to 15 on the same untouched test set.

---

## 📁 Dataset

The project uses the Credit Card Fraud Detection dataset containing:

- 284,807 transactions
- 492 fraudulent transactions
- 30 input features
- `Time`
- `V1`–`V28`
- `Amount`
- `Class`

The `V1`–`V28` variables are PCA-transformed/anonymized features.

The original dataset is not included in this repository because of its large file size.

Sample CSV files are included for testing the deployed application.

---

## 🖥️ Streamlit Dashboard

The dashboard provides:

- Overview
- Dataset imbalance visualization
- Model Performance
- Before vs After comparison
- Confusion matrices
- Threshold Analysis
- Precision–Recall trade-off
- CSV-based fraud prediction

---

## 📂 Project Structure

```text
FraudShield-AI/
│
├── app.py
├── model.pkl
├── FraudShield_AI.ipynb
├── sample_normal.csv
├── sample_fraud.csv
├── sample_mixed.csv
├── requirements.txt
├── README.md
└── .gitignore