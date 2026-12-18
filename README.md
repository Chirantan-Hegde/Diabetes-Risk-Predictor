# Diabetes Risk Prediction Using Supervised Machine Learning

**Student:** Chirantan Ganesh Hegde  
**USN:** 1JB24AI010  
**Course:** Machine Learning (23AII503) — Capstone Project (2026–27)  
**Department:** Artificial Intelligence and Machine Learning, SJB Institute of Technology (SJBIT), Bengaluru  

## Project Overview
This project implements a leak-free supervised Machine Learning pipeline for binary diabetes risk prediction using the **Pima Indians Diabetes Database** (768 records, 8 diagnostic clinical features). Biologically invalid zero entries (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`) are imputed using training-set medians after a stratified 80/20 split, followed by domain feature engineering (`Glucose_BMI_Index`) and feature standardization.

Six supervised classification algorithms from the course syllabus are benchmarked on the exact same held-out test set (`n = 154`):
- Logistic Regression
- Decision Tree Classifier (`gini`, `max_depth=5`, `min_samples_leaf=8`)
- K-Nearest Neighbors (`k = 21`, uniform)
- Weighted KNN (`k = 21`, inverse distance)
- Gaussian Naïve Bayes
- Artificial Neural Network (`MLPClassifier`, hidden layers `(32, 16)`, ReLU, early stopping)

## Model Comparison Results (Held-Out Test Set, n = 154)

| Classifier | Test Accuracy | Diabetic Precision | Diabetic Recall | F1-score | ROC-AUC | 5-Fold CV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 70.78% | 0.6000 | 0.5000 | 0.5455 | **0.8135** | **78.99%** |
| Decision Tree | 68.18% | 0.5610 | 0.4259 | 0.4842 | 0.7640 | 72.95% |
| KNN (k=21) | 72.73% | 0.6200 | 0.5741 | 0.5962 | 0.8102 | 77.68% |
| **Weighted KNN (k=21)** | **73.38%** | 0.6327 | 0.5741 | **0.6019** | 0.8102 | 77.19% |
| Gaussian Naïve Bayes | 70.13% | 0.5690 | **0.6111** | 0.5893 | 0.7765 | 77.20% |
| ANN (MLPClassifier) | 71.43% | **0.6667** | 0.3704 | 0.4762 | 0.7765 | 76.22% |

## Repository Structure
```text
.
├── data/
│   └── diabetes.csv                # Pima Indians Diabetes dataset (768 rows, 9 columns)
├── figures/                        # 16 generated EDA, heatmap, ROC, and confusion matrix plots
├── results/
│   └── metrics_summary.json        # Saved evaluation metrics and sample prediction output
├── diabetes_prediction.py          # Complete runnable Python training & visualization script
├── diabetes_prediction.ipynb       # Jupyter Notebook version of the pipeline
├── requirements.txt                # Python package dependencies
├── .gitignore
└── README.md
```

## How to Run Locally
```bash
pip install -r requirements.txt
python diabetes_prediction.py
```
This reproduces all 16 plots inside `figures/` and writes the evaluation metrics to `results/metrics_summary.json`.
