# INX Future Inc – Employee Performance Analysis

## Files
- notebook/INX_Employee_Performance_Analysis.ipynb (notebook)
- app.py (Streamlit version)
- data/INX_Employee_Data.csv

## Run

pip install -r requirements.txt

streamlit run app.py

## What's Inside the Notebook (23 Steps)

| Step | What it does |
|------|-------------|
| 1 | Import libraries |
| 2 | Load the dataset |
| 3 | First look (df.head) |
| 4 | Check all column names |
| 5 | Data types — numeric vs categorical |
| 6 | Missing value check |
| 7 | Statistical summary (describe) |
| 8 | Target variable distribution (pie + bar chart) |
| 9 | Department headcount breakdown |
| 10 | Department-wise performance (stacked bar + avg chart) |
| 11 | Correlation with PerformanceRating (bar chart) |
| 12 | Top 3 factors visualised (box plots with means) |
| 13 | Additional EDA — OverTime and Age |
| 14 | Label encoding for categorical columns |
| 15 | Define X (features) and y (target) |
| 16 | StandardScaler + train/test split (80/20, stratified) |
| 17 | Model 1 — Logistic Regression (baseline) |
| 18 | Model 2 — Random Forest |
| 19 | Model 3 — Gradient Boosting |
| 20 | Model comparison chart |
| 21 | Feature importance (Random Forest, top 15) |
| 22 | Confusion matrix for best model |
| 23 | Final summary + recommendations |

---

## Key Results

### Department Performance (ranked)
| Dept | Avg Rating | Note |
|------|-----------|------|
| Development | 3.04 | Best |
| Data Science | 3.00 | Solid |
| Human Resources | 3.00 | Stable |
| Research & Dev | 2.99 | Near average |
| Sales | 2.97 | Below avg, largest dept |
| Finance | 2.94 | Lowest — needs help |

### Top 3 Factors
1. **Last Salary Hike %** — biggest driver (importance score 0.239). Excellent performers get nearly double the hike of Low performers.
2. **Environment Satisfaction** — almost as important (0.228). Low performers score 2.41/4, Excellent performers score 3.48/4.
3. **Years Since Last Promotion** — (0.088). The longer the wait, the worse the performance. Low performers averaged 2.6 years vs 1.5 for Excellent.

### Model Results
| Model | Test Accuracy | Weighted F1 | CV F1 |
|-------|-------------|------------|-------|
| Logistic Regression | 73.33% | 0.750 | 0.741 |
| Random Forest | 93.75% | 0.935 | 0.932 |
| **Gradient Boosting ✓** | **93.75%** | **0.936** | **0.932** |

**Gradient Boosting was selected** as the final model — highest F1 and most stable across cross-validation folds (lowest std deviation at 0.014).

---

## Quick Notes

- **No missing values** in the dataset — no imputation needed
- Class imbalance (16% Low / 73% Good / 11% Excellent) was handled using `class_weight='balanced'` and `stratify=y` in the split
- **5-fold stratified cross-validation** was used for all models, not just a single train/test evaluation
- Every step in the notebook has an observation explaining what the output means — not just what it shows

---

