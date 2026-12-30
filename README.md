# Customer Churn Analysis using Logistic Regression

> **Data Science Masterclass — Project 2**

End-to-end telecom customer churn prediction and driver interpretation using regularized **Logistic Regression**, `ColumnTransformer` preprocessing, 5-fold stratified `GridSearchCV` hyperparameter tuning, Precision-Recall threshold optimization, and Odds-Ratio (`exp(coef)`) business explainability.

## Dataset Overview
- **File:** `data/telco_customer_churn.csv` (3,000 customers, 16 features)
- **Churn Rate:** 37.67%
- **Key Features:** `tenure_months`, `contract_type`, `internet_service`, `online_security`, `tech_support`, `payment_method`, `paperless_billing`, `support_tickets_90d`, `monthly_charges`, `total_charges`

## Verified Model Results

- **Best CV Hyperparameters:** `C = 1.0`, `class_weight = None` (5-fold CV ROC-AUC = `0.8310`)

| Configuration | Threshold | Accuracy | Precision | Recall | F1 Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression (Default) | 0.500 | 0.7633 | 0.7143 | 0.6195 | 0.6635 | 0.8387 | 0.7409 |
| **Logistic Regression (F1-Optimal Threshold)** | **0.243** | **0.7317** | **0.5964** | **0.8894** | **0.7140** | **0.8387** | **0.7409** |

Lowering the decision threshold to `0.243` lifts churn recall from **61.95% → 88.94%** and F1 from **0.6635 → 0.7140**, prioritizing retention outreach to at-risk customers.

## Visualizations

![EDA Churn Drivers](outputs/churn_eda_drivers.png)
![ROC and PR Curves](outputs/roc_pr_curves.png)
![Confusion Matrix and Odds Ratios](outputs/confusion_matrix_odds_ratios.png)

## Project Structure

```text
├── data/telco_customer_churn.csv
├── notebooks/customer_churn_logistic_regression.ipynb
├── outputs/
│   ├── metrics.json
│   ├── odds_ratios.csv
│   └── *.png
├── src/
│   ├── generate_data.py
│   └── train.py
├── tests/test_pipeline.py
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
python -m src.train
python -m pytest -v
```
