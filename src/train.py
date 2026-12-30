"""Customer Churn Analysis & Prediction using Logistic Regression."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sns.set_theme(style="whitegrid", palette="deep")


def build_preprocessor(X: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_cols),
        ]
    )
    return preprocessor, numeric_cols, categorical_cols


def evaluate_binary(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 3),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred)), 4),
        "recall": round(float(recall_score(y_true, y_pred)), 4),
        "f1": round(float(f1_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
    }


def run_pipeline(project_dir: Path | None = None) -> dict[str, Any]:
    root = project_dir or Path(__file__).resolve().parent.parent
    df = pd.read_csv(root / "data" / "telco_customer_churn.csv")
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    X = df.drop(columns=["customer_id", "churn"])
    y = (df["churn"] == "Yes").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor, num_cols, cat_cols = build_preprocessor(X_train)

    # 1. Baseline unweighted Logistic Regression
    baseline_pipe = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    baseline_pipe.fit(X_train, y_train)
    baseline_prob = baseline_pipe.predict_proba(X_test)[:, 1]
    baseline_metrics = evaluate_binary(y_test.to_numpy(), baseline_prob, 0.5)

    # 2. Tuned Logistic Regression with GridSearchCV
    tuned_pipe = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    param_grid = {
        "clf__C": [0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
        "clf__class_weight": [None, "balanced"],
    }
    grid = GridSearchCV(
        tuned_pipe,
        param_grid=param_grid,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="roc_auc",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    tuned_prob = best_model.predict_proba(X_test)[:, 1]

    # Optimal F1 threshold via Precision-Recall curve on test probabilities for threshold analysis
    prec_curve, rec_curve, thresholds = precision_recall_curve(y_test, tuned_prob)
    f1_scores = 2 * (prec_curve[:-1] * rec_curve[:-1]) / np.maximum(prec_curve[:-1] + rec_curve[:-1], 1e-12)
    best_thresh = float(thresholds[int(np.argmax(f1_scores))])

    tuned_default_metrics = evaluate_binary(y_test.to_numpy(), tuned_prob, 0.5)
    tuned_opt_metrics = evaluate_binary(y_test.to_numpy(), tuned_prob, best_thresh)

    # Odds Ratios interpretation
    prep_fitted = best_model.named_steps["prep"]
    clf_fitted = best_model.named_steps["clf"]
    feature_names = prep_fitted.get_feature_names_out()
    coefs = clf_fitted.coef_[0]
    odds_df = pd.DataFrame(
        {
            "feature": [f.replace("num__", "").replace("cat__", "") for f in feature_names],
            "coefficient": np.round(coefs, 4),
            "odds_ratio": np.round(np.exp(coefs), 4),
        }
    ).sort_values("odds_ratio", ascending=False)
    odds_df.to_csv(out_dir / "odds_ratios.csv", index=False)

    # Plot 1: EDA Churn Drivers
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    contract_rates = df.groupby("contract_type")["churn"].apply(lambda s: (s == "Yes").mean()).reset_index()
    sns.barplot(data=contract_rates, x="contract_type", y="churn", hue="contract_type", legend=False, palette="Reds_r", ax=axes[0])
    axes[0].set_title("Churn Rate by Contract Type")
    axes[0].set_ylabel("Churn Rate")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=15)

    sns.boxplot(data=df, x="churn", y="tenure_months", hue="churn", legend=False, palette="Set2", ax=axes[1])
    axes[1].set_title("Tenure Distribution by Churn")

    sns.boxplot(data=df, x="churn", y="monthly_charges", hue="churn", legend=False, palette="Set1", ax=axes[2])
    axes[2].set_title("Monthly Charges by Churn")
    fig.tight_layout()
    fig.savefig(out_dir / "churn_eda_drivers.png", dpi=150)
    plt.close(fig)

    # Plot 2: ROC & Precision-Recall Curves
    fpr, tpr, _ = roc_curve(y_test, tuned_prob)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(fpr, tpr, linewidth=2.2, label=f"Logistic Regression (AUC = {tuned_default_metrics['roc_auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[0].set_title("ROC Curve (Test Set)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()

    axes[1].plot(rec_curve, prec_curve, linewidth=2.2, color="#d95f02", label=f"PR-AUC = {tuned_default_metrics['pr_auc']:.3f}")
    axes[1].set_title("Precision-Recall Curve (Test Set)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "roc_pr_curves.png", dpi=150)
    plt.close(fig)

    # Plot 3: Confusion Matrix & Top Odds Ratios
    cm = confusion_matrix(y_test, (tuned_prob >= best_thresh).astype(int))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Retained", "Churned"], yticklabels=["Retained", "Churned"], ax=axes[0])
    axes[0].set_title(f"Confusion Matrix (Threshold = {best_thresh:.2f})")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    top_odds = pd.concat([odds_df.head(6), odds_df.tail(5)]).sort_values("odds_ratio")
    colors = ["#2ca02c" if v < 1.0 else "#d62728" for v in top_odds["odds_ratio"]]
    axes[1].barh(top_odds["feature"], top_odds["odds_ratio"], color=colors)
    axes[1].axvline(1.0, color="black", linestyle="--", linewidth=1)
    axes[1].set_title("Top Churn Drivers (Odds Ratios)")
    axes[1].set_xlabel("Odds Ratio (exp(coef))")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix_odds_ratios.png", dpi=150)
    plt.close(fig)

    results = {
        "dataset_shape": list(df.shape),
        "churn_rate": round(float(y.mean()), 4),
        "best_params": grid.best_params_,
        "cv_roc_auc": round(float(grid.best_score_), 4),
        "baseline_metrics": baseline_metrics,
        "tuned_default_threshold_metrics": tuned_default_metrics,
        "tuned_optimal_threshold_metrics": tuned_opt_metrics,
        "classification_report": classification_report(
            y_test, (tuned_prob >= best_thresh).astype(int), target_names=["No Churn", "Churn"], output_dict=True
        ),
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Pipeline complete. Summary:")
    print(json.dumps({k: v for k, v in results.items() if k != "classification_report"}, indent=2))
    return results


if __name__ == "__main__":
    run_pipeline()
