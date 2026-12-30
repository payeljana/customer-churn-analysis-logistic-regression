from pathlib import Path
from src.train import run_pipeline


def test_customer_churn_pipeline():
    project_root = Path(__file__).resolve().parent.parent
    results = run_pipeline(project_root)

    assert results["tuned_default_threshold_metrics"]["roc_auc"] >= 0.80
    assert results["tuned_optimal_threshold_metrics"]["f1"] >= 0.70

    for fname in [
        "metrics.json",
        "odds_ratios.csv",
        "churn_eda_drivers.png",
        "roc_pr_curves.png",
        "confusion_matrix_odds_ratios.png",
    ]:
        assert (project_root / "outputs" / fname).exists()
