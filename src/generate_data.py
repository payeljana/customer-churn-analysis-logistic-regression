"""Deterministic dataset generator for Customer Churn Analysis using Logistic Regression."""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_customer_churn_dataset(n_samples: int = 3000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    customer_id = [f"CUST-{10000 + i}" for i in range(n_samples)]
    gender = rng.choice(["Female", "Male"], size=n_samples)
    senior_citizen = rng.choice([0, 1], size=n_samples, p=[0.83, 0.17])
    partner = rng.choice(["Yes", "No"], size=n_samples, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], size=n_samples, p=[0.30, 0.70])

    contract_type = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_samples,
        p=[0.55, 0.24, 0.21],
    )
    tenure_months = np.where(
        contract_type == "Month-to-month",
        rng.integers(1, 36, n_samples),
        np.where(contract_type == "One year", rng.integers(12, 56, n_samples), rng.integers(24, 73, n_samples)),
    )
    internet_service = rng.choice(["Fiber optic", "DSL", "No"], size=n_samples, p=[0.45, 0.35, 0.20])
    online_security = np.where(
        internet_service == "No",
        "No internet service",
        rng.choice(["Yes", "No"], size=n_samples, p=[0.36, 0.64]),
    )
    tech_support = np.where(
        internet_service == "No",
        "No internet service",
        rng.choice(["Yes", "No"], size=n_samples, p=[0.35, 0.65]),
    )
    paperless_billing = rng.choice(["Yes", "No"], size=n_samples, p=[0.60, 0.40])
    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        size=n_samples,
        p=[0.35, 0.22, 0.22, 0.21],
    )
    support_tickets_90d = rng.poisson(lam=1.4, size=n_samples)

    base_charge = np.where(internet_service == "Fiber optic", 74.0, np.where(internet_service == "DSL", 46.0, 22.0))
    monthly_charges = np.clip(
        base_charge
        + np.where(online_security == "Yes", 8.5, 0.0)
        + np.where(tech_support == "Yes", 9.0, 0.0)
        + rng.normal(0, 9.5, n_samples),
        18.0,
        125.0,
    )
    total_charges = np.maximum(monthly_charges * tenure_months + rng.normal(0, 40.0, n_samples), monthly_charges)

    # Logistic latent score for realistic churn drivers
    logit = (
        -1.35
        + 1.35 * (contract_type == "Month-to-month")
        - 0.75 * (contract_type == "Two year")
        - 0.038 * tenure_months
        + 0.025 * (monthly_charges - 55.0)
        + 0.55 * (internet_service == "Fiber optic")
        - 0.60 * (online_security == "Yes")
        - 0.55 * (tech_support == "Yes")
        + 0.45 * (payment_method == "Electronic check")
        + 0.35 * senior_citizen
        + 0.30 * (paperless_billing == "Yes")
        + 0.42 * support_tickets_90d
        + rng.normal(0, 0.35, n_samples)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = np.where(rng.uniform(0, 1, n_samples) < prob, "Yes", "No")

    return pd.DataFrame(
        {
            "customer_id": customer_id,
            "gender": gender,
            "senior_citizen": senior_citizen,
            "partner": partner,
            "dependents": dependents,
            "tenure_months": tenure_months,
            "contract_type": contract_type,
            "internet_service": internet_service,
            "online_security": online_security,
            "tech_support": tech_support,
            "paperless_billing": paperless_billing,
            "payment_method": payment_method,
            "support_tickets_90d": support_tickets_90d,
            "monthly_charges": np.round(monthly_charges, 2),
            "total_charges": np.round(total_charges, 2),
            "churn": churn,
        }
    )


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "data" / "telco_customer_churn.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_customer_churn_dataset()
    df.to_csv(out_path, index=False)
    churn_rate = (df["churn"] == "Yes").mean()
    print(f"Saved dataset with shape {df.shape} (churn rate={churn_rate:.2%}) to {out_path}")


if __name__ == "__main__":
    main()
