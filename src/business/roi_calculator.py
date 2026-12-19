import pandas as pd
import joblib

from pathlib import Path


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "processed_customer_data.csv"
)

MODEL_FILE = (
    BASE_DIR
    / "models"
    / "churn_model.pkl"
)

OUTPUT_FILE = (
    BASE_DIR
    / "outputs"
    / "reports"
    / "roi_scenarios.csv"
)


# ============================================================
# CONFIGURATION
# ============================================================

# Example intervention costs.
# These are configurable assumptions for simulation,
# not actual company costs.

INTERVENTIONS = [
    {
        "name": "Retention Email",
        "cost": 500,
        "effect": 0.05
    },
    {
        "name": "Personalized Offer",
        "cost": 2000,
        "effect": 0.15
    },
    {
        "name": "Premium Retention Offer",
        "cost": 5000,
        "effect": 0.25
    },
    {
        "name": "High-Value Customer Incentive",
        "cost": 10000,
        "effect": 0.35
    }
]


# ============================================================
# LOAD DATA
# ============================================================

def load_resources():

    print("Loading customer data...")

    df = pd.read_csv(DATA_FILE)

    print("Loading LightGBM model...")

    model = joblib.load(MODEL_FILE)

    return df, model


# ============================================================
# FIND HIGH-RISK CUSTOMER
# ============================================================

def find_high_risk_customer(
    df,
    model
):

    X = df.drop(
        columns=[
            "customer_id",
            "churn"
        ],
        errors="ignore"
    )

    probabilities = model.predict_proba(
        X
    )[:, 1]

    index = probabilities.argmax()

    customer = df.iloc[
        [index]
    ].copy()

    probability = probabilities[index]

    return customer, probability


# ============================================================
# CALCULATE CUSTOMER VALUE
# ============================================================

def calculate_customer_value(
    customer
):

    # Use existing customer lifetime value
    # when available.

    if "customer_lifetime_value" in customer.columns:

        value = float(
            customer[
                "customer_lifetime_value"
            ].iloc[0]
        )

        return value

    # Fallback estimate
    if "total_transaction_amount" in customer.columns:

        return float(
            customer[
                "total_transaction_amount"
            ].iloc[0]
        )

    return 0.0


# ============================================================
# CALCULATE ROI
# ============================================================

def calculate_roi(
    churn_probability,
    customer_value,
    intervention_cost,
    intervention_effect
):

    # Expected revenue at risk
    revenue_at_risk = (
        churn_probability
        * customer_value
    )

    # Estimated reduction in churn risk
    risk_reduction = (
        churn_probability
        * intervention_effect
    )

    # Estimated revenue preserved
    revenue_saved = (
        risk_reduction
        * customer_value
    )

    # Net benefit
    net_benefit = (
        revenue_saved
        - intervention_cost
    )

    # ROI
    if intervention_cost > 0:

        roi = (
            net_benefit
            / intervention_cost
        )

    else:

        roi = 0

    return {
        "revenue_at_risk":
            revenue_at_risk,

        "estimated_risk_reduction":
            risk_reduction,

        "estimated_revenue_saved":
            revenue_saved,

        "intervention_cost":
            intervention_cost,

        "net_benefit":
            net_benefit,

        "roi":
            roi
    }


# ============================================================
# RUN ROI SIMULATION
# ============================================================

def run_roi_simulation(
    customer,
    churn_probability
):

    customer_value = (
        calculate_customer_value(
            customer
        )
    )

    results = []

    for intervention in INTERVENTIONS:

        metrics = calculate_roi(
            churn_probability,
            customer_value,
            intervention["cost"],
            intervention["effect"]
        )

        results.append({

            "intervention":
                intervention["name"],

            "churn_probability":
                churn_probability,

            "customer_lifetime_value":
                customer_value,

            "intervention_cost":
                intervention["cost"],

            "estimated_risk_reduction":
                metrics[
                    "estimated_risk_reduction"
                ],

            "estimated_revenue_saved":
                metrics[
                    "estimated_revenue_saved"
                ],

            "net_benefit":
                metrics[
                    "net_benefit"
                ],

            "roi":
                metrics[
                    "roi"
                ]

        })

    return pd.DataFrame(results)


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "========================================"
    )

    print(
        "CHURNLENS AI - ROI SIMULATOR"
    )

    print(
        "========================================"
    )

    # --------------------------------------------------------
    # Load resources
    # --------------------------------------------------------

    df, model = load_resources()

    # --------------------------------------------------------
    # Select high-risk customer
    # --------------------------------------------------------

    customer, churn_probability = (
        find_high_risk_customer(
            df,
            model
        )
    )

    customer_id = customer[
        "customer_id"
    ].iloc[0]

    customer_value = (
        calculate_customer_value(
            customer
        )
    )

    print(
        f"\nCustomer ID: {customer_id}"
    )

    print(
        f"Churn probability: "
        f"{churn_probability * 100:.2f}%"
    )

    print(
        f"Customer lifetime value: "
        f"{customer_value:,.2f}"
    )

    # --------------------------------------------------------
    # Run simulation
    # --------------------------------------------------------

    print(
        "\nRunning intervention simulations..."
    )

    results = run_roi_simulation(
        customer,
        churn_probability
    )

    # --------------------------------------------------------
    # Display
    # --------------------------------------------------------

    print(
        "\nROI RESULTS"
    )

    print(
        "========================================"
    )

    print(
        results[
            [
                "intervention",
                "intervention_cost",
                "estimated_revenue_saved",
                "net_benefit",
                "roi"
            ]
        ].to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Best intervention
    # --------------------------------------------------------

    best = results.loc[
        results["roi"].idxmax()
    ]

    print(
        "\nRECOMMENDED INTERVENTION"
    )

    print(
        "========================================"
    )

    print(
        f"Intervention: "
        f"{best['intervention']}"
    )

    print(
        f"Estimated ROI: "
        f"{best['roi'] * 100:.2f}%"
    )

    print(
        f"Estimated revenue saved: "
        f"{best['estimated_revenue_saved']:,.2f}"
    )

    print(
        f"Intervention cost: "
        f"{best['intervention_cost']:,.2f}"
    )

    print(
        f"Estimated net benefit: "
        f"{best['net_benefit']:,.2f}"
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        f"\nSaved to:\n{OUTPUT_FILE}"
    )

    print(
        "\nROI SIMULATION COMPLETE"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()