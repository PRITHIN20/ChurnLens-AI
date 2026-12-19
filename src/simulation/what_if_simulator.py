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
    / "what_if_scenarios.csv"
)


# ============================================================
# CONFIGURATION
# ============================================================

ACTIONABLE_FEATURES = [
    "transaction_count",
    "transactions_last_30_days",
    "spending_last_30_days",
    "recency_days",
]


# ============================================================
# LOAD MODEL AND DATA
# ============================================================

def load_resources():

    print("Loading customer data...")

    df = pd.read_csv(DATA_FILE)

    print("Loading LightGBM model...")

    model = joblib.load(MODEL_FILE)

    return df, model


# ============================================================
# GET HIGH-RISK CUSTOMER
# ============================================================

def get_high_risk_customer(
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

    probabilities = model.predict_proba(X)[:, 1]

    high_risk_position = probabilities.argmax()

    customer = df.iloc[
        [high_risk_position]
    ].copy()

    return customer, probabilities[
        high_risk_position
    ]


# ============================================================
# PREDICT CUSTOMER RISK
# ============================================================

def predict_risk(
    model,
    customer
):

    X = customer.drop(
        columns=[
            "customer_id",
            "churn"
        ],
        errors="ignore"
    )

    probability = model.predict_proba(
        X
    )[0, 1]

    return probability


# ============================================================
# CREATE WHAT-IF SCENARIO
# ============================================================

def create_scenario(
    customer,
    model,
    changes
):

    scenario = customer.copy()

    # Apply requested changes
    for feature, value in changes.items():

        if feature in scenario.columns:

            scenario.loc[
                scenario.index[0],
                feature
            ] = value

    # Predict new risk
    new_probability = predict_risk(
        model,
        scenario
    )

    return scenario, new_probability


# ============================================================
# VALIDATE SCENARIO
# ============================================================

def validate_scenario(
    original,
    scenario
):

    # --------------------------------------------------------
    # Transaction consistency
    # --------------------------------------------------------

    if (
        scenario[
            "transactions_last_30_days"
        ].iloc[0]
        >
        scenario[
            "transaction_count"
        ].iloc[0]
    ):

        return False

    # --------------------------------------------------------
    # Non-negative financial values
    # --------------------------------------------------------

    if (
        scenario[
            "spending_last_30_days"
        ].iloc[0] < 0
    ):

        return False

    # --------------------------------------------------------
    # Recency cannot be negative
    # --------------------------------------------------------

    if (
        scenario[
            "recency_days"
        ].iloc[0] < 0
    ):

        return False

    return True


# ============================================================
# RUN PREDEFINED SCENARIOS
# ============================================================

def run_scenarios(
    customer,
    model,
    original_probability
):

    scenarios = [

        {
            "scenario": "Increase Recent Activity",
            "changes": {
                "transactions_last_30_days": 3
            }
        },

        {
            "scenario": "Improve Recent Activity",
            "changes": {
                "transactions_last_30_days": 5,
                "recency_days": 30
            }
        },

        {
            "scenario": "Strong Engagement",
            "changes": {
                "transactions_last_30_days": 8,
                "spending_last_30_days": 500000,
                "recency_days": 20
            }
        },

        {
            "scenario": "High Engagement",
            "changes": {
                "transactions_last_30_days": 12,
                "spending_last_30_days": 1000000,
                "recency_days": 10
            }
        }

    ]

    results = []

    for item in scenarios:

        scenario_name = item[
            "scenario"
        ]

        changes = item[
            "changes"
        ]

        scenario, new_probability = (
            create_scenario(
                customer,
                model,
                changes
            )
        )

        if not validate_scenario(
            customer,
            scenario
        ):

            print(
                f"Skipped invalid scenario: "
                f"{scenario_name}"
            )

            continue

        risk_reduction = (
            original_probability
            - new_probability
        )

        results.append({

            "scenario": scenario_name,

            "original_churn_probability":
                original_probability,

            "simulated_churn_probability":
                new_probability,

            "risk_reduction":
                risk_reduction,

            "risk_reduction_percent":
                risk_reduction * 100,

            "transactions_last_30_days":
                scenario[
                    "transactions_last_30_days"
                ].iloc[0],

            "spending_last_30_days":
                scenario[
                    "spending_last_30_days"
                ].iloc[0],

            "recency_days":
                scenario[
                    "recency_days"
                ].iloc[0]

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
        "CHURNLENS AI - WHAT-IF SIMULATOR"
    )

    print(
        "========================================"
    )

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    df, model = load_resources()

    # --------------------------------------------------------
    # Select high-risk customer
    # --------------------------------------------------------

    customer, original_probability = (
        get_high_risk_customer(
            df,
            model
        )
    )

    customer_id = customer[
        "customer_id"
    ].iloc[0]

    print(
        f"\nCustomer ID: {customer_id}"
    )

    print(
        f"Original churn risk: "
        f"{original_probability * 100:.2f}%"
    )

    print(
        "\nCurrent behavioral profile:"
    )

    print(
        customer[
            [
                "transaction_count",
                "transactions_last_30_days",
                "spending_last_30_days",
                "recency_days"
            ]
        ].to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Run scenarios
    # --------------------------------------------------------

    print(
        "\nRunning what-if scenarios..."
    )

    results = run_scenarios(
        customer,
        model,
        original_probability
    )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print(
        "\nWHAT-IF RESULTS"
    )

    print(
        "========================================"
    )

    if results.empty:

        print(
            "No valid scenarios generated."
        )

        return

    display_columns = [
        "scenario",
        "original_churn_probability",
        "simulated_churn_probability",
        "risk_reduction_percent"
    ]

    print(
        results[
            display_columns
        ].to_string(
            index=False
        )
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
        "\nSaved to:"
    )

    print(
        OUTPUT_FILE
    )

    print(
        "\nWHAT-IF SIMULATION COMPLETE"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()