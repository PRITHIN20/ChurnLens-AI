import pandas as pd
import numpy as np
import joblib
import dice_ml

from dice_ml import Dice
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
    / "validated_counterfactuals.csv"
)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42


# Only behavioral variables that can reasonably be used
# for what-if simulations.
ACTIONABLE_FEATURES = [
    "transaction_count",
    "transactions_last_30_days",
    "spending_last_30_days",
    "recency_days",
]


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("Loading processed dataset...")

    return pd.read_csv(DATA_FILE)


# ============================================================
# PREPARE DATA
# ============================================================

def prepare_data(df):

    return df.drop(
        columns=["customer_id"],
        errors="ignore"
    ).copy()


# ============================================================
# CREATE REALISTIC FEATURE RANGES
# ============================================================

def create_feature_ranges(data):

    ranges = {}

    for column in ACTIONABLE_FEATURES:

        low = data[column].quantile(0.01)
        high = data[column].quantile(0.99)

        ranges[column] = [
            float(low),
            float(high)
        ]

    # Recency has an obvious business interpretation.
    ranges["recency_days"] = [
        0.0,
        60.0
    ]

    print("\nRealistic counterfactual ranges:")

    for feature, values in ranges.items():

        print(
            f"{feature}: "
            f"{values[0]:.2f} → "
            f"{values[1]:.2f}"
        )

    return ranges


# ============================================================
# CREATE DICE DATA
# ============================================================

def create_dice_data(
    data,
    feature_ranges
):

    feature_columns = [
        column
        for column in data.columns
        if column != "churn"
    ]

    categorical_features = data[
        feature_columns
    ].select_dtypes(
        include=["object", "bool"]
    ).columns.tolist()

    continuous_features = [
        column
        for column in feature_columns
        if column not in categorical_features
    ]

    dice_data = dice_ml.Data(
        dataframe=data,
        continuous_features=continuous_features,
        categorical_features=categorical_features,
        outcome_name="churn"
    )

    return dice_data


# ============================================================
# CREATE DICE MODEL
# ============================================================

def create_dice_model():

    model = joblib.load(
        MODEL_FILE
    )

    return dice_ml.Model(
        model=model,
        backend="sklearn",
        model_type="classifier"
    )


# ============================================================
# FIND HIGH-RISK CUSTOMER
# ============================================================

def find_high_risk_customer(
    data,
    model
):

    X = data.drop(
        columns=["churn"]
    )

    probabilities = model.predict_proba(
        X
    )[:, 1]

    index = probabilities.argmax()

    query = X.iloc[
        [index]
    ].copy()

    probability = probabilities[index]

    return query, probability, index


# ============================================================
# VALIDATE COUNTERFACTUALS
# ============================================================

def validate_counterfactuals(
    model,
    original,
    candidates,
    feature_ranges
):

    candidates = candidates.copy()

    candidates = candidates.drop(
        columns=["churn"],
        errors="ignore"
    )

    # --------------------------------------------------------
    # Check realistic ranges
    # --------------------------------------------------------

    for feature, (minimum, maximum) in (
        feature_ranges.items()
    ):

        candidates = candidates[
            (candidates[feature] >= minimum)
            &
            (candidates[feature] <= maximum)
        ]

    if candidates.empty:
        return candidates

    # --------------------------------------------------------
    # Remove duplicate scenarios
    # --------------------------------------------------------

    candidates = candidates.drop_duplicates()

    # --------------------------------------------------------
    # Model prediction
    # --------------------------------------------------------

    probabilities = model.predict_proba(
        candidates
    )[:, 1]

    candidates[
        "predicted_churn_probability"
    ] = probabilities

    candidates[
        "predicted_class"
    ] = (
        probabilities >= 0.5
    ).astype(int)

    # --------------------------------------------------------
    # Risk reduction
    # --------------------------------------------------------

    original_probability = (
        model.predict_proba(
            original
        )[0, 1]
    )

    candidates[
        "risk_reduction"
    ] = (
        original_probability
        - candidates[
            "predicted_churn_probability"
        ]
    )

    # Only keep genuine improvements
    candidates = candidates[
        candidates["risk_reduction"] > 0
    ]

    candidates = candidates.sort_values(
        by="predicted_churn_probability"
    )

    return candidates


# ============================================================
# MAIN
# ============================================================

def generate_counterfactuals():

    print(
        "========================================"
    )

    print(
        "CHURNLENS AI - REALISTIC COUNTERFACTUALS"
    )

    print(
        "========================================"
    )

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    df = load_data()

    data = prepare_data(df)

    model = joblib.load(
        MODEL_FILE
    )

    # --------------------------------------------------------
    # Realistic ranges
    # --------------------------------------------------------

    feature_ranges = create_feature_ranges(
        data
    )

    # --------------------------------------------------------
    # DiCE
    # --------------------------------------------------------

    print(
        "\nCreating DiCE interface..."
    )

    dice_data = create_dice_data(
        data,
        feature_ranges
    )

    dice_model = create_dice_model()

    explainer = Dice(
        dice_data,
        dice_model,
        method="random"
    )

    # --------------------------------------------------------
    # Select high-risk customer
    # --------------------------------------------------------

    query, current_probability, index = (
        find_high_risk_customer(
            data,
            model
        )
    )

    print(
        f"\nSelected customer index: "
        f"{index}"
    )

    print(
        f"Current churn risk: "
        f"{current_probability * 100:.2f}%"
    )

    # Show current values
    print("\nCurrent behavioral profile:")

    print(
        query[
            ACTIONABLE_FEATURES
        ].to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Generate counterfactuals
    # --------------------------------------------------------

    print(
        "\nGenerating realistic scenarios..."
    )

    result = explainer.generate_counterfactuals(
        query,
        total_CFs=20,
        desired_class=0,
        features_to_vary=ACTIONABLE_FEATURES,
        permitted_range=feature_ranges,
        random_seed=RANDOM_STATE
    )

    generated = (
        result
        .cf_examples_list[0]
        .final_cfs_df
        .copy()
    )

    print(
        f"Generated candidates: "
        f"{len(generated)}"
    )

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    validated = validate_counterfactuals(
        model,
        query,
        generated,
        feature_ranges
    )

    print(
        f"Risk-reducing candidates: "
        f"{len(validated)}"
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    if not validated.empty:

        validated = validated.head(5)

        OUTPUT_FILE.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        validated.to_csv(
            OUTPUT_FILE,
            index=False
        )

        print(
            "\nBest realistic scenarios:"
        )

        print(
            validated[
                [
                    "predicted_churn_probability",
                    "risk_reduction"
                ]
                + ACTIONABLE_FEATURES
            ].to_string(
                index=False
            )
        )

        print(
            f"\nSaved to:\n"
            f"{OUTPUT_FILE}"
        )

    else:

        print(
            "\nNo realistic risk-reducing "
            "counterfactual was found."
        )

        print(
            "No recommendation will be "
            "generated."
        )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    generate_counterfactuals()