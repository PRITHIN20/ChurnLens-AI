import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split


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

OUTPUT_DIR = (
    BASE_DIR
    / "outputs"
    / "figures"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# CONFIGURATION
# ============================================================

TEST_SIZE = 0.20
RANDOM_STATE = 42
SHAP_SAMPLE_SIZE = 1000


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("Loading processed dataset...")

    df = pd.read_csv(
        DATA_FILE
    )

    X = df.drop(
        columns=[
            "churn",
            "customer_id"
        ],
        errors="ignore"
    )

    y = df["churn"].astype(int)

    return X, y


# ============================================================
# PREPARE DATA
# ============================================================

def prepare_data(X):

    X = X.copy()

    categorical_columns = X.select_dtypes(
        include=[
            "object",
            "bool"
        ]
    ).columns

    numerical_columns = X.select_dtypes(
        include=[
            "int64",
            "float64",
            "int32",
            "float32"
        ]
    ).columns

    for column in numerical_columns:

        X[column] = X[column].fillna(
            X[column].median()
        )

    for column in categorical_columns:

        X[column] = X[column].fillna(
            "Unknown"
        )

    return X


# ============================================================
# CREATE SHAP EXPLAINER
# ============================================================

def create_explainer(model):

    classifier = model.named_steps[
        "classifier"
    ]

    preprocessor = model.named_steps[
        "preprocessor"
    ]

    explainer = shap.TreeExplainer(
        classifier
    )

    return (
        explainer,
        preprocessor
    )


# ============================================================
# TRANSFORM DATA
# ============================================================

def transform_data(
    preprocessor,
    X
):

    transformed_data = (
        preprocessor.transform(X)
    )

    if hasattr(
        transformed_data,
        "toarray"
    ):

        transformed_data = (
            transformed_data.toarray()
        )

    feature_names = (
        preprocessor
        .get_feature_names_out()
    )

    transformed_df = pd.DataFrame(
        transformed_data,
        columns=feature_names,
        index=X.index
    )

    return (
        transformed_df,
        feature_names
    )


# ============================================================
# GET SHAP VALUES
# ============================================================

def get_shap_values(
    explainer,
    transformed_df
):

    shap_values = explainer.shap_values(
        transformed_df
    )

    # Binary classification compatibility
    if isinstance(
        shap_values,
        list
    ):

        shap_values = shap_values[1]

    return shap_values


# ============================================================
# GLOBAL SHAP ANALYSIS
# ============================================================

def create_global_explanation(
    explainer,
    preprocessor,
    X_sample
):

    print(
        "\nCreating global SHAP explanation..."
    )

    transformed_df, feature_names = (
        transform_data(
            preprocessor,
            X_sample
        )
    )

    shap_values = get_shap_values(
        explainer,
        transformed_df
    )

    # --------------------------------------------------------
    # SHAP summary plot
    # --------------------------------------------------------

    plt.figure()

    shap.summary_plot(
        shap_values,
        transformed_df,
        show=False,
        max_display=20
    )

    plt.title(
        "ChurnLens AI - Global SHAP Feature Impact"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR
        / "shap_summary.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # Mean absolute SHAP importance
    # --------------------------------------------------------

    mean_abs_shap = np.abs(
        shap_values
    ).mean(
        axis=0
    )

    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": mean_abs_shap
        }
    )

    importance = (
        importance
        .sort_values(
            "mean_abs_shap",
            ascending=False
        )
        .head(20)
    )

    print(
        "\nTop SHAP Features:"
    )

    print(
        importance.to_string(
            index=False
        )
    )

    importance.to_csv(
        OUTPUT_DIR
        / "shap_feature_importance.csv",
        index=False
    )

    return (
        shap_values,
        transformed_df,
        feature_names
    )


# ============================================================
# CREATE LOCAL SHAP EXPLANATION
# ============================================================

def create_local_explanation(
    explainer,
    preprocessor,
    customer
):

    """
    Create a SHAP explanation for ONE selected customer.

    Returns:
        shap.Explanation

    The dashboard can use this object to display
    a customer-specific waterfall chart.
    """

    # --------------------------------------------------------
    # Transform selected customer
    # --------------------------------------------------------

    transformed_df, feature_names = (
        transform_data(
            preprocessor,
            customer
        )
    )

    # --------------------------------------------------------
    # Calculate SHAP values
    # --------------------------------------------------------

    shap_values = get_shap_values(
        explainer,
        transformed_df
    )

    # --------------------------------------------------------
    # Selected customer is the only row
    # --------------------------------------------------------

    customer_data = (
        transformed_df.iloc[0]
    )

    customer_shap = (
        shap_values[0]
    )

    # --------------------------------------------------------
    # Expected value
    # --------------------------------------------------------

    expected_value = (
        explainer.expected_value
    )

    if isinstance(
        expected_value,
        np.ndarray
    ):

        expected_value = (
            expected_value[0]
        )

    # --------------------------------------------------------
    # SHAP Explanation object
    # --------------------------------------------------------

    explanation = shap.Explanation(
        values=customer_shap,
        base_values=expected_value,
        data=customer_data.values,
        feature_names=feature_names
    )

    return explanation


# ============================================================
# SAVE LOCAL WATERFALL
# ============================================================

def save_local_waterfall(
    explanation,
    output_path=None
):

    if output_path is None:

        output_path = (
            OUTPUT_DIR
            / "shap_waterfall.png"
        )

    plt.figure()

    shap.plots.waterfall(
        explanation,
        max_display=15,
        show=False
    )

    plt.title(
        "ChurnLens AI - Individual Customer Explanation"
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    return output_path


# ============================================================
# MAIN SHAP ANALYSIS
# ============================================================

def run_shap_analysis():

    print(
        "========================================"
    )

    print(
        "CHURNLENS AI - SHAP ANALYSIS"
    )

    print(
        "========================================"
    )

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    X, y = load_data()

    X = prepare_data(
        X
    )

    # --------------------------------------------------------
    # Same test split as training
    # --------------------------------------------------------

    _, X_test, _, y_test = (
        train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y
        )
    )

    print(
        f"Test samples: {len(X_test):,}"
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    print(
        "\nLoading LightGBM model..."
    )

    model = joblib.load(
        MODEL_FILE
    )

    # --------------------------------------------------------
    # Create SHAP explainer
    # --------------------------------------------------------

    explainer, preprocessor = (
        create_explainer(
            model
        )
    )

    # --------------------------------------------------------
    # Representative sample
    # --------------------------------------------------------

    sample_size = min(
        SHAP_SAMPLE_SIZE,
        len(X_test)
    )

    X_sample = X_test.sample(
        n=sample_size,
        random_state=RANDOM_STATE
    )

    # --------------------------------------------------------
    # Global explanation
    # --------------------------------------------------------

    (
        shap_values,
        transformed_df,
        feature_names
    ) = create_global_explanation(
        explainer,
        preprocessor,
        X_sample
    )

    # --------------------------------------------------------
    # Local explanation
    # --------------------------------------------------------

    first_customer = (
        X_sample.iloc[
            [0]
        ]
    )

    explanation = (
        create_local_explanation(
            explainer,
            preprocessor,
            first_customer
        )
    )

    save_local_waterfall(
        explanation
    )

    # --------------------------------------------------------
    # Complete
    # --------------------------------------------------------

    print(
        "\n========================================"
    )

    print(
        "SHAP ANALYSIS COMPLETE"
    )

    print(
        "========================================"
    )

    print(
        "\nGenerated:"
    )

    print(
        "  shap_summary.png"
    )

    print(
        "  shap_waterfall.png"
    )

    print(
        "  shap_feature_importance.csv"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    run_shap_analysis()