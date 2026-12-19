import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)

from lightgbm import LGBMClassifier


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

OUTPUT_FIGURES = (
    BASE_DIR
    / "outputs"
    / "figures"
)

OUTPUT_REPORTS = (
    BASE_DIR
    / "outputs"
    / "reports"
)

OUTPUT_FIGURES.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_REPORTS.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# CONFIGURATION
# ============================================================

TEST_SIZE = 0.20
RANDOM_STATE = 42


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("Loading processed dataset...")

    df = pd.read_csv(DATA_FILE)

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
# PREPARE FEATURES
# ============================================================

def prepare_features(X):

    categorical_columns = X.select_dtypes(
        include=["object", "bool"]
    ).columns

    numerical_columns = X.select_dtypes(
        include=[
            "int64",
            "float64",
            "int32",
            "float32"
        ]
    ).columns

    X = X.copy()

    # Convert categorical variables to pandas category
    for column in categorical_columns:
        X[column] = X[column].astype("category")

    # Fill numerical missing values
    for column in numerical_columns:
        X[column] = X[column].fillna(
            X[column].median()
        )

    # Fill categorical missing values
    for column in categorical_columns:
        X[column] = X[column].fillna(
            "Unknown"
        )

    return X


# ============================================================
# CONFUSION MATRIX
# ============================================================

def create_confusion_matrix(
    y_test,
    predictions
):

    matrix = confusion_matrix(
        y_test,
        predictions
    )

    print("\nConfusion Matrix:")
    print(matrix)

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=[
            "Retained",
            "Churned"
        ]
    )

    display.plot()

    plt.title(
        "ChurnLens AI - Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_FIGURES
        / "confusion_matrix.png",
        dpi=300
    )

    plt.close()


# ============================================================
# ROC CURVE
# ============================================================

def create_roc_curve(
    y_test,
    probabilities
):

    false_positive_rate, true_positive_rate, _ = (
        roc_curve(
            y_test,
            probabilities
        )
    )

    roc_auc = auc(
        false_positive_rate,
        true_positive_rate
    )

    plt.figure()

    plt.plot(
        false_positive_rate,
        true_positive_rate,
        label=f"LightGBM (AUC = {roc_auc:.3f})"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.xlabel(
        "False Positive Rate"
    )

    plt.ylabel(
        "True Positive Rate"
    )

    plt.title(
        "ChurnLens AI - ROC Curve"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        OUTPUT_FIGURES
        / "roc_curve.png",
        dpi=300
    )

    plt.close()

    print(
        f"\nROC-AUC: {roc_auc:.4f}"
    )


# ============================================================
# PRECISION-RECALL CURVE
# ============================================================

def create_precision_recall_curve(
    y_test,
    probabilities
):

    precision, recall, _ = (
        precision_recall_curve(
            y_test,
            probabilities
        )
    )

    average_precision = (
        average_precision_score(
            y_test,
            probabilities
        )
    )

    plt.figure()

    plt.plot(
        recall,
        precision,
        label=f"LightGBM (AP = {average_precision:.3f})"
    )

    plt.xlabel(
        "Recall"
    )

    plt.ylabel(
        "Precision"
    )

    plt.title(
        "ChurnLens AI - Precision-Recall Curve"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        OUTPUT_FIGURES
        / "precision_recall_curve.png",
        dpi=300
    )

    plt.close()

    print(
        f"Average Precision: "
        f"{average_precision:.4f}"
    )


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def create_feature_importance(
    model
):

    # Extract the LightGBM classifier
    classifier = model.named_steps[
        "classifier"
    ]

    preprocessor = model.named_steps[
        "preprocessor"
    ]

    # Get transformed feature names
    feature_names = (
        preprocessor
        .get_feature_names_out()
    )

    importance = (
        classifier
        .feature_importances_
    )

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importance
    })

    importance_df = (
        importance_df
        .sort_values(
            "importance",
            ascending=False
        )
        .head(20)
    )

    print("\nTop 20 Features:")

    print(
        importance_df.to_string(
            index=False
        )
    )

    plt.figure(
        figsize=(10, 7)
    )

    plt.barh(
        importance_df["feature"][::-1],
        importance_df["importance"][::-1]
    )

    plt.xlabel(
        "Importance"
    )

    plt.ylabel(
        "Feature"
    )

    plt.title(
        "ChurnLens AI - Top Feature Importance"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_FIGURES
        / "feature_importance.png",
        dpi=300
    )

    plt.close()

    importance_df.to_csv(
        OUTPUT_REPORTS
        / "feature_importance.csv",
        index=False
    )


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

def save_classification_report(
    y_test,
    predictions
):

    report = classification_report(
        y_test,
        predictions,
        target_names=[
            "Retained",
            "Churned"
        ]
    )

    print("\nClassification Report:")
    print(report)

    with open(
        OUTPUT_REPORTS
        / "classification_report.txt",
        "w"
    ) as file:

        file.write(report)


# ============================================================
# MAIN EVALUATION
# ============================================================

def evaluate_model():

    X, y = load_data()

    X = prepare_features(X)

    # --------------------------------------------------------
    # Same split configuration as training
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = (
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
    # Load trained model
    # --------------------------------------------------------

    print(
        "\nLoading LightGBM model..."
    )

    model = joblib.load(
        MODEL_FILE
    )

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    predictions = model.predict(
        X_test
    )

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------

    save_classification_report(
        y_test,
        predictions
    )

    create_confusion_matrix(
        y_test,
        predictions
    )

    create_roc_curve(
        y_test,
        probabilities
    )

    create_precision_recall_curve(
        y_test,
        probabilities
    )

    create_feature_importance(
        model
    )

    print(
        "\n========================================"
    )

    print(
        "MODEL EVALUATION COMPLETE"
    )

    print(
        "========================================"
    )

    print(
        f"\nFigures saved to:\n"
        f"{OUTPUT_FIGURES}"
    )

    print(
        f"\nReports saved to:\n"
        f"{OUTPUT_REPORTS}"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    evaluate_model()