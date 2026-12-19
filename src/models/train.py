import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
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

MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(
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

def load_dataset():

    print("Loading processed dataset...")

    df = pd.read_csv(DATA_FILE)

    print(
        f"Dataset shape: "
        f"{df.shape[0]:,} rows × "
        f"{df.shape[1]} columns"
    )

    return df


# ============================================================
# PREPARE FEATURES
# ============================================================

def prepare_data(df):

    # Target
    y = df["churn"].astype(int)

    # Remove target and customer identifier
    X = df.drop(
        columns=[
            "churn",
            "customer_id",
        ],
        errors="ignore"
    )

    # Identify feature types
    categorical_features = X.select_dtypes(
        include=["object", "bool"]
    ).columns.tolist()

    numerical_features = X.select_dtypes(
        include=["int64", "float64", "int32", "float32"]
    ).columns.tolist()

    print(
        f"\nNumerical features: "
        f"{len(numerical_features)}"
    )

    print(
        f"Categorical features: "
        f"{len(categorical_features)}"
    )

    return (
        X,
        y,
        numerical_features,
        categorical_features
    )


# ============================================================
# PREPROCESSOR FOR LOGISTIC REGRESSION
# ============================================================

def create_logistic_preprocessor(
    numerical_features,
    categorical_features
):

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                numerical_features
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            ),
        ]
    )

    return preprocessor


# ============================================================
# PREPROCESSOR FOR LIGHTGBM
# ============================================================

def create_lightgbm_preprocessor(
    numerical_features,
    categorical_features
):

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                numerical_features
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            ),
        ]
    )

    return preprocessor


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_model(
    model_name,
    model,
    X_test,
    y_test
):

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities
    )

    matrix = confusion_matrix(
        y_test,
        predictions
    )

    print("\n" + "=" * 60)
    print(model_name)
    print("=" * 60)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")

    print("\nConfusion Matrix:")
    print(matrix)

    return {
        "model": model_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
    }


# ============================================================
# MAIN TRAINING
# ============================================================

def train_models():

    df = load_dataset()

    X, y, numerical_features, categorical_features = (
        prepare_data(df)
    )

    print("\nTarget distribution:")
    print(y.value_counts())

    # --------------------------------------------------------
    # Train/Test split
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nTrain samples:", len(X_train))
    print("Test samples :", len(X_test))

    # --------------------------------------------------------
    # Calculate class weight
    # --------------------------------------------------------

    negative_count = (y_train == 0).sum()
    positive_count = (y_train == 1).sum()

    scale_pos_weight = (
        negative_count / positive_count
    )

    print(
        f"\nLightGBM scale_pos_weight: "
        f"{scale_pos_weight:.2f}"
    )

    # ========================================================
    # LOGISTIC REGRESSION
    # ========================================================

    logistic_preprocessor = create_logistic_preprocessor(
        numerical_features,
        categorical_features
    )

    logistic_model = Pipeline(
        steps=[
            (
                "preprocessor",
                logistic_preprocessor
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE
                )
            ),
        ]
    )

    print("\nTraining Logistic Regression...")

    logistic_model.fit(
        X_train,
        y_train
    )

    logistic_results = evaluate_model(
        "LOGISTIC REGRESSION",
        logistic_model,
        X_test,
        y_test
    )

    joblib.dump(
        logistic_model,
        MODEL_DIR / "logistic_baseline.pkl"
    )

    # ========================================================
    # LIGHTGBM
    # ========================================================

    lightgbm_preprocessor = create_lightgbm_preprocessor(
        numerical_features,
        categorical_features
    )

    lightgbm_classifier = LGBMClassifier(
        objective="binary",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1,
    )

    lightgbm_model = Pipeline(
        steps=[
            (
                "preprocessor",
                lightgbm_preprocessor
            ),
            (
                "classifier",
                lightgbm_classifier
            ),
        ]
    )

    print("\nTraining LightGBM...")

    lightgbm_model.fit(
        X_train,
        y_train
    )

    lightgbm_results = evaluate_model(
        "LIGHTGBM",
        lightgbm_model,
        X_test,
        y_test
    )

    joblib.dump(
        lightgbm_model,
        MODEL_DIR / "churn_model.pkl"
    )

    # ========================================================
    # COMPARE MODELS
    # ========================================================

    results = pd.DataFrame(
        [
            logistic_results,
            lightgbm_results,
        ]
    )

    results = results.sort_values(
        by="roc_auc",
        ascending=False
    )

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    print(
        results.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    results.to_csv(
        BASE_DIR
        / "outputs"
        / "reports"
        / "model_comparison.csv",
        index=False
    )

    print("\nModels saved successfully.")

    print(
        f"LightGBM model:\n"
        f"{MODEL_DIR / 'churn_model.pkl'}"
    )

    print(
        f"Baseline model:\n"
        f"{MODEL_DIR / 'logistic_baseline.pkl'}"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    train_models()