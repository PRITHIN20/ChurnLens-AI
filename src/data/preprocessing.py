import pandas as pd
import numpy as np
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

CUSTOMER_FILE = BASE_DIR / "data" / "raw" / "customer_data.csv"
TRANSACTION_FILE = BASE_DIR / "data" / "raw" / "transactions_data.csv"

OUTPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "processed_customer_data.csv"
)


# ============================================================
# CONFIGURATION
# ============================================================

OUTCOME_DAYS = 30


# ============================================================
# LOAD DATA
# ============================================================

def load_data():
    print("Loading customer data...")
    customers = pd.read_csv(CUSTOMER_FILE)

    print("Loading transaction data...")
    transactions = pd.read_csv(TRANSACTION_FILE)

    print(f"Customers loaded: {len(customers):,}")
    print(f"Transactions loaded: {len(transactions):,}")

    return customers, transactions


# ============================================================
# CLEAN TRANSACTION DATA
# ============================================================

def clean_transactions(transactions):
    transactions = transactions.copy()

    transactions["date"] = pd.to_datetime(
        transactions["date"],
        errors="coerce"
    )

    transactions["amount"] = pd.to_numeric(
        transactions["amount"],
        errors="coerce"
    )

    transactions = transactions.dropna(
        subset=["customer_id", "date", "amount"]
    )

    before = len(transactions)

    transactions = transactions.drop_duplicates()

    removed = before - len(transactions)

    print(f"Duplicate transactions removed: {removed:,}")

    return transactions


# ============================================================
# CREATE CUSTOMER BEHAVIOR FEATURES
# ============================================================

def create_transaction_features(transactions, cutoff_date):

    # Only information available BEFORE the prediction date
    historical = transactions[
        transactions["date"] <= cutoff_date
    ].copy()

    print(
        f"Historical transactions used: "
        f"{len(historical):,}"
    )

    # --------------------------------------------------------
    # Basic RFM features
    # --------------------------------------------------------

    grouped = historical.groupby("customer_id")

    features = grouped.agg(
        first_transaction_date=("date", "min"),
        last_transaction_date=("date", "max"),
        transaction_count=("date", "count"),
        total_transaction_amount=("amount", "sum"),
        average_transaction_amount=("amount", "mean"),
        transaction_amount_std=("amount", "std"),
        active_months=(
            "date",
            lambda x: x.dt.to_period("M").nunique()
        ),
    ).reset_index()

    # --------------------------------------------------------
    # Recency
    # --------------------------------------------------------

    features["recency_days"] = (
        cutoff_date
        - features["last_transaction_date"]
    ).dt.days

    # --------------------------------------------------------
    # Transaction type counts
    # --------------------------------------------------------

    type_counts = pd.crosstab(
        historical["customer_id"],
        historical["type"]
    )

    type_counts = type_counts.rename(
        columns={
            "Deposit": "deposit_count",
            "Payment": "payment_count",
            "Transfer": "transfer_count",
            "Withdrawal": "withdrawal_count",
        }
    ).reset_index()

    features = features.merge(
        type_counts,
        on="customer_id",
        how="left"
    )

    # --------------------------------------------------------
    # Recent activity
    # --------------------------------------------------------

    recent_30_start = cutoff_date - pd.Timedelta(days=30)

    recent_30 = historical[
        historical["date"] > recent_30_start
    ]

    recent_features = (
        recent_30
        .groupby("customer_id")
        .agg(
            transactions_last_30_days=("date", "count"),
            spending_last_30_days=("amount", "sum"),
        )
        .reset_index()
    )

    features = features.merge(
        recent_features,
        on="customer_id",
        how="left"
    )

    # --------------------------------------------------------
    # Previous 30-day activity
    # --------------------------------------------------------

    previous_30_start = cutoff_date - pd.Timedelta(days=60)

    previous_30 = historical[
        (historical["date"] > previous_30_start)
        & (historical["date"] <= recent_30_start)
    ]

    previous_features = (
        previous_30
        .groupby("customer_id")
        .agg(
            transactions_previous_30_days=("date", "count"),
            spending_previous_30_days=("amount", "sum"),
        )
        .reset_index()
    )

    features = features.merge(
        previous_features,
        on="customer_id",
        how="left"
    )

    # --------------------------------------------------------
    # Transaction trend
    # --------------------------------------------------------

    features["transaction_count_trend"] = (
        features["transactions_last_30_days"]
        - features["transactions_previous_30_days"]
    )

    features["spending_trend"] = (
        features["spending_last_30_days"]
        - features["spending_previous_30_days"]
    )

    # --------------------------------------------------------
    # Transaction frequency
    # --------------------------------------------------------

    features["transactions_per_active_month"] = (
        features["transaction_count"]
        / features["active_months"].replace(0, np.nan)
    )

    # --------------------------------------------------------
    # Fill numerical missing values
    # --------------------------------------------------------

    numeric_columns = features.select_dtypes(
        include=[np.number]
    ).columns

    features[numeric_columns] = features[
        numeric_columns
    ].fillna(0)

    return features


# ============================================================
# CREATE CHURN TARGET
# ============================================================

def create_churn_target(transactions, cutoff_date):

    outcome_start = cutoff_date + pd.Timedelta(days=1)

    outcome_end = (
        cutoff_date
        + pd.Timedelta(days=OUTCOME_DAYS)
    )

    outcome_transactions = transactions[
        (transactions["date"] >= outcome_start)
        & (transactions["date"] <= outcome_end)
    ]

    active_customers = set(
        outcome_transactions["customer_id"]
    )

    target = pd.DataFrame({
        "customer_id": transactions["customer_id"].unique()
    })

    target["churn"] = (
        ~target["customer_id"].isin(active_customers)
    ).astype(int)

    print(
        f"Outcome period: "
        f"{outcome_start.date()} → {outcome_end.date()}"
    )

    print(
        f"Churned customers: "
        f"{target['churn'].sum():,}"
    )

    print(
        f"Churn rate: "
        f"{target['churn'].mean() * 100:.2f}%"
    )

    return target


# ============================================================
# ADD SAFE CUSTOMER INFORMATION
# ============================================================

def add_customer_information(customers, features):

    # We intentionally exclude columns that may contain
    # future-period information or the dataset's existing
    # churn score.

    safe_columns = [
        "customer_id",
        "age",
        "gender",
        "location",
        "income_bracket",
        "occupation",
        "education_level",
        "marital_status",
        "household_size",
        "acquisition_channel",
        "savings_account",
        "credit_card",
        "personal_loan",
        "investment_account",
        "insurance_product",
        "auto_savings_enabled",
    ]

    available_columns = [
        column
        for column in safe_columns
        if column in customers.columns
    ]

    customer_info = customers[
        available_columns
    ].copy()

    result = customer_info.merge(
        features,
        on="customer_id",
        how="left"
    )

    return result


# ============================================================
# BUILD FINAL DATASET
# ============================================================

def build_dataset():

    customers, transactions = load_data()

    transactions = clean_transactions(
        transactions
    )

    # --------------------------------------------------------
    # Determine prediction cutoff
    # --------------------------------------------------------

    dataset_end = transactions["date"].max()

    cutoff_date = (
        dataset_end
        - pd.Timedelta(days=OUTCOME_DAYS)
    )

    print(
        f"\nDataset end date: "
        f"{dataset_end.date()}"
    )

    print(
        f"Feature cutoff date: "
        f"{cutoff_date.date()}"
    )

    # --------------------------------------------------------
    # Features
    # --------------------------------------------------------

    features = create_transaction_features(
        transactions,
        cutoff_date
    )

    # --------------------------------------------------------
    # Target
    # --------------------------------------------------------

    target = create_churn_target(
        transactions,
        cutoff_date
    )

    # --------------------------------------------------------
    # Customer information
    # --------------------------------------------------------

    result = add_customer_information(
        customers,
        features
    )

    # --------------------------------------------------------
    # Add churn target
    # --------------------------------------------------------

    result = result.merge(
        target,
        on="customer_id",
        how="left"
    )

    # Customers with no outcome activity are churned.
    result["churn"] = result["churn"].fillna(1).astype(int)

    # --------------------------------------------------------
    # Remove leakage columns
    # --------------------------------------------------------

    leakage_columns = [
        "churn_probability",
        "customer_segment",
        "last_transaction_date",
        "first_transaction_date",
    ]

    for column in leakage_columns:
        if column in result.columns:
            result = result.drop(columns=[column])

    # --------------------------------------------------------
    # Final cleanup
    # --------------------------------------------------------

    result = result.replace(
        [np.inf, -np.inf],
        np.nan
    )

    result = result.fillna(0)

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n========================================")
    print("DATASET CREATION COMPLETE")
    print("========================================")

    print(
        f"Final shape: "
        f"{result.shape[0]:,} rows × "
        f"{result.shape[1]} columns"
    )

    print(
        f"Churned: "
        f"{result['churn'].sum():,}"
    )

    print(
        f"Not churned: "
        f"{(result['churn'] == 0).sum():,}"
    )

    print(
        f"Churn rate: "
        f"{result['churn'].mean() * 100:.2f}%"
    )

    print(
        f"\nSaved to:\n{OUTPUT_FILE}"
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    build_dataset()