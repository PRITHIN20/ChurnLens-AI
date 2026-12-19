import sys
from pathlib import Path
import textwrap

import streamlit as st
import pandas as pd
import joblib
import numpy as np
import shap
import matplotlib.pyplot as plt


# Optional DiCE dependency for customer-specific counterfactuals.
try:
    import dice_ml
    from dice_ml import Dice
    DICE_AVAILABLE = True
except ImportError:
    dice_ml = None
    Dice = None
    DICE_AVAILABLE = False


# ============================================================
# PROJECT PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


# ============================================================
# PROJECT PATHS
# ============================================================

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

SHAP_IMAGE = (
    BASE_DIR
    / "outputs"
    / "figures"
    / "shap_summary.png"
)

SHAP_WATERFALL = (
    BASE_DIR
    / "outputs"
    / "figures"
    / "shap_waterfall.png"
)

SHAP_IMPORTANCE = (
    BASE_DIR
    / "outputs"
    / "figures"
    / "shap_feature_importance.csv"
)

ROI_FILE = (
    BASE_DIR
    / "outputs"
    / "reports"
    / "roi_scenarios.csv"
)

COUNTERFACTUAL_FILE = (
    BASE_DIR
    / "outputs"
    / "reports"
    / "validated_counterfactuals.csv"
)


# ============================================================
# COUNTERFACTUAL CONFIGURATION
# ============================================================

ACTIONABLE_FEATURES = [
    "transaction_count",
    "transactions_last_30_days",
    "spending_last_30_days",
    "recency_days",
]


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ChurnLens AI",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# HTML HELPER
# ============================================================

def render_html(html):
    """
    Render custom HTML directly without Markdown
    interpreting it as a code block.
    """
    st.html(
        textwrap.dedent(html).strip()
    )


# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_data():
    if not DATA_FILE.exists():
        st.error(f"Dataset not found:\n{DATA_FILE}")
        st.stop()

    return pd.read_csv(DATA_FILE)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():
    if not MODEL_FILE.exists():
        st.error(f"Model not found:\n{MODEL_FILE}")
        st.stop()

    return joblib.load(MODEL_FILE)


try:
    df = load_data()
    model = load_model()
except Exception as error:
    st.error("Unable to load project resources.")
    st.exception(error)
    st.stop()


# ============================================================
# PREDICT CUSTOMER RISK
# ============================================================

def predict_customer_risk(model, customer):
    X = customer.drop(
        columns=[
            "customer_id",
            "churn",
        ],
        errors="ignore",
    ).copy()

    probability = model.predict_proba(X)[0, 1]
    return float(probability)


# ============================================================
# RISK LEVEL
# ============================================================

def get_risk_level(probability):
    if probability >= 0.75:
        return "HIGH"
    elif probability >= 0.50:
        return "MEDIUM"
    return "LOW"


# ============================================================
# RISK CSS CLASS
# ============================================================

def get_risk_class(risk_level):
    if risk_level == "HIGH":
        return "risk-high"
    elif risk_level == "MEDIUM":
        return "risk-medium"
    return "risk-safe"


# ============================================================
# FEATURE NAME CLEANER
# ============================================================

def clean_feature_name(feature):
    name = str(feature)

    for prefix in [
        "numeric__",
        "categorical__",
        "onehot__",
        "num__",
        "cat__",
        "remainder__",
    ]:
        if name.startswith(prefix):
            name = name[len(prefix):]

    name = name.replace("_", " ")
    name = name.replace("-", " ")

    return name.strip().title()


# ============================================================
# DYNAMIC SHAP EXPLAINER
# ============================================================

@st.cache_resource
def load_shap_explainer():
    """
    Creates one TreeExplainer for the classifier inside the
    trained sklearn Pipeline.
    """
    try:
        classifier = model.named_steps["classifier"]
        preprocessor = model.named_steps["preprocessor"]

        explainer = shap.TreeExplainer(classifier)

        return explainer, preprocessor

    except Exception as error:
        return None, None


def get_transformed_customer(customer):
    """
    Transform the selected customer using the exact preprocessor
    stored inside the trained model pipeline.
    """
    preprocessor = model.named_steps["preprocessor"]

    X_customer = customer.drop(
        columns=[
            "customer_id",
            "churn",
        ],
        errors="ignore",
    ).copy()

    transformed = preprocessor.transform(X_customer)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    try:
        feature_names = (
            preprocessor.get_feature_names_out()
        )
    except Exception:
        feature_names = [
            f"Feature {index + 1}"
            for index in range(transformed.shape[1])
        ]

    transformed_df = pd.DataFrame(
        transformed,
        columns=feature_names,
    )

    return transformed_df


def get_customer_shap_explanation(customer):
    """
    Calculate fresh SHAP values for the currently selected
    customer.

    This is the important difference from the old static
    waterfall image: every selected customer gets a new
    explanation.
    """
    explainer, preprocessor = load_shap_explainer()

    if explainer is None or preprocessor is None:
        return None

    try:
        transformed_df = get_transformed_customer(
            customer
        )

        shap_values = explainer.shap_values(
            transformed_df
        )

        # ----------------------------------------------------
        # Handle different SHAP return formats.
        # ----------------------------------------------------

        if isinstance(shap_values, list):
            if len(shap_values) > 1:
                values = np.asarray(
                    shap_values[1]
                )
            else:
                values = np.asarray(
                    shap_values[0]
                )

        else:
            values = np.asarray(
                shap_values
            )

        # Some SHAP versions can return:
        # (samples, features, classes)
        if values.ndim == 3:
            values = values[0, :, 1]

        # Normal format:
        # (samples, features)
        elif values.ndim == 2:
            values = values[0]

        elif values.ndim != 1:
            values = values.reshape(-1)

        # ----------------------------------------------------
        # Expected/base value.
        # ----------------------------------------------------

        expected_value = explainer.expected_value

        if isinstance(
            expected_value,
            np.ndarray,
        ):
            expected_array = expected_value.reshape(-1)

            if expected_array.size > 1:
                base_value = float(
                    expected_array[1]
                )
            else:
                base_value = float(
                    expected_array[0]
                )
        else:
            base_value = float(
                expected_value
            )

        feature_names = list(
            transformed_df.columns
        )

        # Make sure dimensions agree.
        count = min(
            len(feature_names),
            len(values),
            transformed_df.shape[1],
        )

        details = pd.DataFrame(
            {
                "feature": feature_names[:count],
                "display_feature": [
                    clean_feature_name(feature)
                    for feature in feature_names[:count]
                ],
                "value": transformed_df.iloc[
                    0, :count
                ].to_numpy(),
                "impact": values[:count].astype(float),
            }
        )

        details["abs_impact"] = (
            details["impact"].abs()
        )

        details = details.sort_values(
            "abs_impact",
            ascending=False,
        ).reset_index(drop=True)

        return {
            "details": details,
            "base_value": base_value,
            "transformed": transformed_df,
        }

    except Exception as error:
        return {
            "details": pd.DataFrame(),
            "base_value": 0.0,
            "transformed": None,
            "error": str(error),
        }


# ============================================================
# DYNAMIC WATERFALL
# ============================================================

def render_dynamic_waterfall(
    shap_explanation,
    customer_id,
):
    """
    Display a new waterfall for the selected customer.

    The old SHAP_WATERFALL image is deliberately NOT used here.
    """
    if shap_explanation is None:
        st.error(
            "Unable to create the individual SHAP explanation."
        )
        return

    details = shap_explanation["details"]

    if details.empty:
        st.error(
            "No individual SHAP values were generated."
        )

        if shap_explanation.get("error"):
            st.caption(
                shap_explanation["error"]
            )

        return

    # --------------------------------------------------------
    # Keep the waterfall readable.
    # --------------------------------------------------------

    top = details.head(15).copy()

    values = top["impact"].to_numpy(
        dtype=float
    )

    feature_values = top["value"].to_numpy(
        dtype=float
    )

    feature_names = top[
        "display_feature"
    ].tolist()

    base_value = float(
        shap_explanation["base_value"]
    )

    try:
        explanation = shap.Explanation(
            values=values,
            base_values=base_value,
            data=feature_values,
            feature_names=feature_names,
        )

        # Clear previous matplotlib state so the selected
        # customer's chart cannot accidentally reuse an
        # earlier customer's figure.
        plt.close("all")

        shap.plots.waterfall(
            explanation,
            max_display=15,
            show=False,
        )

        fig = plt.gcf()

        fig.set_size_inches(
            11,
            7,
        )

        st.pyplot(
            fig,
            width="stretch",
        )

        plt.close(fig)

    except Exception:
        # ----------------------------------------------------
        # Fallback chart for SHAP versions where the waterfall
        # API behaves differently.
        # ----------------------------------------------------

        plot_df = top.sort_values(
            "impact"
        )

        fig, ax = plt.subplots(
            figsize=(11, 7)
        )

        ax.barh(
            plot_df["display_feature"],
            plot_df["impact"],
        )

        ax.axvline(
            0,
            linewidth=1,
        )

        ax.set_title(
            f"Individual SHAP Contributions — Customer {customer_id}"
        )

        ax.set_xlabel(
            "SHAP Contribution"
        )

        ax.set_ylabel(
            "Feature"
        )

        fig.tight_layout()

        st.pyplot(
            fig,
            width="stretch",
        )

        plt.close(fig)


# ============================================================
# CUSTOMER BEHAVIOR SUMMARY
# ============================================================

def get_customer_behavior_summary(customer):
    row = customer.iloc[0]

    items = []

    field_labels = {
        "transactions_last_30_days":
            "Transactions in last 30 days",
        "spending_last_30_days":
            "Spending in last 30 days",
        "recency_days":
            "Recency",
        "transaction_count":
            "Total transaction count",
        "active_months":
            "Active months",
        "spending_trend":
            "Spending trend",
        "customer_lifetime_value":
            "Customer lifetime value",
    }

    for column, label in field_labels.items():

        if column not in customer.columns:
            continue

        value = row[column]

        if pd.isna(value):
            continue

        if isinstance(
            value,
            (float, np.floating),
        ):

            if (
                "spending" in column
                or "value" in column
            ):
                formatted = (
                    f"{float(value):,.2f}"
                )
            else:
                formatted = (
                    f"{float(value):.2f}"
                )

        else:
            formatted = str(value)

        items.append(
            f"**{label}:** {formatted}"
        )

    return items


# ============================================================
# CHATBOT RESPONSE
# ============================================================

def build_chatbot_response(
    question,
    customer,
    probability,
    risk_level,
    shap_details,
):
    """
    Generate a customer-specific response using the same fresh
    SHAP values displayed in the individual explanation.
    """

    positive = [
        item
        for item in shap_details
        if item["impact"] > 0
    ]

    negative = [
        item
        for item in shap_details
        if item["impact"] < 0
    ]

    positive = sorted(
        positive,
        key=lambda item: item["impact"],
        reverse=True,
    )[:5]

    negative = sorted(
        negative,
        key=lambda item: item["impact"],
    )[:5]

    risk_text = (
        f"{probability * 100:.2f}%"
    )

    normalized_question = (
        question.lower().strip()
    )

    # --------------------------------------------------------
    # Exact routing first.
    # This prevents "risk" in the second question from being
    # incorrectly routed to the "why" response.
    # --------------------------------------------------------

    why_exact = {
        "why is this customer at risk?",
        "why is this customer at risk",
    }

    reduce_exact = {
        "how can i reduce this customer's churn risk?",
        "how can i reduce this customer's churn risk",
    }

    factor_exact = {
        "what are the main factors affecting this customer?",
        "what are the main factors affecting this customer",
    }

    summary_exact = {
        "give me a summary of this customer's churn situation.",
        "give me a summary of this customer's churn situation",
    }

    # --------------------------------------------------------
    # WHY
    # --------------------------------------------------------

    if (
        normalized_question in why_exact
        or (
            "why" in normalized_question
            and (
                "risk" in normalized_question
                or "churn" in normalized_question
                or "reason" in normalized_question
            )
        )
    ):

        if positive:
            positive_text = ", ".join(
                f"{clean_feature_name(item['feature'])} "
                f"(+{item['impact']:.3f})"
                for item in positive[:3]
            )
        else:
            positive_text = (
                "no strong positive SHAP drivers "
                "were identified"
            )

        if negative:
            negative_text = ", ".join(
                f"{clean_feature_name(item['feature'])} "
                f"({item['impact']:.3f})"
                for item in negative[:3]
            )
        else:
            negative_text = (
                "no strong protective SHAP drivers "
                "were identified"
            )

        return (
            f"### Why this customer is in {risk_level} risk\n\n"
            f"This customer has a predicted churn probability "
            f"of **{risk_text}**.\n\n"
            f"**Main factors increasing churn risk:** "
            f"{positive_text}.\n\n"
            f"**Factors currently reducing risk:** "
            f"{negative_text}.\n\n"
            "The SHAP values are calculated specifically for "
            "the selected customer. Positive SHAP values push "
            "the prediction toward higher churn risk, while "
            "negative values push it lower."
        )

    # --------------------------------------------------------
    # REDUCE
    # --------------------------------------------------------

    if (
        normalized_question in reduce_exact
        or any(
            word in normalized_question
            for word in [
                "reduce",
                "improve",
                "prevent",
                "retain",
                "save",
            ]
        )
    ):

        recommendations = []

        for item in positive[:4]:

            feature = clean_feature_name(
                item["feature"]
            )

            feature_lower = feature.lower()

            if "recency" in feature_lower:
                action = (
                    "Increase recent engagement and encourage "
                    "a new transaction."
                )

            elif "transaction" in feature_lower:
                action = (
                    "Investigate low activity and encourage "
                    "more frequent product usage."
                )

            elif "spending" in feature_lower:
                action = (
                    "Investigate the spending decline and "
                    "consider a targeted retention offer."
                )

            elif "support" in feature_lower:
                action = (
                    "Review recent support interactions and "
                    "resolve unresolved issues."
                )

            elif "tenure" in feature_lower:
                action = (
                    "Use a retention touchpoint appropriate "
                    "to the customer's lifecycle stage."
                )

            else:
                action = (
                    "Investigate this customer's behavior and "
                    "design a targeted retention intervention."
                )

            recommendations.append(
                f"- **{feature}** "
                f"({item['impact']:+.3f}) → {action}"
            )

        if not recommendations:
            recommendations.append(
                "- No dominant positive SHAP driver was found. "
                "Continue monitoring the customer's behavior."
            )

        return (
            "### How to reduce this customer's churn risk\n\n"
            f"Current predicted churn probability: "
            f"**{risk_text}**.\n\n"
            "**Recommended focus areas:**\n"
            + "\n".join(recommendations)
            + "\n\n"
            "Use the **What-If Simulator** to test behavioral "
            "changes and compare the resulting model predictions."
        )

    # --------------------------------------------------------
    # FACTORS
    # --------------------------------------------------------

    if (
        normalized_question in factor_exact
        or "factor" in normalized_question
        or "feature" in normalized_question
        or "affect" in normalized_question
    ):

        lines = [
            "### Main factors affecting this customer",
            "",
            f"Predicted churn probability: **{risk_text}**",
            "",
            "**Increasing churn risk:**",
        ]

        if positive:
            for item in positive:
                lines.append(
                    f"- **{clean_feature_name(item['feature'])}** "
                    f"→ +{item['impact']:.3f}"
                )
        else:
            lines.append(
                "- No positive SHAP contributors."
            )

        lines.extend(
            [
                "",
                "**Reducing churn risk:**",
            ]
        )

        if negative:
            for item in negative:
                lines.append(
                    f"- **{clean_feature_name(item['feature'])}** "
                    f"→ {item['impact']:.3f}"
                )
        else:
            lines.append(
                "- No negative SHAP contributors."
            )

        return "\n".join(lines)

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    if (
        normalized_question in summary_exact
        or "summary" in normalized_question
    ):

        behavior = (
            get_customer_behavior_summary(
                customer
            )
        )

        lines = [
            "### Customer Churn Summary",
            "",
            f"**Risk level:** {risk_level}",
            "",
            f"**Predicted churn probability:** {risk_text}",
            "",
            "**Customer profile:**",
        ]

        for item in behavior[:10]:
            lines.append(
                f"- {item}"
            )

        return "\n".join(lines)

    # --------------------------------------------------------
    # CUSTOM
    # --------------------------------------------------------

    return (
        "### ChurnLens AI\n\n"
        f"The selected customer currently has a "
        f"**{risk_level}** risk classification with a "
        f"predicted churn probability of **{risk_text}**.\n\n"
        "I can explain the main churn drivers, recommend "
        "retention focus areas, or summarize this customer."
    )


# ============================================================
# CHATBOT UI
# ============================================================

def render_customer_chatbot(
    customer,
    probability,
    risk_level,
    shap_details,
):

    st.markdown("---")

    st.subheader("AI Churn Assistant")

    st.caption(
        "This assistant uses the selected customer's current "
        "prediction and individual SHAP factors."
    )

    question_options = [
        "Why is this customer at risk?",
        "How can I reduce this customer's churn risk?",
        "What are the main factors affecting this customer?",
        "Give me a summary of this customer's churn situation.",
        "Custom question",
    ]

    selected_question = st.selectbox(
        "Choose a question",
        question_options,
        key="chatbot_question",
    )

    if selected_question == "Custom question":

        question = st.text_input(
            "Ask ChurnLens AI",
            placeholder=(
                "Example: Which factor should I focus on first?"
            ),
            key="chatbot_custom_question",
        )

    else:
        question = selected_question

    if st.button(
        "Ask ChurnLens AI",
        width="stretch",
        key="ask_churnlens_ai",
    ):

        if not question.strip():
            st.warning(
                "Please enter or select a question."
            )
            return

        if not shap_details:
            st.warning(
                "Customer-specific SHAP values could not be "
                "calculated."
            )
            return

        response = build_chatbot_response(
            question=question,
            customer=customer,
            probability=probability,
            risk_level=risk_level,
            shap_details=shap_details,
        )

        render_html(
            """
            <div class="ai-card">
                <div class="ai-title">
                    CHURNLENS AI
                </div>
            </div>
            """
        )

        st.markdown(response)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    textwrap.dedent(
        """
        <style>

        .stApp {
            background-color: #0F172A;
            color: #F8FAFC;
        }

        .main {
            background-color: #0F172A;
        }

        section[data-testid="stSidebar"] {
            background-color: #111827;
            border-right: 1px solid #334155;
        }

        h1, h2, h3 {
            color: #F8FAFC !important;
        }

        .metric-card {
            background-color: #1E293B;
            border: 1px solid #334155;
            border-radius: 14px;
            padding: 20px;
            min-height: 130px;
        }

        .metric-label {
            color: #94A3B8;
            font-size: 14px;
            margin-bottom: 8px;
        }

        .metric-value {
            color: #F8FAFC;
            font-size: 30px;
            font-weight: 700;
        }

        .risk-high {
            color: #EF4444;
            font-weight: 700;
        }

        .risk-medium {
            color: #F59E0B;
            font-weight: 700;
        }

        .risk-safe {
            color: #10B981;
            font-weight: 700;
        }

        .hero {
            background: linear-gradient(
                135deg,
                #1E293B,
                #172554
            );
            border: 1px solid #334155;
            border-radius: 18px;
            padding: 30px;
            margin-bottom: 25px;
        }

        .hero-title {
            font-size: 38px;
            font-weight: 800;
            color: #F8FAFC;
            margin-bottom: 8px;
        }

        .hero-subtitle {
            color: #94A3B8;
            font-size: 16px;
            line-height: 1.6;
        }

        .ai-card {
            background-color: #1E293B;
            border: 1px solid #334155;
            border-radius: 14px;
            padding: 22px;
            margin-bottom: 20px;
        }

        .ai-title {
            color: #6366F1;
            font-size: 15px;
            font-weight: 700;
            margin-bottom: 8px;
        }

        .ai-text {
            color: #E2E8F0;
            font-size: 15px;
            line-height: 1.6;
        }

        .stButton > button {
            border-radius: 8px;
            border: 1px solid #475569;
            background-color: #1E293B;
            color: #F8FAFC;
        }

        .stButton > button:hover {
            border-color: #6366F1;
            color: #F8FAFC;
        }

        [data-testid="stDataFrame"] {
            border: 1px solid #334155;
            border-radius: 10px;
        }

        </style>
        """
    ),
    unsafe_allow_html=True,
)


# ============================================================
# CUSTOMER-SPECIFIC COUNTERFACTUAL ENGINE
# ============================================================

@st.cache_resource
def load_dice_explainer():
    """
    Build the DiCE explainer from the same processed dataset and
    trained model used by the dashboard.

    The static validated_counterfactuals.csv is intentionally not
    used for customer mapping because the original generator only
    created scenarios for one highest-risk customer and removed the
    customer_id column before saving.
    """
    if not DICE_AVAILABLE:
        return None, None

    try:
        dice_training_data = df.drop(
            columns=["customer_id"],
            errors="ignore",
        ).copy()

        feature_columns = [
            column
            for column in dice_training_data.columns
            if column != "churn"
        ]

        categorical_features = dice_training_data[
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
            dataframe=dice_training_data,
            continuous_features=continuous_features,
            categorical_features=categorical_features,
            outcome_name="churn",
        )

        dice_model = dice_ml.Model(
            model=model,
            backend="sklearn",
            model_type="classifier",
        )

        explainer = Dice(
            dice_data,
            dice_model,
            method="random",
        )

        return explainer, dice_training_data

    except Exception as error:
        return None, str(error)


@st.cache_data
def get_counterfactual_ranges(training_data):
    """Return realistic business ranges for actionable variables."""
    ranges = {}

    for feature in ACTIONABLE_FEATURES:
        if feature not in training_data.columns:
            continue

        low = training_data[feature].quantile(0.01)
        high = training_data[feature].quantile(0.99)

        ranges[feature] = [
            float(low),
            float(high),
        ]

    # Recency has a direct business meaning and the existing
    # generator explicitly constrained it to 0–60 days.
    if "recency_days" in training_data.columns:
        ranges["recency_days"] = [0.0, 60.0]

    return ranges


def _normalise_counterfactual_values(counterfactuals):
    """Round naturally discrete behavioral features."""
    result = counterfactuals.copy()

    for feature in [
        "transaction_count",
        "transactions_last_30_days",
        "recency_days",
    ]:
        if feature in result.columns:
            result[feature] = np.rint(
                pd.to_numeric(
                    result[feature],
                    errors="coerce",
                )
            ).astype(int)

    if "spending_last_30_days" in result.columns:
        result["spending_last_30_days"] = pd.to_numeric(
            result["spending_last_30_days"],
            errors="coerce",
        )

    return result


def get_counterfactual_action(original, scenario):
    """Translate the largest behavioral changes into a retention action."""
    original_row = original.iloc[0]
    changes = []

    for feature in ACTIONABLE_FEATURES:
        if feature not in original.columns or feature not in scenario.columns:
            continue

        old = float(pd.to_numeric(original_row[feature], errors="coerce"))

        scenario_value = scenario[feature]
        if isinstance(scenario_value, pd.Series):
            scenario_value = scenario_value.iloc[0]

        new = float(pd.to_numeric(scenario_value, errors="coerce"))

        if not (np.isfinite(old) and np.isfinite(new)):
            continue

        if np.isclose(old, new):
            continue

        delta = new - old
        changes.append((feature, old, new, delta))

    if not changes:
        return "Maintain current engagement"

    # Prefer the most directly actionable change when several
    # variables move in the same counterfactual.
    priority = {
        "recency_days": 4,
        "transactions_last_30_days": 3,
        "spending_last_30_days": 2,
        "transaction_count": 1,
    }

    changes.sort(
        key=lambda item: (
            priority.get(item[0], 0),
            abs(item[3]),
        ),
        reverse=True,
    )

    feature, old, new, delta = changes[0]

    if feature == "recency_days" and delta < 0:
        return "Run a re-engagement campaign to bring the customer back sooner"

    if feature == "transactions_last_30_days" and delta > 0:
        return "Encourage more recent account activity and transactions"

    if feature == "spending_last_30_days" and delta > 0:
        return "Use a relevant offer or engagement incentive to increase recent spending"

    if feature == "transaction_count" and delta > 0:
        return "Encourage more regular transactions and account usage"

    return "Use a targeted retention intervention focused on recent customer activity"


def generate_customer_counterfactuals(customer, total_cfs=5):
    """
    Generate fresh DiCE counterfactuals for the customer currently
    selected in the dashboard.

    Returns a dictionary containing current risk and validated
    risk-reducing scenarios, or an error message.
    """
    if not DICE_AVAILABLE:
        return {
            "error": (
                "DiCE is not installed. Install it with "
                "pip install dice-ml to enable counterfactual recommendations."
            )
        }

    explainer, training_data_or_error = load_dice_explainer()

    if explainer is None:
        return {
            "error": str(training_data_or_error)
        }

    training_data = training_data_or_error
    current_probability = predict_customer_risk(
        model,
        customer,
    )

    query = customer.drop(
        columns=["customer_id", "churn"],
        errors="ignore",
    ).copy()

    feature_ranges = get_counterfactual_ranges(
        training_data
    )

    permitted_features = [
        feature
        for feature in ACTIONABLE_FEATURES
        if feature in query.columns and feature in feature_ranges
    ]

    if not permitted_features:
        return {
            "error": "No actionable behavioral features are available for counterfactual simulation."
        }

    try:
        result = explainer.generate_counterfactuals(
            query,
            total_CFs=max(8, total_cfs),
            desired_class=0,
            features_to_vary=permitted_features,
            permitted_range={
                feature: feature_ranges[feature]
                for feature in permitted_features
            },
            random_seed=42,
        )

        if not result.cf_examples_list:
            return {
                "error": "DiCE did not return any counterfactual scenarios."
            }

        generated = result.cf_examples_list[0].final_cfs_df

        if generated is None or generated.empty:
            return {
                "error": "No counterfactual scenario was generated for this customer."
            }

        generated = generated.drop(
            columns=["churn"],
            errors="ignore",
        ).copy()

        # Keep the exact feature schema expected by the trained model.
        model_features = query.columns.tolist()
        missing = [
            feature
            for feature in model_features
            if feature not in generated.columns
        ]

        if missing:
            return {
                "error": (
                    "The generated counterfactual is missing model features: "
                    + ", ".join(missing)
                )
            }

        generated = generated[model_features].copy()
        generated = _normalise_counterfactual_values(generated)

        # Re-predict after rounding discrete variables so the displayed
        # scenario and its probability are exactly aligned.
        probabilities = model.predict_proba(generated)[:, 1]

        generated["predicted_churn_probability"] = probabilities
        generated["risk_reduction"] = (
            current_probability - probabilities
        )
        generated["predicted_class"] = (
            probabilities >= 0.5
        ).astype(int)

        # Only genuine model-predicted improvements are retained.
        generated = generated[
            generated["risk_reduction"] > 0
        ].copy()

        if generated.empty:
            return {
                "current_probability": current_probability,
                "scenarios": pd.DataFrame(),
                "error": (
                    "DiCE generated scenarios, but none reduced the "
                    "model-predicted churn probability after validation."
                ),
            }

        generated = generated.sort_values(
            by=[
                "predicted_churn_probability",
                "risk_reduction",
            ],
            ascending=[True, False],
        ).drop_duplicates(
            subset=[
                feature
                for feature in permitted_features
            ]
        )

        generated = generated.head(total_cfs).reset_index(drop=True)

        generated["recommended_action"] = generated.apply(
            lambda row: get_counterfactual_action(
                customer,
                pd.DataFrame([row]),
            ),
            axis=1,
        )

        return {
            "current_probability": current_probability,
            "scenarios": generated,
            "error": None,
        }

    except Exception as error:
        return {
            "current_probability": current_probability,
            "scenarios": pd.DataFrame(),
            "error": str(error),
        }


def render_counterfactual_scenarios(customer, customer_id):
    """Render the complete customer-specific retention recommendation UI."""
    current_probability = predict_customer_risk(
        model,
        customer,
    )

    st.subheader("Counterfactual Retention Recommendations")

    st.caption(
        "DiCE generates realistic behavioral scenarios for this specific customer. "
        "The model then re-scores each scenario so you can compare the predicted risk."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Current Churn Risk",
            f"{current_probability * 100:.2f}%",
        )

    with col2:
        st.metric(
            "Customer",
            str(customer_id),
        )

    if current_probability < 0.50:
        st.info(
            "This customer is currently below the dashboard's medium-risk threshold. "
            "Counterfactuals are still available, but a retention intervention may not be necessary."
        )

    with st.spinner(
        "Generating customer-specific retention scenarios..."
    ):
        result = generate_customer_counterfactuals(
            customer,
            total_cfs=5,
        )

    if result.get("error") and result.get("scenarios", pd.DataFrame()).empty:
        st.warning(
            result["error"]
        )
        return

    scenarios = result["scenarios"].copy()

    if scenarios.empty:
        st.info(
            "No validated risk-reducing counterfactual was found for this customer."
        )
        return

    st.success(
        f"Found {len(scenarios)} validated scenario(s) that reduce the model-predicted churn risk."
    )

    display_rows = []

    for index, row in scenarios.iterrows():
        display_rows.append(
            {
                "Scenario": f"Scenario {index + 1}",
                "Predicted Risk": f"{float(row['predicted_churn_probability']) * 100:.2f}%",
                "Risk Reduction": f"{float(row['risk_reduction']) * 100:.2f}%",
                "Recommended Action": row["recommended_action"],
            }
        )

    st.dataframe(
        pd.DataFrame(display_rows),
        width="stretch",
        hide_index=True,
    )

    st.subheader("Recommended Scenario")

    best = scenarios.iloc[0]
    best_probability = float(
        best["predicted_churn_probability"]
    )
    best_reduction = float(
        best["risk_reduction"]
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Current Risk",
            f"{current_probability * 100:.2f}%",
        )

    with col2:
        st.metric(
            "Recommended Scenario Risk",
            f"{best_probability * 100:.2f}%",
        )

    with col3:
        st.metric(
            "Model-Predicted Reduction",
            f"{best_reduction * 100:.2f}%",
        )

    st.info(
        f"Recommended retention action: {best['recommended_action']}"
    )

    st.subheader("Behavioral Changes in Recommended Scenario")

    change_rows = []
    original_row = customer.iloc[0]

    for feature in ACTIONABLE_FEATURES:
        if feature not in customer.columns or feature not in best.index:
            continue

        old_value = float(original_row[feature])
        new_value = float(best[feature])

        if np.isclose(old_value, new_value):
            continue

        if feature in [
            "transaction_count",
            "transactions_last_30_days",
            "recency_days",
        ]:
            old_display = f"{old_value:.0f}"
            new_display = f"{new_value:.0f}"
        else:
            old_display = f"{old_value:,.2f}"
            new_display = f"{new_value:,.2f}"

        change_rows.append(
            {
                "Feature": clean_feature_name(feature),
                "Current Value": old_display,
                "Recommended Value": new_display,
            }
        )

    if change_rows:
        st.dataframe(
            pd.DataFrame(change_rows),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info(
            "The selected scenario does not require a change in the displayed actionable features."
        )

    with st.expander("View all validated scenarios"):
        scenario_table = scenarios.copy()
        scenario_table.insert(
            0,
            "Scenario",
            [
                f"Scenario {index + 1}"
                for index in range(len(scenario_table))
            ],
        )

        columns = [
            "Scenario",
            *[
                feature
                for feature in ACTIONABLE_FEATURES
                if feature in scenario_table.columns
            ],
            "predicted_churn_probability",
            "risk_reduction",
            "recommended_action",
        ]

        scenario_table = scenario_table[columns].copy()
        scenario_table["predicted_churn_probability"] = (
            scenario_table["predicted_churn_probability"] * 100
        ).round(2)
        scenario_table["risk_reduction"] = (
            scenario_table["risk_reduction"] * 100
        ).round(2)

        st.dataframe(
            scenario_table,
            width="stretch",
            hide_index=True,
        )

    st.caption(
        "Counterfactual recommendations are model-based simulations, not guarantees of customer behavior."
    )


# ============================================================
# RETENTION ACTION CENTER
# ============================================================

def _retention_action_from_row(row):
    """Create a lightweight, behavior-based retention recommendation."""
    try:
        recency = float(row.get("recency_days", np.nan))
    except (TypeError, ValueError):
        recency = np.nan

    try:
        recent_tx = float(row.get("transactions_last_30_days", np.nan))
    except (TypeError, ValueError):
        recent_tx = np.nan

    try:
        spending = float(row.get("spending_last_30_days", np.nan))
    except (TypeError, ValueError):
        spending = np.nan

    try:
        previous_spending = float(row.get("spending_previous_30_days", np.nan))
    except (TypeError, ValueError):
        previous_spending = np.nan

    if np.isfinite(recency) and recency >= 30:
        return "Run a re-engagement campaign to bring the customer back sooner"

    if np.isfinite(recent_tx) and recent_tx <= 1:
        return "Encourage recent account activity and transactions"

    if np.isfinite(spending) and np.isfinite(previous_spending):
        if spending < previous_spending * 0.70:
            return "Use a relevant offer or engagement incentive to recover recent spending"

    if np.isfinite(spending) and spending <= 0:
        return "Use a relevant offer or engagement incentive to increase recent spending"

    return "Use a targeted retention intervention focused on recent customer activity"


def build_retention_action_table(dataframe, probabilities):
    """
    Build the Retention Action Center table using the already computed
    vectorized churn probabilities. No per-customer model calls are made.
    """
    action_df = dataframe.copy().reset_index(drop=True)
    probabilities = np.asarray(probabilities, dtype=float)

    if len(action_df) != len(probabilities):
        raise ValueError("Customer data and probability arrays have different lengths.")

    action_df["churn_probability"] = probabilities
    action_df["risk_level"] = [
        get_risk_level(value) for value in probabilities
    ]

    # Risk percentile: higher predicted churn = higher priority.
    action_df["risk_priority"] = (
        pd.Series(probabilities).rank(method="average", pct=True).to_numpy()
    )

    has_clv = "customer_lifetime_value" in action_df.columns

    if has_clv:
        clv_values = pd.to_numeric(
            action_df["customer_lifetime_value"],
            errors="coerce",
        )
        clv_fallback = clv_values.median()
        if pd.isna(clv_fallback):
            clv_fallback = 0.0
        clv_values = clv_values.fillna(clv_fallback)
        action_df["customer_lifetime_value"] = clv_values

        action_df["value_priority"] = (
            clv_values.rank(method="average", pct=True).to_numpy()
        )
        action_df["priority_score"] = (
            action_df["risk_priority"] * 0.60
            + action_df["value_priority"] * 0.40
        )
    else:
        action_df["priority_score"] = action_df["risk_priority"]

    action_df["priority_tier"] = pd.cut(
        action_df["priority_score"],
        bins=[-np.inf, 0.25, 0.50, 0.75, np.inf],
        labels=["LOW", "MEDIUM", "HIGH", "CRITICAL"],
        include_lowest=True,
    ).astype(str)

    action_df["recommended_action"] = action_df.apply(
        _retention_action_from_row,
        axis=1,
    )

    return action_df.sort_values(
        ["priority_score", "churn_probability"],
        ascending=[False, False],
    ).reset_index(drop=True)


def render_retention_action_center(dataframe, probabilities):
    """Render the lightweight business-prioritisation dashboard."""
    st.header("Retention Action Center")

    if "customer_id" not in dataframe.columns:
        st.error("Customer ID is required for the Retention Action Center.")
        return

    with st.spinner("Building retention priorities..."):
        action_df = build_retention_action_table(
            dataframe,
            probabilities,
        )

    has_clv = "customer_lifetime_value" in action_df.columns

    st.info(
        "Priorities combine predicted churn risk with customer value when "
        "Customer Lifetime Value (CLV) is available. Recommendations are "
        "model-based business suggestions, not causal guarantees."
    )

    critical_count = int((action_df["priority_tier"] == "CRITICAL").sum())
    high_count = int((action_df["priority_tier"] == "HIGH").sum())
    average_risk = float(action_df["churn_probability"].mean())

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Customers Prioritized", f"{len(action_df):,}")

    with col2:
        st.metric("Critical Priority", f"{critical_count:,}")

    with col3:
        st.metric("High Priority", f"{high_count:,}")

    with col4:
        st.metric("Average Churn Risk", f"{average_risk * 100:.1f}%")

    st.subheader("Customers Requiring Attention")

    tier_filter = st.selectbox(
        "Priority Filter",
        ["All", "CRITICAL", "HIGH", "MEDIUM", "LOW"],
        key="retention_priority_filter",
    )

    risk_filter = st.selectbox(
        "Risk Filter",
        ["All", "HIGH", "MEDIUM", "LOW"],
        key="retention_risk_filter",
    )

    filtered = action_df.copy()

    if tier_filter != "All":
        filtered = filtered[
            filtered["priority_tier"] == tier_filter
        ]

    if risk_filter != "All":
        filtered = filtered[
            filtered["risk_level"] == risk_filter
        ]

    display_columns = [
        "customer_id",
        "churn_probability",
        "risk_level",
        "priority_tier",
        "priority_score",
    ]

    if has_clv:
        display_columns.append("customer_lifetime_value")

    display_columns.extend([
        "recency_days",
        "transactions_last_30_days",
        "spending_last_30_days",
        "recommended_action",
    ])

    display_columns = [
        column for column in display_columns
        if column in filtered.columns
    ]

    table = filtered[display_columns].copy()
    if "churn_probability" in table.columns:
        table["churn_probability"] = (
            table["churn_probability"] * 100
        ).round(2)
    if "priority_score" in table.columns:
        table["priority_score"] = (
            table["priority_score"] * 100
        ).round(2)

    rename_map = {
        "customer_id": "Customer ID",
        "churn_probability": "Churn Risk (%)",
        "risk_level": "Risk",
        "priority_tier": "Priority",
        "priority_score": "Priority Score (%)",
        "customer_lifetime_value": "CLV",
        "recency_days": "Recency (days)",
        "transactions_last_30_days": "Transactions / 30d",
        "spending_last_30_days": "Spending / 30d",
        "recommended_action": "Recommended Action",
    }

    table = table.rename(columns=rename_map)

    if table.empty:
        st.warning("No customers match the selected filters.")
    else:
        st.dataframe(
            table.head(100),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            "Showing up to the top 100 customers after applying the selected filters."
        )

    st.subheader("Customer Action Plan")

    customer_options = filtered["customer_id"].astype(str).tolist()

    if not customer_options:
        st.info("No customer is available for the selected filters.")
        return

    selected_id = st.selectbox(
        "Select Customer",
        customer_options,
        key="retention_action_customer",
    )

    selected_rows = action_df[
        action_df["customer_id"].astype(str) == selected_id
    ]

    if selected_rows.empty:
        st.error("Customer not found.")
        return

    selected = selected_rows.iloc[0]

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Predicted Churn Risk",
            f"{float(selected['churn_probability']) * 100:.2f}%",
        )

    with col2:
        st.metric(
            "Priority",
            str(selected["priority_tier"]),
        )

    with col3:
        if has_clv:
            st.metric(
                "Customer Lifetime Value",
                f"{float(selected['customer_lifetime_value']):,.0f}",
            )
        else:
            st.metric(
                "Priority Score",
                f"{float(selected['priority_score']) * 100:.1f}%",
            )

    st.markdown(
        f"**Recommended action:** {selected['recommended_action']}"
    )

    why_parts = []
    if "recency_days" in selected.index:
        why_parts.append(f"recency is {float(selected['recency_days']):.0f} days")
    if "transactions_last_30_days" in selected.index:
        why_parts.append(
            f"recent transactions are {float(selected['transactions_last_30_days']):.0f}"
        )
    if has_clv:
        why_parts.append(
            f"CLV is {float(selected['customer_lifetime_value']):,.0f}"
        )

    if why_parts:
        st.caption(
            "Priority context: " + "; ".join(why_parts) + "."
        )

    st.caption(
        "Priority is a ranking aid for retention teams; it does not prove that an intervention will cause a specific customer outcome."
    )


# ============================================================
# HERO
# ============================================================

render_html(
    """
    <div class="hero">
        <div class="hero-title">
            ChurnLens AI
        </div>

        <div class="hero-subtitle">
            Explainable Customer Retention Intelligence
        </div>

        <br>

        <div class="hero-subtitle">
            Predict customer churn, understand why customers
            are at risk, simulate behavioral changes, and
            evaluate retention interventions.
        </div>
    </div>
    """
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.markdown("## ChurnLens AI")
st.sidebar.markdown("---")
st.sidebar.markdown("**Navigation**")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Customer Risk",
        "Retention Action Center",
        "AI Explainability",
        "Counterfactual Recommendations",
        "What-If Simulator",
        "ROI Simulator",
    ],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "LightGBM + SHAP + What-If Simulation"
)
st.sidebar.caption(
    "ChurnLens AI v1.0"
)


# ============================================================
# COMMON PREDICTIONS
# ============================================================

try:
    X_all = df.drop(
        columns=[
            "customer_id",
            "churn",
        ],
        errors="ignore",
    )

    all_probabilities = np.asarray(
        model.predict_proba(X_all)[:, 1],
        dtype=float,
    )

    risk_levels = [
        get_risk_level(probability)
        for probability in all_probabilities
    ]

except Exception as error:
    st.error(
        "Unable to calculate customer churn probabilities."
    )
    st.exception(error)
    st.stop()


# ============================================================
# OVERVIEW
# ============================================================

if page == "Overview":

    st.header(
        "Customer Retention Overview"
    )

    high_risk = int(
        (all_probabilities >= 0.75).sum()
    )

    medium_risk = int(
        (
            (all_probabilities >= 0.50)
            & (all_probabilities < 0.75)
        ).sum()
    )

    low_risk = int(
        (all_probabilities < 0.50).sum()
    )

    average_risk = float(
        all_probabilities.mean()
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Customers",
            f"{len(df):,}",
        )

    with col2:
        st.metric(
            "High Risk Customers",
            f"{high_risk:,}",
        )

    with col3:
        st.metric(
            "Medium Risk Customers",
            f"{medium_risk:,}",
        )

    with col4:
        st.metric(
            "Average Churn Risk",
            f"{average_risk * 100:.1f}%",
        )

    st.subheader(
        "Risk Distribution"
    )

    risk_df = pd.DataFrame(
        {
            "Risk Level": [
                "High",
                "Medium",
                "Low",
            ],
            "Customers": [
                high_risk,
                medium_risk,
                low_risk,
            ],
        }
    )

    st.bar_chart(
        risk_df.set_index(
            "Risk Level"
        )
    )

    st.subheader(
        "High-Risk Customer Preview"
    )

    high_risk_indices = (
        all_probabilities >= 0.75
    )

    high_risk_df = df.loc[
        high_risk_indices
    ].copy()

    high_risk_df[
        "churn_probability"
    ] = (
        all_probabilities[
            high_risk_indices
        ] * 100
    )

    preview_columns = [
        column
        for column in [
            "customer_id",
            "age",
            "gender",
            "transaction_count",
            "transactions_last_30_days",
            "spending_last_30_days",
            "recency_days",
            "churn_probability",
        ]
        if column in high_risk_df.columns
    ]

    if not high_risk_df.empty:
        st.dataframe(
            high_risk_df[
                preview_columns
            ]
            .sort_values(
                "churn_probability",
                ascending=False,
            )
            .head(20),
            width="stretch",
        )

    else:
        st.info(
            "No customers currently fall into the "
            "high-risk category."
        )


# ============================================================
# CUSTOMER RISK
# ============================================================

elif page == "Customer Risk":

    st.header(
        "Customer Risk Analysis"
    )

    risk_filter = st.selectbox(
        "Filter Customers by Risk",
        [
            "All Customers",
            "High Risk",
            "Medium Risk",
            "Low Risk",
        ],
    )

    if risk_filter == "High Risk":

        filtered_indices = [
            index
            for index, risk in enumerate(
                risk_levels
            )
            if risk == "HIGH"
        ]

    elif risk_filter == "Medium Risk":

        filtered_indices = [
            index
            for index, risk in enumerate(
                risk_levels
            )
            if risk == "MEDIUM"
        ]

    elif risk_filter == "Low Risk":

        filtered_indices = [
            index
            for index, risk in enumerate(
                risk_levels
            )
            if risk == "LOW"
        ]

    else:
        filtered_indices = list(
            range(len(df))
        )

    if not filtered_indices:
        st.warning(
            "No customers found in this risk category."
        )
        st.stop()

    filtered_customers = df.iloc[
        filtered_indices
    ]

    customer_ids = (
        filtered_customers[
            "customer_id"
        ]
        .astype(str)
        .tolist()
    )

    selected_id = st.selectbox(
        "Select Customer",
        customer_ids,
        key="risk_customer_select",
    )

    customer = df[
        df["customer_id"].astype(str)
        == selected_id
    ].copy()

    if customer.empty:
        st.error(
            "Customer not found."
        )
        st.stop()

    probability = predict_customer_risk(
        model,
        customer,
    )

    risk_level = get_risk_level(
        probability
    )

    risk_class = get_risk_class(
        risk_level
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Churn Probability",
            f"{probability * 100:.2f}%",
        )

    with col2:
        render_html(
            f"""
            <div style="padding-top:8px;">
                <div style="
                    color:#94A3B8;
                    font-size:14px;
                    margin-bottom:8px;
                ">
                    Risk Level
                </div>

                <div class="{risk_class}" style="
                    font-size:24px;
                ">
                    {risk_level} RISK
                </div>
            </div>
            """
        )

    with col3:

        if (
            "customer_lifetime_value"
            in customer.columns
        ):

            value = float(
                customer[
                    "customer_lifetime_value"
                ].iloc[0]
            )

            st.metric(
                "Customer Lifetime Value",
                f"{value:,.0f}",
            )

    st.subheader(
        "Customer Profile"
    )

    profile_columns = [
        column
        for column in [
            "age",
            "gender",
            "location",
            "income_bracket",
            "occupation",
            "customer_segment",
            "transaction_count",
            "recency_days",
            "transactions_last_30_days",
            "spending_last_30_days",
            "spending_previous_30_days",
            "customer_lifetime_value",
        ]
        if column in customer.columns
    ]

    if profile_columns:

        profile = customer[
            profile_columns
        ].T

        profile.columns = [
            "Value"
        ]

        st.dataframe(
            profile,
            width="stretch",
        )

    st.subheader(
        "Risk Interpretation"
    )

    if risk_level == "HIGH":

        st.error(
            "This customer has a high predicted probability "
            "of churn and may require a retention intervention."
        )

    elif risk_level == "MEDIUM":

        st.warning(
            "This customer has a moderate predicted churn "
            "risk and should be monitored."
        )

    else:

        st.success(
            "This customer currently has a low predicted "
            "churn risk."
        )


# ============================================================
# RETENTION ACTION CENTER
# ============================================================

elif page == "Retention Action Center":

    render_retention_action_center(
        df,
        all_probabilities,
    )


# ============================================================
# AI EXPLAINABILITY
# ============================================================

elif page == "AI Explainability":

    st.header(
        "AI Explainability"
    )

    render_html(
        """
        <div class="ai-card">
            <div class="ai-title">
                SHAP INSIGHTS
            </div>

            <div class="ai-text">
                SHAP explains which features have the greatest
                influence on the model's churn predictions.
            </div>
        </div>
        """
    )

    # --------------------------------------------------------
    # GLOBAL SHAP
    # --------------------------------------------------------

    st.subheader(
        "Global Churn Drivers"
    )

    st.caption(
        "This explanation represents the overall dataset "
        "and therefore remains the same when the customer "
        "selection changes."
    )

    if SHAP_IMAGE.exists():

        st.image(
            str(SHAP_IMAGE),
            width="stretch",
        )

    else:

        st.warning(
            "SHAP summary image not found."
        )

    if SHAP_IMPORTANCE.exists():

        st.subheader(
            "Top SHAP Features"
        )

        shap_df = pd.read_csv(
            SHAP_IMPORTANCE
        )

        st.dataframe(
            shap_df,
            width="stretch",
        )

    # --------------------------------------------------------
    # INDIVIDUAL CUSTOMER
    # --------------------------------------------------------

    st.subheader(
        "Individual Customer Explanation"
    )

    st.caption(
        "Unlike the global explanation, this waterfall is "
        "calculated fresh for the customer selected below."
    )

    explanation_customer_ids = (
        df["customer_id"]
        .astype(str)
        .tolist()
    )

    selected_explanation_id = st.selectbox(
        "Select Customer for Explanation",
        explanation_customer_ids,
        key="explanation_customer_select",
    )

    explanation_customer = df[
        df["customer_id"].astype(str)
        == selected_explanation_id
    ].copy()

    if not explanation_customer.empty:

        explanation_probability = (
            predict_customer_risk(
                model,
                explanation_customer,
            )
        )

        explanation_risk = (
            get_risk_level(
                explanation_probability
            )
        )

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Predicted Churn Risk",
                f"{explanation_probability * 100:.2f}%",
            )

        with col2:
            st.metric(
                "Risk Level",
                explanation_risk,
            )

        # ----------------------------------------------------
        # IMPORTANT:
        # The old static SHAP_WATERFALL image is NOT displayed.
        # A new SHAP waterfall is calculated here.
        # ----------------------------------------------------

        with st.spinner(
            f"Calculating SHAP explanation for "
            f"customer {selected_explanation_id}..."
        ):

            customer_shap_explanation = (
                get_customer_shap_explanation(
                    explanation_customer
                )
            )

        st.markdown(
            f"#### SHAP Waterfall — Customer "
            f"{selected_explanation_id}"
        )

        render_dynamic_waterfall(
            customer_shap_explanation,
            selected_explanation_id,
        )

        # ----------------------------------------------------
        # TOP CUSTOMER-SPECIFIC FACTORS
        # ----------------------------------------------------

        if (
            customer_shap_explanation
            is not None
        ):

            customer_details = (
                customer_shap_explanation[
                    "details"
                ]
            )

            if not customer_details.empty:

                st.subheader(
                    "Top Factors for This Customer"
                )

                factor_table = (
                    customer_details
                    .head(10)
                    [
                        [
                            "display_feature",
                            "value",
                            "impact",
                        ]
                    ]
                    .copy()
                )

                factor_table.columns = [
                    "Feature",
                    "Transformed Value",
                    "SHAP Contribution",
                ]

                factor_table[
                    "Effect"
                ] = np.where(
                    factor_table[
                        "SHAP Contribution"
                    ] > 0,
                    "Increases churn risk",
                    "Reduces churn risk",
                )

                st.dataframe(
                    factor_table,
                    width="stretch",
                    hide_index=True,
                )

                # ------------------------------------------------
                # CUSTOMER-SPECIFIC AI ASSISTANT
                # ------------------------------------------------

                render_customer_chatbot(
                    customer=explanation_customer,
                    probability=explanation_probability,
                    risk_level=explanation_risk,
                    shap_details=(
                        customer_details
                        .to_dict(
                            "records"
                        )
                    ),
                )

    # --------------------------------------------------------
    # STATIC FILE NOTE
    # --------------------------------------------------------

    st.caption(
        "The existing shap_waterfall.png is retained in the "
        "outputs folder for reference, but it is no longer "
        "used for the Individual Customer Explanation."
    )


# ============================================================
# COUNTERFACTUAL RETENTION RECOMMENDATIONS
# ============================================================

elif page == "Counterfactual Recommendations":

    st.header(
        "Counterfactual Retention Recommendations"
    )

    st.info(
        "Select a customer to generate fresh DiCE counterfactuals. "
        "Unlike the original static CSV, these scenarios are generated "
        "for the customer selected here."
    )

    customer_ids = (
        df["customer_id"]
        .astype(str)
        .tolist()
    )

    selected_counterfactual_id = st.selectbox(
        "Select Customer",
        customer_ids,
        key="counterfactual_customer_select",
    )

    counterfactual_customer = df[
        df["customer_id"].astype(str)
        == selected_counterfactual_id
    ].copy()

    if counterfactual_customer.empty:
        st.error(
            "Customer not found."
        )
        st.stop()

    render_counterfactual_scenarios(
        counterfactual_customer,
        selected_counterfactual_id,
    )


# ============================================================
# WHAT-IF SIMULATOR
# ============================================================

elif page == "What-If Simulator":

    st.header(
        "What-If Retention Simulator"
    )

    st.info(
        "Modify selected behavioral variables to see how the "
        "model's predicted churn probability changes."
    )

    customer_ids = (
        df["customer_id"]
        .astype(str)
        .tolist()
    )

    selected_id = st.selectbox(
        "Select Customer",
        customer_ids,
        key="what_if_customer",
    )

    customer = df[
        df["customer_id"].astype(str)
        == selected_id
    ].copy()

    if customer.empty:
        st.error(
            "Customer not found."
        )
        st.stop()

    original_probability = (
        predict_customer_risk(
            model,
            customer,
        )
    )

    st.metric(
        "Current Churn Risk",
        f"{original_probability * 100:.2f}%",
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        current_transactions = int(
            customer[
                "transactions_last_30_days"
            ].iloc[0]
        )

        new_transactions = st.number_input(
            "Transactions - Last 30 Days",
            min_value=0,
            value=current_transactions,
            step=1,
            key="what_if_transactions",
        )

    with col2:

        current_spending = float(
            customer[
                "spending_last_30_days"
            ].iloc[0]
        )

        new_spending = st.number_input(
            "Spending - Last 30 Days",
            min_value=0.0,
            value=current_spending,
            step=100.0,
            key="what_if_spending",
        )

    with col3:

        current_recency = int(
            customer[
                "recency_days"
            ].iloc[0]
        )

        new_recency = st.number_input(
            "Recency Days",
            min_value=0,
            value=current_recency,
            step=1,
            key="what_if_recency",
        )

    scenario = customer.copy()

    scenario.loc[
        scenario.index[0],
        "transactions_last_30_days",
    ] = new_transactions

    scenario.loc[
        scenario.index[0],
        "spending_last_30_days",
    ] = new_spending

    scenario.loc[
        scenario.index[0],
        "recency_days",
    ] = new_recency

    new_probability = (
        predict_customer_risk(
            model,
            scenario,
        )
    )

    risk_change = (
        original_probability
        - new_probability
    )

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Original Risk",
            f"{original_probability * 100:.2f}%",
        )

    with col2:
        st.metric(
            "Simulated Risk",
            f"{new_probability * 100:.2f}%",
        )

    with col3:
        st.metric(
            "Risk Reduction",
            f"{risk_change * 100:.2f}%",
        )

    if risk_change > 0:

        st.success(
            "This behavioral change reduces the predicted "
            "churn risk."
        )

    elif risk_change < 0:

        st.error(
            "This behavioral change increases the predicted "
            "churn risk."
        )

    else:

        st.info(
            "This behavioral change does not significantly "
            "change the predicted churn risk."
        )


# ============================================================
# ROI SIMULATOR
# ============================================================

elif page == "ROI Simulator":

    st.header(
        "Retention ROI Simulator"
    )

    if ROI_FILE.exists():

        roi_df = pd.read_csv(
            ROI_FILE
        )

        st.dataframe(
            roi_df,
            width="stretch",
        )

        if not roi_df.empty:

            if "roi" in roi_df.columns:

                best = roi_df.loc[
                    roi_df["roi"].idxmax()
                ]

                intervention_name = (
                    best["intervention"]
                    if "intervention"
                    in roi_df.columns
                    else str(
                        best.iloc[0]
                    )
                )

                st.success(
                    f"Highest calculated ROI scenario: "
                    f"{intervention_name}"
                )

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Calculated ROI",
                        f"{best['roi'] * 100:.2f}%",
                    )

                with col2:

                    if (
                        "estimated_revenue_saved"
                        in roi_df.columns
                    ):

                        st.metric(
                            "Estimated Revenue Saved",
                            f"{best['estimated_revenue_saved']:,.0f}",
                        )

                with col3:

                    if (
                        "net_benefit"
                        in roi_df.columns
                    ):

                        st.metric(
                            "Net Benefit",
                            f"{best['net_benefit']:,.0f}",
                        )

            else:

                st.warning(
                    "ROI column was not found in the ROI report."
                )

    else:

        st.warning(
            "ROI results not found. "
            "Run the ROI simulator first."
        )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "ChurnLens AI • Explainable Customer Retention Intelligence"
)

st.caption(
    "Model predictions and simulations are analytical estimates "
    "and should not be interpreted as guaranteed customer outcomes."
)
