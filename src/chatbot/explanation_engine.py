"""
ChurnLens AI
Customer Explanation Engine

This module converts SHAP explanations into:
1. Human-readable risk explanations
2. Customer-specific retention recommendations
3. Question-specific chatbot responses
"""

from __future__ import annotations

from typing import Any, Dict, List


# ============================================================
# FEATURE NAME CLEANING
# ============================================================

def clean_feature_name(
    feature_name: str
) -> str:

    name = str(feature_name)

    prefixes = [
        "numeric__",
        "categorical__",
        "text__"
    ]

    for prefix in prefixes:

        if name.startswith(prefix):

            name = name.replace(
                prefix,
                "",
                1
            )

    name = name.replace(
        "_",
        " "
    )

    return name.strip().title()


# ============================================================
# SAFE FLOAT
# ============================================================

def safe_float(
    value: Any
) -> float:

    try:

        return float(value)

    except Exception:

        return 0.0


# ============================================================
# BUILD SHAP EXPLANATION
# ============================================================

def build_shap_explanation(
    probability: float,
    shap_values,
    feature_names,
    customer_values=None,
    customer_id=None
) -> Dict[str, Any]:
    """
    Convert raw SHAP values into a structured
    customer-specific explanation.
    """

    probability = safe_float(
        probability
    )

    risk_level = (
        "HIGH"
        if probability >= 0.75
        else
        "MEDIUM"
        if probability >= 0.50
        else
        "LOW"
    )

    factors = []

    for index, feature_name in enumerate(
        feature_names
    ):

        shap_value = safe_float(
            shap_values[index]
        )

        customer_value = None

        if customer_values is not None:

            try:

                customer_value = (
                    customer_values[index]
                )

            except Exception:

                customer_value = None

        factors.append(
            {
                "feature": str(
                    feature_name
                ),

                "display_name": clean_feature_name(
                    feature_name
                ),

                "shap_value": shap_value,

                "customer_value": customer_value
            }
        )

    # --------------------------------------------------------
    # Sort by absolute SHAP impact
    # --------------------------------------------------------

    factors = sorted(
        factors,
        key=lambda item: abs(
            item["shap_value"]
        ),
        reverse=True
    )

    # --------------------------------------------------------
    # Factors increasing churn
    # --------------------------------------------------------

    increasing_factors = [
        factor
        for factor in factors
        if factor["shap_value"] > 0
    ]

    # --------------------------------------------------------
    # Factors reducing churn
    # --------------------------------------------------------

    reducing_factors = [
        factor
        for factor in factors
        if factor["shap_value"] < 0
    ]

    # Keep the strongest factors
    increasing_factors = (
        increasing_factors[:5]
    )

    reducing_factors = (
        reducing_factors[:5]
    )

    return {
        "customer_id": customer_id,

        "probability": probability,

        "risk_level": risk_level,

        "all_factors": factors,

        "increasing_factors":
            increasing_factors,

        "reducing_factors":
            reducing_factors
    }


# ============================================================
# FORMAT FACTOR
# ============================================================

def format_factor(
    factor: Dict[str, Any]
) -> str:

    name = factor.get(
        "display_name",
        factor.get(
            "feature",
            "Unknown feature"
        )
    )

    value = safe_float(
        factor.get(
            "shap_value",
            0
        )
    )

    customer_value = factor.get(
        "customer_value"
    )

    if customer_value is not None:

        return (
            f"{name} "
            f"(customer value: {customer_value}, "
            f"SHAP impact: {value:+.3f})"
        )

    return (
        f"{name} "
        f"(SHAP impact: {value:+.3f})"
    )


# ============================================================
# WHY CUSTOMER IS AT RISK
# ============================================================

def explain_why_at_risk(
    explanation: Dict[str, Any]
) -> str:

    probability = safe_float(
        explanation.get(
            "probability",
            0
        )
    )

    risk_level = explanation.get(
        "risk_level",
        "UNKNOWN"
    )

    factors = explanation.get(
        "increasing_factors",
        []
    )

    if not factors:

        return (
            f"The customer's predicted churn risk is "
            f"{probability * 100:.2f}%. "
            f"The SHAP analysis does not identify any "
            f"strong positive churn-driving factors "
            f"among the displayed features."
        )

    lines = []

    lines.append(
        f"The customer has a predicted churn probability "
        f"of **{probability * 100:.2f}%**, classified as "
        f"**{risk_level} risk**."
    )

    lines.append("")

    lines.append(
        "**The main factors increasing the predicted risk are:**"
    )

    for factor in factors[:5]:

        lines.append(
            f"- **{format_factor(factor)}**"
        )

    lines.append("")

    lines.append(
        "These factors have positive SHAP values, meaning "
        "they push the model's prediction toward higher "
        "churn risk."
    )

    return "\n".join(
        lines
    )


# ============================================================
# MAIN FACTORS
# ============================================================

def explain_main_factors(
    explanation: Dict[str, Any]
) -> str:

    increasing = explanation.get(
        "increasing_factors",
        []
    )

    reducing = explanation.get(
        "reducing_factors",
        []
    )

    lines = []

    lines.append(
        "### Main Factors Affecting This Customer"
    )

    if increasing:

        lines.append("")

        lines.append(
            "**Increasing churn risk:**"
        )

        for factor in increasing[:5]:

            lines.append(
                f"- 🔴 **{format_factor(factor)}**"
            )

    if reducing:

        lines.append("")

        lines.append(
            "**Reducing churn risk:**"
        )

        for factor in reducing[:5]:

            lines.append(
                f"- 🟢 **{format_factor(factor)}**"
            )

    if not increasing and not reducing:

        lines.append("")

        lines.append(
            "No strong SHAP factors were identified."
        )

    return "\n".join(
        lines
    )


# ============================================================
# RETENTION RECOMMENDATIONS
# ============================================================

def recommendation_for_feature(
    feature_name: str
) -> str:

    name = feature_name.lower()

    # --------------------------------------------------------
    # RECENCY
    # --------------------------------------------------------

    if (
        "recency" in name
        or "last transaction" in name
    ):

        return (
            "Increase customer engagement with a "
            "personalized reminder, reactivation campaign, "
            "or limited-time offer."
        )

    # --------------------------------------------------------
    # TRANSACTIONS
    # --------------------------------------------------------

    if "transaction" in name:

        return (
            "Encourage more frequent purchases through "
            "personalized recommendations, loyalty rewards, "
            "or targeted promotions."
        )

    # --------------------------------------------------------
    # SPENDING
    # --------------------------------------------------------

    if "spending" in name:

        return (
            "Consider a personalized offer or loyalty "
            "benefit designed to increase customer engagement "
            "and spending."
        )

    # --------------------------------------------------------
    # ACTIVE MONTHS
    # --------------------------------------------------------

    if "active months" in name:

        return (
            "Improve long-term engagement with loyalty "
            "programs and personalized customer communication."
        )

    # --------------------------------------------------------
    # AGE
    # --------------------------------------------------------

    if "age" in name:

        return (
            "Use age-appropriate personalization when "
            "designing communication and retention campaigns."
        )

    # --------------------------------------------------------
    # INCOME
    # --------------------------------------------------------

    if "income" in name:

        return (
            "Consider offers and plans appropriate for "
            "the customer's spending capacity."
        )

    # --------------------------------------------------------
    # DEFAULT
    # --------------------------------------------------------

    return (
        "Investigate this factor further and design a "
        "targeted retention action based on the customer's "
        "behavior."
    )


# ============================================================
# HOW TO REDUCE RISK
# ============================================================

def explain_how_to_reduce_risk(
    explanation: Dict[str, Any]
) -> str:

    factors = explanation.get(
        "increasing_factors",
        []
    )

    probability = safe_float(
        explanation.get(
            "probability",
            0
        )
    )

    lines = []

    lines.append(
        f"The current predicted churn probability is "
        f"**{probability * 100:.2f}%**."
    )

    lines.append("")

    if not factors:

        lines.append(
            "The model does not identify strong "
            "risk-increasing factors. Continue normal "
            "customer engagement and monitor future behavior."
        )

        return "\n".join(
            lines
        )

    lines.append(
        "**Recommended retention actions based on the "
        "customer's strongest risk factors:**"
    )

    lines.append("")

    for index, factor in enumerate(
        factors[:5],
        start=1
    ):

        feature = factor.get(
            "display_name",
            factor.get(
                "feature",
                "Unknown feature"
            )
        )

        recommendation = (
            recommendation_for_feature(
                feature
            )
        )

        lines.append(
            f"**{index}. {feature}**"
        )

        lines.append(
            f"   → {recommendation}"
        )

        lines.append("")

    lines.append(
        "These are recommended retention actions, not "
        "guaranteed outcomes. The model indicates which "
        "features are associated with the predicted risk."
    )

    return "\n".join(
        lines
    )


# ============================================================
# GENERAL CUSTOMER SUMMARY
# ============================================================

def generate_explanation(
    explanation: Dict[str, Any]
) -> str:

    probability = safe_float(
        explanation.get(
            "probability",
            0
        )
    )

    risk_level = explanation.get(
        "risk_level",
        "UNKNOWN"
    )

    customer_id = explanation.get(
        "customer_id",
        "Selected customer"
    )

    increasing = explanation.get(
        "increasing_factors",
        []
    )

    lines = []

    lines.append(
        f"### AI Analysis for Customer {customer_id}"
    )

    lines.append("")

    lines.append(
        f"**Predicted churn probability:** "
        f"{probability * 100:.2f}%"
    )

    lines.append(
        f"**Risk classification:** {risk_level}"
    )

    lines.append("")

    if increasing:

        lines.append(
            "**Primary risk drivers:**"
        )

        for factor in increasing[:3]:

            lines.append(
                f"- {format_factor(factor)}"
            )

        lines.append("")

    if risk_level == "HIGH":

        lines.append(
            "This customer should be considered a priority "
            "for retention analysis because the predicted "
            "churn probability is high."
        )

    elif risk_level == "MEDIUM":

        lines.append(
            "This customer should be monitored and may "
            "benefit from targeted engagement."
        )

    else:

        lines.append(
            "The customer currently has a low predicted "
            "churn risk."
        )

    return "\n".join(
        lines
    )


# ============================================================
# CHATBOT QUESTION ROUTER
# ============================================================

def answer_question(
    question: str,
    explanation: Dict[str, Any]
) -> str:
    """
    IMPORTANT:
    The question determines which response is returned.

    This prevents:
        WHY question
        HOW question

    from producing the same response.
    """

    question = (
        str(question)
        .strip()
        .lower()
    )

    # ========================================================
    # WHY CUSTOMER IS AT RISK
    # ========================================================

    why_keywords = [
        "why",
        "at risk",
        "risk",
        "churn",
        "reason"
    ]

    reduce_keywords = [
        "reduce",
        "lower",
        "decrease",
        "prevent",
        "retain",
        "retention",
        "save",
        "improve",
        "action",
        "recommend",
        "recommendation",
        "what should"
    ]

    factor_keywords = [
        "factor",
        "factors",
        "feature",
        "features",
        "main driver",
        "drivers",
        "influence",
        "influences"
    ]

    # ========================================================
    # PRIORITY:
    # HOW TO REDUCE
    # ========================================================

    if any(
        keyword in question
        for keyword in reduce_keywords
    ):

        return explain_how_to_reduce_risk(
            explanation
        )

    # ========================================================
    # MAIN FACTORS
    # ========================================================

    if any(
        keyword in question
        for keyword in factor_keywords
    ):

        return explain_main_factors(
            explanation
        )

    # ========================================================
    # WHY
    # ========================================================

    if any(
        keyword in question
        for keyword in why_keywords
    ):

        return explain_why_at_risk(
            explanation
        )

    # ========================================================
    # DEFAULT
    # ========================================================

    return generate_explanation(
        explanation
    )


# ============================================================
# END
# ============================================================