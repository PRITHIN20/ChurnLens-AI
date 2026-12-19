# ChurnLens AI

### Explainable Customer Churn Prediction & Retention Intelligence

ChurnLens AI is an explainable machine learning dashboard designed to help businesses identify customers who are at risk of churn, understand the factors contributing to their predicted risk, and evaluate possible retention strategies.

The system combines machine learning prediction, SHAP explainability, DiCE counterfactual analysis, what-if simulation, and ROI-based intervention analysis in a single interactive Streamlit dashboard.

---

## 🚀 Key Idea

**Predict → Explain → Prioritize → Simulate → Evaluate**

ChurnLens AI does not only predict whether a customer is likely to churn. It also helps answer:

- Which customers are at high risk?
- Why is a customer considered risky?
- What factors contribute most to the prediction?
- What changes could be associated with a lower predicted churn probability?
- How does changing customer attributes affect predicted risk?
- Which retention intervention provides the best estimated ROI?

---

## ✨ Features

### 1. Customer Churn Prediction
Uses a LightGBM classification model to estimate the probability that a customer will churn.

Customers are categorized into:

- 🔴 **High Risk** — churn probability ≥ 75%
- 🟠 **Medium Risk** — churn probability ≥ 50%
- 🟢 **Low Risk** — churn probability < 50%

---

### 2. Customer Risk Dashboard

Provides an overview of customer risk across the dataset.

Users can:

- Search/select customers
- View predicted churn probability
- Identify risk levels
- Prioritize customers requiring retention attention

---

### 3. Retention Action Center

Prioritizes customers according to their predicted churn risk and provides model-based retention recommendations.

The module helps transform predictions into actionable retention priorities.

---

### 4. Explainable AI with SHAP

SHAP is used to explain model predictions.

The dashboard provides:

- Global feature importance
- Customer-specific explanations
- SHAP visualizations
- Individual feature contributions
- Dynamic waterfall explanations

This makes the model's predictions more interpretable.

---

### 5. AI Explanation Assistant

An integrated chatbot provides natural-language explanations of customer churn predictions.

Example questions:

> Why is this customer at risk?

> How can I reduce this customer's churn risk?

The assistant uses the model explanation information to provide customer-specific responses.

---

### 6. Counterfactual Recommendations

DiCE is used to generate customer-specific counterfactual scenarios.

The system explores changes to actionable customer attributes and identifies scenarios associated with a lower model-predicted churn probability.

Example actionable factors include:

- Recent transaction activity
- Recent spending
- Recency
- Transaction count

These are **model-based simulations and should not be interpreted as guaranteed real-world outcomes.**

---

### 7. What-If Simulator

The simulator allows users to modify selected customer attributes and observe how the model's predicted churn probability changes.

Users can experiment with:

- Transactions in the last 30 days
- Spending in the last 30 days
- Recency

This helps users understand the sensitivity of the model prediction to different customer conditions.

---

### 8. ROI Simulator

The ROI module evaluates predefined retention scenarios using estimated business outcomes.

It provides:

- Intervention
- Estimated revenue saved
- Net benefit
- ROI

The results are **estimates based on the implemented simulation assumptions**, not guaranteed financial outcomes.

---

## 🧠 Machine Learning Model

The project uses a **LightGBM binary classification model**.

The model is trained to predict customer churn using customer behavioral and transactional features.

### Class Imbalance

The dataset contains significantly more non-churn customers than churn customers.

To address this imbalance, the model uses class weighting through:

```text
scale_pos_weight