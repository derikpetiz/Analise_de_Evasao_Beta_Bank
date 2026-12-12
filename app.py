"""Bank Churn Risk Demo.

Interactive illustration of the Beta Bank churn project by Derik Petiz.
The original project trained a Random Forest on bank customer data and
reached 67% recall, 0.86 AUC-ROC, F1 0.63 and 59% precision on
2,000 test customers:
https://github.com/derikpetiz/Analise_de_Evasao_Beta_Bank

This demo does NOT use the original data or the original trained model.
It trains a small Random Forest on synthetic customer data generated
below (fixed seed) so visitors can explore how churn probability and
the recall/precision trade-off behave. Every number produced by the
interactive part comes from that synthetic data.

Run: streamlit run app.py
Dependencies: streamlit, pandas, numpy, scikit-learn.
"""

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split

SEED = 42
REPO_URL = "https://github.com/derikpetiz/Analise_de_Evasao_Beta_Bank"
LINKEDIN_URL = "https://www.linkedin.com/in/derikpetiz"

FEATURES = [
    "tenure_years",
    "balance",
    "num_products",
    "is_active",
    "age",
    "credit_score",
]


def make_synthetic_customers(n=4000, seed=SEED):
    """Generate clearly synthetic bank customers with a churn label.

    The relationships are invented for illustration: churn risk rises
    with inactivity, a single product, low balance and short tenure.
    This is not real customer data and not the Beta Bank dataset.
    """
    rng = np.random.default_rng(seed)
    tenure = rng.integers(0, 11, n)
    balance = np.round(rng.gamma(shape=2.0, scale=30000, size=n), 2)
    products = rng.integers(1, 5, n)
    is_active = rng.integers(0, 2, n)
    age = rng.integers(18, 81, n)
    credit_score = rng.integers(350, 851, n)

    logit = (
        -0.1
        - 0.22 * tenure
        - 0.000012 * balance
        + 0.95 * (products == 1)
        + 0.55 * (products >= 3)
        - 1.35 * is_active
        + 0.018 * (age - 40)
        - 0.0016 * (credit_score - 600)
    )
    prob = 1 / (1 + np.exp(-logit))
    churn = (rng.random(n) < prob).astype(int)

    return pd.DataFrame(
        {
            "tenure_years": tenure,
            "balance": balance,
            "num_products": products,
            "is_active": is_active,
            "age": age,
            "credit_score": credit_score,
            "churn": churn,
        }
    )


@st.cache_resource
def train_demo_model():
    """Train the demo Random Forest on synthetic data only."""
    df = make_synthetic_customers()
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df["churn"], test_size=0.25, random_state=SEED,
        stratify=df["churn"],
    )
    model = RandomForestClassifier(
        n_estimators=300, random_state=SEED, n_jobs=-1
    )
    model.fit(X_train, y_train)
    test_probs = model.predict_proba(X_test)[:, 1]
    return model, y_test.to_numpy(), test_probs


def main():
    st.set_page_config(page_title="Bank Churn Risk Demo", layout="centered")
    st.title("Bank Churn Risk Demo")
    st.markdown(
        "Interactive illustration of the **Beta Bank** churn project by "
        "Derik Petiz. In the original project, a Random Forest captured "
        "**67% of customers who would leave (recall)**, with **0.86 "
        "AUC-ROC**, **F1 0.63** and **59% precision** on **2,000 test "
        "customers**."
    )
    st.markdown(
        f"[Project repository]({REPO_URL}) · "
        f"[Derik Petiz on LinkedIn]({LINKEDIN_URL})"
    )
    st.warning(
        "Honest label: this page is a demo, not the original model. "
        "The interactive model below is trained on synthetic customer "
        "data generated in this app (fixed seed). Its probabilities "
        "and trade-offs illustrate the concept; they are not Beta Bank "
        "results."
    )

    model, y_test, test_probs = train_demo_model()

    st.header("Try a synthetic customer")
    st.caption(
        "Move the sliders to describe one invented customer and see "
        "the demo model's churn probability."
    )
    col1, col2 = st.columns(2)
    with col1:
        tenure = st.slider("Tenure (years)", 0, 10, 2)
        balance = st.slider("Balance (US$)", 0, 200000, 40000, step=5000)
        products = st.slider("Number of products", 1, 4, 1)
    with col2:
        active_label = st.radio(
            "Active member?", ["Active", "Inactive"], horizontal=True
        )
        age = st.slider("Age", 18, 80, 45)
        credit_score = st.slider("Credit score", 350, 850, 600, step=10)

    customer = pd.DataFrame(
        [
            {
                "tenure_years": tenure,
                "balance": balance,
                "num_products": products,
                "is_active": 1 if active_label == "Active" else 0,
                "age": age,
                "credit_score": credit_score,
            }
        ]
    )
    churn_prob = float(model.predict_proba(customer)[0, 1])
    st.metric("Demo churn probability (synthetic model)", f"{churn_prob:.0%}")
    st.progress(churn_prob)
    if churn_prob >= 0.5:
        st.markdown(
            "Above 50%, a retention team would typically flag this "
            "customer for a proactive contact before the cancellation "
            "request arrives."
        )
    else:
        st.markdown(
            "Below 50%, this customer would usually stay in normal "
            "monitoring instead of receiving a retention offer."
        )

    st.header("Threshold trade-off on synthetic test data")
    st.caption(
        "Computed on the synthetic test split generated in this app. "
        "Lowering the threshold catches more churners (recall up) but "
        "flags more customers who would have stayed (precision down)."
    )
    threshold = st.slider("Flagging threshold", 0.05, 0.95, 0.50, step=0.05)
    flagged = (test_probs >= threshold).astype(int)
    recall = recall_score(y_test, flagged, zero_division=0)
    precision = precision_score(y_test, flagged, zero_division=0)
    c1, c2, c3 = st.columns(3)
    c1.metric("Recall (synthetic)", f"{recall:.0%}")
    c2.metric("Precision (synthetic)", f"{precision:.0%}")
    c3.metric("Customers flagged", f"{int(flagged.sum())} / {len(y_test)}")

    thresholds = np.arange(0.05, 1.0, 0.05)
    curve = pd.DataFrame(
        {
            "threshold": thresholds,
            "recall": [
                recall_score(y_test, test_probs >= t, zero_division=0)
                for t in thresholds
            ],
            "precision": [
                precision_score(y_test, test_probs >= t, zero_division=0)
                for t in thresholds
            ],
        }
    ).set_index("threshold")
    st.line_chart(curve)
    st.dataframe(
        curve.style.format("{:.0%}"), use_container_width=True
    )

    st.header("What the business does with a flag")
    st.markdown(
        """
- **Act on the signal, not the request.** A flagged customer gets a
  proactive contact while there is still time to fix the reason:
  usage drop, silence in meetings, a repeated complaint.
- **False alarms have a cost.** At 59% precision in the original
  project, roughly 4 in 10 retention offers reach customers who
  would have stayed. The offer budget has to be priced against the
  revenue protected.
- **Missing a churner costs more.** Recall is the priority metric
  here because losing the customer usually costs far more than an
  unnecessary retention offer. The threshold is a business decision,
  not just a model setting.
- **Model plus context.** In 20+ years of B2B relationship work, the
  pattern is consistent: the model finds who to look at, the
  relationship team knows why, and the two together retain more than
  either alone.
"""
    )
    st.caption(
        "Demo built with synthetic data for illustration. Original "
        f"project: {REPO_URL}"
    )


if __name__ == "__main__":
    main()
