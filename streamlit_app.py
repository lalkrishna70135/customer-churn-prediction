"""Customer churn predictor. Run: streamlit run streamlit_app.py"""

import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from churn_core import ADD_ONS, LABELS, churn_probability, explain, make_customer

MODEL_DIR = Path(__file__).parent / "model"
RAISES, LOWERS = "Raises churn risk", "Lowers churn risk"
YES_NO = ["No", "Yes"]

st.set_page_config(page_title="Customer churn predictor", layout="wide")


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_DIR / "model.joblib")
    background = pd.read_csv(MODEL_DIR / "background.csv")
    metadata = json.loads((MODEL_DIR / "metadata.json").read_text())
    return model, background, metadata


def ask_customer(inputs):
    """Show a field for each input the model uses and return the answers."""
    values = {}

    def choose(name, options, index=0):
        if name in inputs:
            values[name] = st.selectbox(LABELS[name], options, index=index, key=name)

    account, services, person = st.columns(3)
    with account:
        st.subheader("Account")
        if "tenure" in inputs or "TotalCharges" in inputs:
            values["tenure"] = st.number_input(
                LABELS["tenure"], 0, 72, 6, key="tenure", help="The data covers 0 to 72."
            )
        choose("Contract", ["Month-to-month", "One year", "Two year"])
        if "MonthlyCharges" in inputs or "TotalCharges" in inputs:
            values["MonthlyCharges"] = st.number_input(
                LABELS["MonthlyCharges"], 18.0, 120.0, 70.0, key="MonthlyCharges"
            )
        choose(
            "PaymentMethod",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        choose("PaperlessBilling", YES_NO, 1)
    with services:
        st.subheader("Services")
        choose("PhoneService", YES_NO, 1)
        if values.get("PhoneService") == "No":
            values["MultipleLines"] = "No phone service"
        else:
            choose("MultipleLines", YES_NO)
        choose("InternetService", ["DSL", "Fiber optic", "No"], 1)
        if values.get("InternetService") == "No":
            values.update(dict.fromkeys(ADD_ONS, "No internet service"))
        else:
            available = [a for a in ADD_ONS if a in inputs]
            chosen = st.multiselect(
                "Internet add-ons",
                available,
                format_func=LABELS.get,
                key="add_ons",
                placeholder="None",
            )
            values.update({a: "Yes" if a in chosen else "No" for a in available})
    with person:
        st.subheader("Customer")
        choose("gender", ["Female", "Male"])
        choose("SeniorCitizen", YES_NO)
        choose("Partner", YES_NO)
        choose("Dependents", YES_NO)
    return values


def factor_chart(factors):
    data = factors.assign(
        direction=[RAISES if e > 0 else LOWERS for e in factors["effect"]],
        name=factors["label"] + ": " + factors["value"],
        points=factors["effect"] * 100,
    )
    data["text"] = data["points"].map("{:+.1f}".format)
    reach = data["points"].abs().max() * 1.25
    dark = st.context.theme.type == "dark"
    ink = "#efefef" if dark else "#191919"
    base = alt.Chart(data).encode(
        y=alt.Y("name:N", sort=None, title=None, axis=alt.Axis(labelLimit=320)),
        x=alt.X(
            "points:Q",
            title="Effect on churn probability (percentage points)",
            scale=alt.Scale(domain=[-reach, reach]),
            axis=alt.Axis(tickCount=5),
        ),
        tooltip=[
            alt.Tooltip("name:N", title="Detail"),
            alt.Tooltip("text:N", title="Effect (points)"),
        ],
    )
    bars = base.mark_bar(size=18, cornerRadiusEnd=4).encode(
        color=alt.Color(
            "direction:N",
            title=None,
            scale=alt.Scale(domain=[RAISES, LOWERS], range=["#e34948", "#2a78d6"]),
            legend=alt.Legend(orient="top"),
        )
    )
    right = base.transform_filter("datum.points > 0").mark_text(
        align="left", dx=5, color=ink
    )
    left = base.transform_filter("datum.points <= 0").mark_text(
        align="right", dx=-5, color=ink
    )
    return (bars + right.encode(text="text:N") + left.encode(text="text:N")).properties(
        height=alt.Step(34)
    )


model, background, meta = load_model()

st.title("Customer churn predictor")
if meta["is_placeholder"]:
    st.warning(
        "**Placeholder model.** This simple model is trained on IBM's public sample of a "
        "fictional telecom company. Do not use it for decisions about real customers."
    )

values = ask_customer(meta["inputs"])
customer = make_customer(values, meta["inputs"])
probability = churn_probability(model, customer)[0]
average = meta["average_churn_rate"]
factors = explain(model, customer, background)

if values.get("PhoneService") == "No" and values.get("InternetService") != "DSL":
    st.info(
        "No customer in the training data has this mix of phone and internet service, "
        "so treat this prediction with extra caution."
    )

st.divider()
result, reasons = st.columns([1, 2], gap="large")
with result:
    st.metric("Churn probability", f"{probability:.0%}")
    st.progress(float(probability))
    gap = (probability - average) * 100
    side = "above" if gap >= 0 else "below"
    st.write(
        f"That is {abs(gap):.0f} points {side} the average churn rate of {average:.0%} "
        "in the training data."
    )
with reasons:
    st.subheader("Main factors")
    st.altair_chart(factor_chart(factors.head(6)), width="stretch")
    st.caption(
        "Each bar compares this prediction with the average prediction when only that "
        "detail is replaced by other customers' values. The bars do not add up to the "
        "probability, and they show what the model learned, not what causes churn."
    )
    with st.expander("All factors as a table"):
        st.dataframe(
            pd.DataFrame(
                {
                    "Detail": factors["label"],
                    "This customer": factors["value"],
                    "Effect (points)": (factors["effect"] * 100).round(1),
                }
            ),
            hide_index=True,
        )

with st.expander("About this model"):
    scores = meta["test_metrics"]
    st.write(
        f"{meta['name']}, trained on {meta['train_rows']:,} customers and tested on "
        f"{meta['test_rows']:,} others. ROC AUC {scores['roc_auc']}, "
        f"PR AUC {scores['pr_auc']} (guessing scores about {average:.2f}), Brier score "
        f"{scores['brier']} (always predicting the average scores "
        f"{scores['baseline_brier']}; lower is better)."
    )
