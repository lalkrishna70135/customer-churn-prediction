"""Shared pieces: the input schema, data loading, and the churn factor method."""

import pandas as pd

ADD_ONS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]
CATEGORICAL = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    *ADD_ONS,
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
# All columns a model may use. model/metadata.json lists the ones it does use,
# and the app asks for those only.
FEATURES = CATEGORICAL + NUMERIC

LABELS = {
    "gender": "Gender",
    "SeniorCitizen": "Senior citizen",
    "Partner": "Has a partner",
    "Dependents": "Has dependents",
    "PhoneService": "Phone service",
    "MultipleLines": "Multiple lines",
    "InternetService": "Internet service",
    "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection",
    "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies",
    "Contract": "Contract",
    "PaperlessBilling": "Paperless billing",
    "PaymentMethod": "Payment method",
    "tenure": "Months as a customer",
    "MonthlyCharges": "Monthly charge",
}


def load_data(path):
    df = pd.read_csv(path)
    # 11 brand-new customers (tenure 0) have a blank total: nothing billed yet.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    return df[FEATURES], (df["Churn"] == "Yes").astype(int)


def make_customer(values, inputs):
    """One-row DataFrame holding the model's input columns.

    TotalCharges is estimated from tenure and monthly charge, not asked for.
    """
    values = dict(values)
    if "TotalCharges" in inputs:
        values["TotalCharges"] = values["tenure"] * values["MonthlyCharges"]
    return pd.DataFrame([values])[list(inputs)]


def churn_probability(model, rows):
    return model.predict_proba(rows)[:, 1]


def _swap(customer, background, feature):
    """Copies of the customer in which `feature` takes values seen in `background`.

    Related columns move together so that no impossible customer is scored.
    Returns None when the feature does not apply to this customer.
    """
    if feature in ADD_ONS:
        if customer[feature].iloc[0] == "No internet service":
            return None
        background = background[background["InternetService"] != "No"]
    if feature == "MultipleLines":
        if customer[feature].iloc[0] == "No phone service":
            return None
        background = background[background["PhoneService"] == "Yes"]

    rows = customer.loc[customer.index.repeat(len(background))].reset_index(drop=True)
    source = background.reset_index(drop=True)
    had_internet = customer["InternetService"].iloc[0] != "No"
    had_phone = customer["PhoneService"].iloc[0] == "Yes"
    rows[feature] = source[feature]

    if feature == "InternetService":
        # Keep the customer's own add-ons unless internet is gained or lost.
        changed = (source["InternetService"] != "No") != had_internet
        rows.loc[changed, ADD_ONS] = source.loc[changed, ADD_ONS]
    if feature == "PhoneService":
        changed = (source["PhoneService"] == "Yes") != had_phone
        rows.loc[changed, "MultipleLines"] = source.loc[changed, "MultipleLines"]
    if feature in ("tenure", "MonthlyCharges") and "TotalCharges" in rows:
        rows["TotalCharges"] = rows["tenure"] * rows["MonthlyCharges"]
    return rows


def explain(model, customer, background):
    """How far each detail moves this prediction, in probability points.

    effect = prediction - average prediction when only that detail is replaced
    with values from the background customers. Works for any classifier with
    predict_proba. Effects do not add up to the prediction, and they describe
    the model, not cause and effect.
    """
    base = churn_probability(model, customer)[0]
    swaps = {f: _swap(customer, background, f) for f in LABELS if f in customer}
    swaps = {f: rows for f, rows in swaps.items() if rows is not None}
    scored = pd.concat(swaps, names=["feature", "row"])
    means = (
        pd.Series(churn_probability(model, scored), index=scored.index)
        .groupby("feature")
        .mean()
    )
    out = pd.DataFrame({"feature": means.index, "effect": base - means.to_numpy()})
    out["label"] = out["feature"].map(LABELS)
    out["value"] = [str(customer[f].iloc[0]) for f in out["feature"]]
    order = out["effect"].abs().sort_values(ascending=False).index
    return out.loc[order].reset_index(drop=True)
