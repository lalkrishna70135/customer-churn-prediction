"""Feature engineering: raw customer columns in, model-ready numbers out.

    model = make_pipeline(make_features("linear"), LogisticRegression())
    model.fit(X_train[input_columns()], y_train)

make_features returns an unfitted scikit-learn transformer. Put it inside the model
pipeline, as above, so that cross-validation refits it on each training fold and
nothing is learned from held-out rows. Input columns are those of churn_core.load_data.

Derived features, and why each is there:

- first_year_monthly (both kinds): 1 for a month-to-month customer in the first 12
  months. New customers with no commitment are the group most free to leave, and a
  linear model cannot combine contract and tenure by itself.
- log_tenure (linear only): churn falls steeply in the first months and then levels
  off. A straight line in tenure misses that bend. Trees ignore this kind of rescaling.
- protection_count (tree only): how many of online security, online backup, device
  protection and tech support the customer has. Each one makes leaving more of a
  hassle. A tree needs many splits to count them. For a linear model the count is just
  the sum of columns it already has.
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn_core import ADD_ONS, CATEGORICAL

PROTECTIONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]
DERIVED = {
    "linear": ["log_tenure", "first_year_monthly"],
    "tree": ["protection_count", "first_year_monthly"],
}


def input_columns(include_charges=False):
    """Raw columns the features need. Use as `inputs` in model/metadata.json.

    TotalCharges is never used: it is about tenure x MonthlyCharges, and the app can
    only estimate it that way.
    """
    return [*CATEGORICAL, "tenure", *(["MonthlyCharges"] if include_charges else [])]


class ChurnFeatures(TransformerMixin, BaseEstimator):
    """Tidy the categories and add the derived columns. Learns nothing from the data."""

    def __init__(self, include_charges=False):
        self.include_charges = include_charges

    def fit(self, X, y=None):
        return self

    def __sklearn_is_fitted__(self):
        return True

    def get_feature_names_out(self, input_features=None):
        columns = input_columns(self.include_charges)
        added = ["first_year_monthly", "log_tenure", "protection_count"]
        return np.array([*columns, *added], dtype=object)

    def transform(self, X):
        columns = input_columns(self.include_charges)
        missing = [c for c in columns if c not in X]
        if missing:
            raise ValueError(f"Missing input columns: {missing}")
        out = X[columns].copy()
        # "No internet service" repeats InternetService = "No" in six more columns, and
        # "No phone service" repeats PhoneService = "No". Keep each fact once.
        out[ADD_ONS] = out[ADD_ONS].replace("No internet service", "No")
        out["MultipleLines"] = out["MultipleLines"].replace("No phone service", "No")

        monthly = out["Contract"] == "Month-to-month"
        out["first_year_monthly"] = (monthly & (out["tenure"] <= 12)).astype(int)
        out["log_tenure"] = np.log1p(out["tenure"])
        out["protection_count"] = (out[PROTECTIONS] == "Yes").sum(axis=1)
        return out


def make_features(kind, include_charges=False):
    """Unfitted transformer from raw columns to a numeric DataFrame.

    kind: "linear" scales the numbers; "tree" leaves them in their own units.
    include_charges: also use MonthlyCharges. Off by default because the services
        almost fix the bill, which gives linear models a misleading sign for it.

    A category not seen in training raises an error instead of a silent guess.
    """
    if kind not in DERIVED:
        raise ValueError(f"kind must be one of {list(DERIVED)}, not {kind!r}")
    numeric = [c for c in input_columns(include_charges) if c not in CATEGORICAL]
    encode = ColumnTransformer(
        [
            ("cat", OneHotEncoder(drop="if_binary", sparse_output=False), CATEGORICAL),
            (
                "num",
                StandardScaler() if kind == "linear" else "passthrough",
                numeric + DERIVED[kind],
            ),
        ],
        verbose_feature_names_out=False,
    )
    return make_pipeline(ChurnFeatures(include_charges), encode).set_output(
        transform="pandas"
    )
