import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest
import sklearn
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from churn_core import (  # noqa: E402
    ADD_ONS,
    FEATURES,
    churn_probability,
    explain,
    load_data,
    make_customer,
)


@pytest.fixture
def app():
    test = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
    assert not test.exception
    return test


def shown(app):
    return int(app.metric[0].value.rstrip("%"))


def test_loads_with_prediction_and_placeholder_label(app):
    assert 0 <= shown(app) <= 100
    assert "Placeholder model" in app.warning[0].value


def test_longer_contract_and_tenure_lower_the_prediction(app):
    before = shown(app)
    app.selectbox(key="Contract").select("Two year")
    app.number_input(key="tenure").set_value(60)
    app.run()
    assert not app.exception
    assert shown(app) < before


def test_no_internet_hides_add_ons(app):
    app.selectbox(key="InternetService").select("No").run()
    assert not app.exception
    assert not app.multiselect


def test_unseen_service_mix_shows_a_caution(app):
    assert not app.info
    app.selectbox(key="PhoneService").select("No").run()
    assert not app.exception
    assert app.info


def test_app_matches_model_on_a_known_customer(app):
    model = joblib.load(ROOT / "model" / "model.joblib")
    X, _ = load_data(ROOT / "data" / "telco_churn.csv")
    row = X[(X["InternetService"] == "DSL") & (X["PhoneService"] == "Yes")].iloc[[0]]
    c = row.iloc[0]
    for name in ("gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
                 "MultipleLines", "InternetService", "Contract", "PaperlessBilling",
                 "PaymentMethod"):
        app.selectbox(key=name).select(c[name])
    app.number_input(key="tenure").set_value(int(c["tenure"]))
    app.multiselect(key="add_ons").set_value([a for a in ADD_ONS if c[a] == "Yes"])
    app.run()
    assert app.metric[0].value == f"{churn_probability(model, row)[0]:.0%}"


class TenureOnly:
    """Stand-in model: probability is 1 - tenure / 100 and nothing else matters."""

    def predict_proba(self, rows):
        p = 1 - rows["tenure"].to_numpy() / 100
        return pd.DataFrame({0: 1 - p, 1: p}).to_numpy()


def test_factor_method_finds_the_only_real_driver():
    background = pd.read_csv(ROOT / "model" / "background.csv")
    customer = background.iloc[[0]].assign(tenure=5)
    factors = explain(TenureOnly(), customer, background).set_index("feature")["effect"]
    expected = (background["tenure"].mean() - 5) / 100
    assert factors["tenure"] == pytest.approx(expected)
    assert factors.drop("tenure").abs().max() == pytest.approx(0)


def test_installed_sklearn_matches_the_saved_model():
    meta = json.loads((ROOT / "model" / "metadata.json").read_text())
    assert meta["sklearn_version"] == sklearn.__version__


def test_total_is_kept_consistent_for_models_that_use_charges():
    X, _ = load_data(ROOT / "data" / "telco_churn.csv")
    background = X.head(50)
    values = {**X.iloc[1].to_dict(), "tenure": 10, "MonthlyCharges": 50.0}
    customer = make_customer(values, FEATURES)
    assert customer["TotalCharges"].iloc[0] == 500

    class CheckTotal(TenureOnly):
        def predict_proba(self, rows):
            total = rows["tenure"] * rows["MonthlyCharges"]
            assert (rows["TotalCharges"] - total).abs().max() < 1e-6
            return super().predict_proba(rows)

    assert "MonthlyCharges" in set(explain(CheckTotal(), customer, background)["feature"])
