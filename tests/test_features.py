import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from churn_core import churn_probability, explain, load_data, make_customer  # noqa: E402
from churn_features import input_columns, make_features  # noqa: E402

KINDS = ["linear", "tree"]


@pytest.fixture(scope="module")
def split():
    X, y = load_data(ROOT / "data" / "telco_churn.csv")
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


@pytest.fixture
def customer(split):
    """A fibre customer, 5 months in, on a monthly contract with two protections."""
    return split[0].iloc[[0]].assign(
        tenure=5,
        Contract="Month-to-month",
        PhoneService="Yes",
        MultipleLines="No",
        InternetService="Fiber optic",
        OnlineSecurity="Yes",
        OnlineBackup="No",
        DeviceProtection="Yes",
        TechSupport="No",
        StreamingTV="Yes",
        StreamingMovies="Yes",
    )


def tree_row(split, customer):
    return make_features("tree").fit(split[0]).transform(customer).iloc[0]


@pytest.mark.parametrize("tenure, contract, expected", [
    (12, "Month-to-month", 1),
    (13, "Month-to-month", 0),
    (5, "One year", 0),
])
def test_first_year_monthly_flags_only_new_customers_free_to_leave(
    split, customer, tenure, contract, expected
):
    row = tree_row(split, customer.assign(tenure=tenure, Contract=contract))
    assert row["first_year_monthly"] == expected


def test_protection_count_ignores_streaming(split, customer):
    assert tree_row(split, customer)["protection_count"] == 2


def test_protection_count_is_zero_without_internet(split):
    X = split[0]
    offline = X[X["InternetService"] == "No"].iloc[[0]]
    assert tree_row(split, offline)["protection_count"] == 0


def test_linear_log_tenure_is_the_scaled_log_of_tenure(split):
    X = split[0]
    out = make_features("linear").fit_transform(X)
    log = np.log1p(X["tenure"])
    expected = (log - log.mean()) / log.std(ddof=0)
    np.testing.assert_allclose(out["log_tenure"], expected)


def test_each_kind_gets_only_the_derived_features_it_can_use(split):
    linear = set(make_features("linear").fit_transform(split[0]))
    tree = set(make_features("tree").fit_transform(split[0]))
    assert {"log_tenure", "first_year_monthly"} <= linear
    assert {"protection_count", "first_year_monthly"} <= tree
    assert "protection_count" not in linear
    assert "log_tenure" not in tree


def test_tree_tenure_stays_in_months(split, customer):
    assert tree_row(split, customer)["tenure"] == 5


@pytest.mark.parametrize("kind", KINDS)
def test_no_two_output_columns_are_identical(split, kind):
    out = make_features(kind).fit_transform(split[0])
    assert not out.T.duplicated().any()


@pytest.mark.parametrize("kind", KINDS)
def test_output_is_numeric_and_complete(split, kind):
    out = make_features(kind, include_charges=True).fit_transform(split[0])
    assert all(pd.api.types.is_numeric_dtype(t) for t in out.dtypes)
    assert np.isfinite(out.to_numpy(dtype=float)).all()


def test_scaling_is_learned_from_the_fitted_rows_only(split):
    X_train, X_test, *_ = split
    features = make_features("linear").fit(X_train)
    before = features.transform(X_test.head(5))
    shifted = X_test.assign(tenure=X_test["tenure"].where(
        X_test.index.isin(X_test.head(5).index), 9999
    ))
    after = features.transform(shifted).head(5)
    pd.testing.assert_frame_equal(before, after)
    assert abs(features.transform(X_train)["tenure"].mean()) < 1e-9


@pytest.mark.parametrize("include_charges", [False, True])
def test_needs_only_the_listed_input_columns(split, include_charges):
    columns = input_columns(include_charges)
    features = make_features("tree", include_charges).fit(split[0][columns])
    out = features.transform(split[1])
    assert ("MonthlyCharges" in out) == include_charges
    assert "TotalCharges" not in columns


def test_missing_column_is_named_in_the_error(split):
    with pytest.raises(ValueError, match="Contract"):
        make_features("linear").fit(split[0].drop(columns="Contract"))


def test_unknown_category_is_an_error_not_a_silent_guess(split, customer):
    features = make_features("linear").fit(split[0])
    with pytest.raises(ValueError, match="unknown categories"):
        features.transform(customer.assign(Contract="Three year"))


def test_unknown_kind_is_rejected():
    with pytest.raises(ValueError, match="kind"):
        make_features("forest")


@pytest.mark.parametrize("kind", KINDS)
def test_feature_names_match_the_output(split, kind):
    features = make_features(kind).fit(split[0])
    out = features.transform(split[0])
    assert list(features.get_feature_names_out()) == list(out)


def test_input_is_not_modified(split):
    X = split[0].copy()
    make_features("linear").fit_transform(X)
    pd.testing.assert_frame_equal(X, split[0])


@pytest.mark.parametrize("kind", KINDS)
def test_works_with_the_app_functions(split, kind):
    X_train, _, y_train, _ = split
    model = make_pipeline(clone(make_features(kind)), LogisticRegression(max_iter=5000))
    model.fit(X_train, y_train)
    one = make_customer(X_train.iloc[0].to_dict(), input_columns())
    background = X_train[input_columns()].head(50)
    assert 0 < churn_probability(model, one)[0] < 1
    assert np.isfinite(explain(model, one, background)["effect"]).all()


def test_saved_model_loads_in_a_new_process(split, tmp_path):
    X_train, _, y_train, _ = split
    model = make_pipeline(make_features("linear"), LogisticRegression(max_iter=5000))
    joblib.dump(model.fit(X_train, y_train), tmp_path / "model.joblib")
    X_train.head(3).to_csv(tmp_path / "rows.csv", index=False)
    code = (
        "import sys, joblib, pandas as pd;"
        "m = joblib.load(sys.argv[1]);"
        "print(*m.predict_proba(pd.read_csv(sys.argv[2]))[:, 1])"
    )
    run = subprocess.run(
        [sys.executable, "-c", code, tmp_path / "model.joblib", tmp_path / "rows.csv"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    expected = churn_probability(model, X_train.head(3))
    np.testing.assert_allclose([float(v) for v in run.stdout.split()], expected)
