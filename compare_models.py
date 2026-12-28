"""Compare churn models with nested cross-validation on the training rows only.

Run: python compare_models.py
Writes reports/model_comparison.csv and reports/thresholds.csv.
The held-out 20% is never scored here; train_final.py does that once.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from churn_core import load_data
from churn_features import input_columns, make_features

HERE = Path(__file__).parent
SEED = 42
# Ordered from simplest to most complex: choose_model() relies on this order.
MODELS = ["Dummy", "Logistic regression", "Random forest", "Gradient boosting"]
WEIGHTS = {"none": None, "balanced": "balanced"}


def split_data():
    """The project's fixed 80/20 stratified split. The 20% is only for train_final.py."""
    X, y = load_data(HERE / "data" / "telco_churn.csv")
    X = X[input_columns()]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def make_model(name, class_weight=None):
    """An unfitted pipeline and the small grid it is tuned over."""
    kind = "linear" if name == "Logistic regression" else "tree"
    if name == "Dummy":
        estimator, grid = DummyClassifier(), {}
    elif name == "Logistic regression":
        estimator = LogisticRegression(max_iter=5000, class_weight=class_weight)
        grid = {"model__alpha": [0.1, 1, 10, 100]}  # 1 / C
    elif name == "Random forest":
        estimator = RandomForestClassifier(
            n_estimators=200, class_weight=class_weight, random_state=SEED, n_jobs=1
        )
        grid = {"model__min_samples_leaf": [5, 15, 40], "model__max_features": ["sqrt", 0.4]}
    elif name == "Gradient boosting":
        estimator = HistGradientBoostingClassifier(
            max_iter=150, class_weight=class_weight, random_state=SEED
        )
        grid = {"model__learning_rate": [0.03, 0.08], "model__max_leaf_nodes": [4, 8, 16]}
    else:
        raise ValueError(f"Unknown model: {name}")
    return Pipeline([("features", make_features(kind)), ("model", estimator)]), grid


def tune(name, class_weight, X, y, n_jobs=1):
    pipeline, grid = make_model(name, class_weight)
    if not grid:
        return pipeline.fit(X, y), {}
    inner = StratifiedKFold(3, shuffle=True, random_state=SEED)
    search = GridSearchCV(pipeline, grid, scoring="average_precision", cv=inner, n_jobs=n_jobs)
    search.fit(X, y)
    return search.best_estimator_, search.best_params_


def best_f1_threshold(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def score(y, p, threshold=0.5):
    flagged = p >= threshold
    return {
        "pr_auc": average_precision_score(y, p),
        "roc_auc": roc_auc_score(y, p),
        "brier": brier_score_loss(y, p),
        "precision": precision_score(y, flagged, zero_division=0),
        "recall": recall_score(y, flagged),
        "f1": f1_score(y, flagged),
    }


def _one_fold(name, weight, fold, X, y, train, test):
    X_fit, y_fit = X.iloc[train], y.iloc[train]
    model, params = tune(name, WEIGHTS[weight], X_fit, y_fit)
    # The threshold is picked from out-of-fold predictions on the fitting rows.
    inner = StratifiedKFold(3, shuffle=True, random_state=SEED + 1)
    oof = cross_val_predict(clone(model), X_fit, y_fit, cv=inner, method="predict_proba")[:, 1]
    threshold = best_f1_threshold(y_fit, oof)
    p = model.predict_proba(X.iloc[test])[:, 1]
    y_test = y.iloc[test]
    tuned = score(y_test, p, threshold)
    return {
        "model": name,
        "class_weight": weight,
        "fold": fold,
        **score(y_test, p),
        "tuned_threshold": threshold,
        "f1_tuned": tuned["f1"],
        "precision_tuned": tuned["precision"],
        "recall_tuned": tuned["recall"],
        "params": str(params),
    }


def cross_validate_all(X, y, n_splits=5, n_repeats=2, models=MODELS):
    """One row per model, class weighting and outer fold. Folds are shared."""
    folds = list(
        RepeatedStratifiedKFold(
            n_splits=n_splits, n_repeats=n_repeats, random_state=SEED
        ).split(X, y)
    )
    jobs = [
        delayed(_one_fold)(name, weight, i, X, y, train, test)
        for name in models
        for weight in (["none"] if name == "Dummy" else WEIGHTS)
        for i, (train, test) in enumerate(folds)
    ]
    return pd.DataFrame(Parallel(n_jobs=os.cpu_count())(jobs))


def choose_model(folds):
    """The simplest unweighted model within one standard error of the best PR AUC.

    The standard error is of the fold-by-fold difference from the best model.
    """
    scores = (
        folds[(folds["class_weight"] == "none") & (folds["model"] != "Dummy")]
        .pivot(index="fold", columns="model", values="pr_auc")
    )
    best = scores.mean().idxmax()
    gap = scores.rsub(scores[best], axis=0)
    close = gap.mean() <= gap.std() / np.sqrt(len(gap))
    return next(m for m in MODELS if m in scores and (m == best or close[m]))


def summarise(folds):
    grouped = folds.drop(columns=["fold", "params"]).groupby(
        ["model", "class_weight"], sort=False
    )
    out = grouped.mean()
    out.insert(1, "pr_auc_sd", grouped["pr_auc"].std())
    return out.round(3).reset_index()


def threshold_table(y, p, thresholds):
    """What flagging everyone at or above each threshold would mean."""
    rows = []
    for t in thresholds:
        s = score(y, p, t)
        rows.append(
            {
                "threshold": round(t, 3),
                "share_flagged": (p >= t).mean(),
                **{k: s[k] for k in ("precision", "recall", "f1")},
            }
        )
    return pd.DataFrame(rows).round(3)


def main():
    X, _, y, _ = split_data()
    folds = cross_validate_all(X, y)
    summary = summarise(folds)
    chosen = choose_model(folds)
    print(summary.to_string(index=False))
    print(f"\nChosen: {chosen}")
    print(folds[folds["model"] == chosen]["params"].value_counts().to_string())

    model, _ = tune(chosen, None, X, y, n_jobs=os.cpu_count())
    outer = StratifiedKFold(5, shuffle=True, random_state=SEED)
    p = cross_val_predict(clone(model), X, y, cv=outer, method="predict_proba")[:, 1]
    table = threshold_table(y, p, [0.2, 0.3, best_f1_threshold(y, p), 0.4, 0.5, 0.6])
    print("\n" + table.to_string(index=False))

    out = HERE / "reports"
    out.mkdir(exist_ok=True)
    summary.to_csv(out / "model_comparison.csv", index=False)
    table.to_csv(out / "thresholds.csv", index=False)


if __name__ == "__main__":
    main()
