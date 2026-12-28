import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from compare_models import (  # noqa: E402
    MODELS,
    best_f1_threshold,
    choose_model,
    cross_validate_all,
    split_data,
    summarise,
    threshold_table,
)


def folds_with(**pr_auc):
    names = {"lr": "Logistic regression", "rf": "Random forest", "gb": "Gradient boosting"}
    return pd.DataFrame(
        [
            {"model": names[k], "class_weight": "none", "fold": i, "pr_auc": v}
            for k, values in pr_auc.items()
            for i, v in enumerate(values)
        ]
    )


def test_simpler_model_wins_a_near_tie():
    folds = folds_with(lr=[0.66, 0.67, 0.65], rf=[0.60, 0.61, 0.60], gb=[0.67, 0.66, 0.66])
    assert choose_model(folds) == "Logistic regression"


def test_clearly_better_complex_model_wins():
    folds = folds_with(lr=[0.60, 0.61, 0.60], rf=[0.61, 0.62, 0.62], gb=[0.70, 0.71, 0.71])
    assert choose_model(folds) == "Gradient boosting"


def test_best_f1_threshold_separates_perfect_scores():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.35, 0.9])
    assert best_f1_threshold(y, p) == pytest.approx(0.35)


def test_threshold_table_counts_flagged_customers():
    row = threshold_table(np.array([0, 1, 1, 0]), np.array([0.6, 0.7, 0.2, 0.1]), [0.5]).iloc[0]
    assert (row["share_flagged"], row["precision"], row["recall"]) == (0.5, 0.5, 0.5)


def test_every_model_runs_and_real_models_beat_the_baseline():
    X, _, y, _ = split_data()
    folds = cross_validate_all(X.head(600), y.head(600), n_splits=2, n_repeats=1)
    summary = summarise(folds).set_index(["model", "class_weight"])["pr_auc"]
    assert len(summary) == 7
    assert (summary[MODELS[1:]] > summary["Dummy"].iloc[0]).all()
