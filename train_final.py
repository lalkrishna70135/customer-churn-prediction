"""Train the final model, score it on the held-out rows and save it for the app.

Run: python train_final.py
The model and threshold were fixed from cross-validation (compare_models.py) before
the held-out rows were scored. Do not tune anything against the numbers printed here.
"""

import json
import os

import joblib
import numpy as np
import sklearn

from churn_core import churn_probability
from churn_features import input_columns
from compare_models import HERE, SEED, score, split_data, tune

MODEL = "Logistic regression"
# Flag a customer at or above this probability. See "Decision threshold" in README.md.
THRESHOLD = 0.3


def bootstrap_interval(y, p, metric, rounds=1000):
    """95% interval for a test score, from resampling the held-out customers."""
    rng = np.random.default_rng(SEED)
    y, p = np.asarray(y), np.asarray(p)
    picks = (rng.integers(0, len(y), len(y)) for _ in range(rounds))
    values = [score(y[i], p[i], THRESHOLD)[metric] for i in picks]
    return [round(float(v), 3) for v in np.percentile(values, [2.5, 97.5])]


def main():
    X_train, X_test, y_train, y_test = split_data()
    model, params = tune(MODEL, None, X_train, y_train, n_jobs=os.cpu_count())

    p = churn_probability(model, X_test)
    scores = {k: round(float(v), 3) for k, v in score(y_test, p, THRESHOLD).items()}
    average = float(y_train.mean())
    metadata = {
        "name": MODEL,
        "is_placeholder": False,
        "inputs": input_columns(),
        "sklearn_version": sklearn.__version__,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "average_churn_rate": round(average, 4),
        "decision_threshold": THRESHOLD,
        "params": params,
        "test_metrics": {
            **scores,
            "baseline_brier": round(float(((y_test - average) ** 2).mean()), 3),
            "share_flagged": round(float((p >= THRESHOLD).mean()), 3),
            "roc_auc_95": bootstrap_interval(y_test, p, "roc_auc"),
            "pr_auc_95": bootstrap_interval(y_test, p, "pr_auc"),
        },
    }
    out = HERE / "model"
    joblib.dump(model, out / "model.joblib")
    X_train.sample(300, random_state=SEED).to_csv(out / "background.csv", index=False)
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
