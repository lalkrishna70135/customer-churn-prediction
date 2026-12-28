"""Train the PLACEHOLDER model. Run: python train_placeholder.py"""

import json
from pathlib import Path

import joblib
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn_core import CATEGORICAL, churn_probability, load_data

HERE = Path(__file__).parent
SEED = 42


def main():
    X, y = load_data(HERE / "data" / "telco_churn.csv")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    # The charge columns are left out. Monthly charge is almost fixed by the services
    # a customer has, so a linear model gave it a misleading sign (a higher bill
    # appeared to lower churn). Total is close to tenure x monthly charge.
    inputs = [*CATEGORICAL, "tenure"]
    X_train, X_test = X_train[inputs], X_test[inputs]
    model = make_pipeline(
        ColumnTransformer(
            [
                ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
                ("num", StandardScaler(), ["tenure"]),
            ]
        ),
        LogisticRegression(max_iter=2000),
    ).fit(X_train, y_train)
    baseline = DummyClassifier().fit(X_train, y_train)

    p = churn_probability(model, X_test)
    metadata = {
        "name": "Placeholder logistic regression",
        "is_placeholder": True,
        "inputs": inputs,
        "sklearn_version": sklearn.__version__,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "average_churn_rate": round(float(y_train.mean()), 4),
        "test_metrics": {
            "roc_auc": round(roc_auc_score(y_test, p), 3),
            "pr_auc": round(average_precision_score(y_test, p), 3),
            "brier": round(brier_score_loss(y_test, p), 3),
            "baseline_brier": round(
                brier_score_loss(y_test, churn_probability(baseline, X_test)), 3
            ),
        },
    }
    out = HERE / "model"
    out.mkdir(exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    X_train.sample(300, random_state=SEED).to_csv(out / "background.csv", index=False)
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
