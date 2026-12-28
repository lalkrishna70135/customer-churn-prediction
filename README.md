# Customer churn predictor

A Streamlit app that takes a customer's details and shows the predicted churn
probability and the main factors behind it.

The model is a logistic regression, picked by cross-validation against a random forest
and gradient boosting. See [Model comparison](#model-comparison).

## Run it

Use Python 3.13.

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Tests: `pip install -r requirements-dev.txt`, then `python -m pytest`.

## Explore the data

[`notebooks/eda.ipynb`](notebooks/eda.ipynb) covers data quality, the churn rate and which
customers leave most, with a summary at the top. GitHub shows it with its charts. To run it:

```
pip install -r requirements-notebook.txt
jupyter lab notebooks/eda.ipynb
```

## Deploy to Streamlit Community Cloud

1. Put this folder in a GitHub repository, including `model/`. It can be the whole
   repository or a subfolder. Keep `requirements.txt` beside `streamlit_app.py`.
2. Sign in at https://share.streamlit.io and connect GitHub.
3. Click **Create app**, then **Yup, I have an app.**
4. Choose the repository and branch. Set the file path to `streamlit_app.py`, or
   `<subfolder>/streamlit_app.py`.
5. Open **Advanced settings** and set **Python version** to **3.13**. The default is
   3.12, and the pinned packages were tested on 3.13. No secrets are needed.
6. Save and deploy. Then check that the page shows a probability and a factor chart.

An app from a public repository is public by default. One from a private repository is
private by default, and you can have only one private app at a time. Change this under
the app's **Sharing** settings.

Steps checked on 28 December 2026 against the
[deploy](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) and
[sharing](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app) docs.

## Feature engineering

`churn_features.py` turns the raw columns into model inputs. It goes inside the model
pipeline, so each cross-validation fold learns its encoding and scaling from its own
training rows only.

```python
model = make_pipeline(make_features("linear"), LogisticRegression())  # or "tree"
model.fit(X_train[input_columns()], y_train)
```

It merges the repeated "No internet service" and "No phone service" categories,
one-hot encodes, scales numbers for linear models, and adds these features. Churn rates
are from the 5,634 training rows.

| Feature | Used by | Reason |
|---|---|---|
| `log_tenure` | linear | Churn drops fast, then levels off: 55% in months 0 to 3, 40% in months 4 to 12, 10% after four years. |
| `first_year_monthly` | both | 51% of month-to-month customers in their first 12 months churn, against 9% on one-year contracts. |
| `protection_count` | tree | Among internet customers, churn falls from 57% with no protection add-ons to 5% with all four. |

Effect on the training rows (5-fold cross-validation, repeated twice), compared with
plain one-hot encoding plus tenure:

| Model | ROC AUC | PR AUC |
|---|---|---|
| Logistic regression | 0.844 to 0.850 | 0.658 to 0.672 |
| Gradient boosting | 0.847 to 0.847 | 0.665 to 0.665 |

The gain is for linear models and comes almost entirely from `log_tenure`. Boosted trees
already find these patterns. The features were chosen on these same rows, so treat the
gain as slightly optimistic.

`MonthlyCharges` is off by default (`include_charges=True` adds it) and brought no gain.
`TotalCharges` is not used, because the app can only estimate it.

## Model comparison

`python compare_models.py` compares the models on the 5,634 training rows only (about
90 seconds on 4 cores). Each score is the mean of 10 outer folds (5-fold, repeated
twice). Settings and thresholds are tuned inside each fold's training part.

| Model | PR AUC | ROC AUC | Brier | F1 at 0.5 | F1 at tuned threshold |
|---|---|---|---|---|---|
| Dummy (always the average) | 0.265 | 0.500 | 0.195 | 0.000 | 0.419 |
| **Logistic regression** | **0.673** | **0.851** | **0.133** | 0.598 | 0.634 |
| Random forest | 0.663 | 0.848 | 0.135 | 0.571 | 0.634 |
| Gradient boosting | 0.670 | 0.850 | 0.134 | 0.589 | 0.634 |

The rule is to take the simplest model within one standard error of the best PR AUC.
Logistic regression also has the best score outright, but the three real models are
close. It is chosen because it is as good, simpler and easier to explain. The features
were chosen partly for linear models on these same rows, which may favour it slightly.

**Class imbalance.** 27% of customers churn. `class_weight="balanced"` did not improve
PR AUC or the F1 at a tuned threshold for any model, and it made the probabilities worse
(Brier 0.133 to 0.162 for logistic regression). The app shows a probability, so the
final model is unweighted and imbalance is handled by the threshold.

**Decision threshold.** Cross-validated on the training rows:

| Flag at or above | Customers flagged | Precision | Recall | F1 |
|---|---|---|---|---|
| 0.20 | 48% | 0.478 | 0.872 | 0.617 |
| **0.30** | 37% | 0.544 | 0.759 | 0.633 |
| 0.40 | 28% | 0.612 | 0.647 | 0.629 |
| 0.50 | 21% | 0.679 | 0.530 | 0.596 |

F1 is nearly flat from 0.3 to 0.4, so 0.30 is chosen to catch more churners. It suits a
case where missing a churner costs a bit over twice as much as contacting someone who
would have stayed. With real costs, use wasted contact cost / (wasted contact cost +
missed churner cost). It is stored as `decision_threshold` in `model/metadata.json`; the
app does not use it yet.

**Held-out result.** `python train_final.py` fits the chosen model on the training rows
and scores the 1,409 held-out customers: PR AUC 0.663 (95% interval 0.613 to 0.714), ROC
AUC 0.848 (0.827 to 0.869), Brier 0.135. At 0.30 it flags 38% of customers, with
precision 0.542 and recall 0.773. The model and threshold were fixed before this step.
The earlier placeholder was scored on the same rows, so they were not completely unseen
by the project.

## Swap in another model

`train_final.py` writes these three files in `model/`. The app code should not need to change.

- `model.joblib`: a fitted scikit-learn pipeline with `predict_proba`, where class 1 is
  churn. It takes raw columns and does its own encoding and scaling. If it uses custom
  classes, add the module that defines them to this folder.
- `background.csv`: about 300 training rows with the same input columns.
- `metadata.json`: same keys as now. `inputs` lists the raw columns the model takes, and
  the app asks for only those. Set `is_placeholder` to `false` to remove the banner.

Column names and values are defined in `churn_core.py` (`SeniorCitizen` is "Yes"/"No").
Save the model with the scikit-learn version pinned in `requirements.txt`. Only load
`.joblib` files you trust, because loading one can run code.

## Data

`data/telco_churn.csv` is IBM's Telco Customer Churn sample (7,043 customers of a
fictional company), from
[IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d),
a repository under the Apache 2.0 licence.

## Choices to review

- The model ignores monthly and total charges. A bill is almost fixed by the
  services, so the linear model wrongly suggested that higher bills lower churn. Leaving
  them out did not lower the scores.
- Gender and senior status are inputs because they are in the dataset. Decide whether
  they should stay.
- Factors compare the prediction with the same customer given other customers' values,
  one detail at a time. This works with any model. The effects do not add up to the
  probability and do not show cause.
