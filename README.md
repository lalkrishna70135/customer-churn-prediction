# Customer churn predictor

Which customers are about to leave, and why? This project takes a telecom company's
customer records from raw data to a deployed web app that estimates how likely one
customer is to leave (churn) and shows the main factors behind the estimate.

**[Try the live app](https://customer-churn-prediction-5xgtjxcwkwhzdyddqteqs4.streamlit.app/)**

![The app: customer details at the top, then a churn probability and a bar chart of the main factors](docs/app.png)

Built with Python, pandas, scikit-learn and Streamlit. The data is IBM's public sample
about a fictional company, so this is a demonstration, not a tool for decisions about
real customers.

## Results

The final model is a logistic regression. On 1,409 customers held out from training:

| Measure | Model | For comparison |
|---|---|---|
| ROC AUC | 0.848 | 0.5 for guessing |
| PR AUC | 0.663 | 0.265 for guessing |
| Brier score (lower is better) | 0.135 | 0.195 for always predicting the average |

Flagging every customer with a predicted probability of 30% or more would pick out 38%
of customers and catch 77% of those who left. 54% of the flagged customers did leave,
against 27% of all customers.

What the data shows:

- **Contract matters most.** 43% of month-to-month customers left, against 3% on
  two-year contracts.
- **The first months are the riskiest.** 53% left among customers in their first six
  months, against 10% after four years.
- **Protection add-ons go with staying.** Among internet customers, 42% left without
  online security, against 15% with it.

These are patterns, not proof of cause.

## How it was built

| Step | What was done | Where |
|---|---|---|
| 1. Explore | Checked data quality and found which customers leave most | [`notebooks/eda.ipynb`](notebooks/eda.ipynb) |
| 2. Engineer features | Turned those findings into model inputs, inside the model pipeline to avoid data leakage | [`churn_features.py`](churn_features.py) |
| 3. Compare models | Cross-validated logistic regression, random forest and gradient boosting against a baseline | [`compare_models.py`](compare_models.py), [`reports/`](reports) |
| 4. Train and test | Fitted the chosen model and scored it on the held-out customers | [`train_final.py`](train_final.py), [`model/`](model) |
| 5. Deploy | Built the prediction app, hosted on Streamlit Community Cloud | [`streamlit_app.py`](streamlit_app.py) |

`churn_core.py` holds what the steps share: the input columns, data loading and the
method behind the factor chart. `tests/` covers the features, the comparison and the app.

## Run it

Use Python 3.13.

```
git clone https://github.com/lalkrishna70135/customer-churn-prediction.git
cd customer-churn-prediction
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The trained model is included, so the app works straight away. Other things to run:

| To | Run |
|---|---|
| Run the tests | `pip install -r requirements-dev.txt`, then `python -m pytest` |
| Open the notebook | `pip install -r requirements-notebook.txt`, then `jupyter lab notebooks/eda.ipynb` |
| Repeat the model comparison | `python compare_models.py` |
| Retrain the final model (overwrites `model/`) | `python train_final.py` |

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
An early prototype model was scored on the same rows, so they were not completely unseen
by the project.

## Limits

- The data is one snapshot with no dates, so the model has not been tested on later
  customers.
- The model ignores monthly and total charges. A bill is almost fixed by the services,
  so a linear model wrongly suggested that higher bills lower churn. Leaving them out
  did not lower the scores.
- Gender and senior status are inputs because they are in the dataset. Before any real
  use, decide whether they should be.
- Each bar in the app's factor chart compares the prediction with the same customer given
  other customers' values, one detail at a time. The bars do not add up to the
  probability and do not show cause.

## Deploy your own copy

The live app redeploys from the `main` branch. To host your own copy on Streamlit
Community Cloud:

1. Fork this repository.
2. Sign in at https://share.streamlit.io and connect GitHub.
3. Click **Create app**, then **Yup, I have an app.**
4. Choose the repository and branch, and set the file path to `streamlit_app.py`.
5. Open **Advanced settings** and set **Python version** to **3.13**. The pinned packages
   were tested on 3.13. No secrets are needed.
6. Deploy, then check that the page shows a probability and a factor chart.

Streamlit's docs cover
[deploying](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) and
[who can see the app](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app).

## Swap in another model

`train_final.py` writes these three files in `model/`. The app code should not need to change.

- `model.joblib`: a fitted scikit-learn pipeline with `predict_proba`, where class 1 is
  churn. It takes raw columns and does its own encoding and scaling. If it uses custom
  classes, add the module that defines them to this folder.
- `background.csv`: about 300 training rows with the same input columns.
- `metadata.json`: same keys as now. `inputs` lists the raw columns the model takes, and
  the app asks for only those. Set `is_placeholder` to `true` to show a
  warning banner while you try out a temporary model.

Column names and values are defined in `churn_core.py` (`SeniorCitizen` is "Yes"/"No").
Save the model with the scikit-learn version pinned in `requirements.txt`. Only load
`.joblib` files you trust, because loading one can run code.

## Data

`data/telco_churn.csv` is IBM's Telco Customer Churn sample (7,043 customers of a
fictional company), from
[IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d),
a repository under the Apache 2.0 licence.
