# Customer churn predictor

A Streamlit app that takes a customer's details and shows the predicted churn
probability and the main factors behind it.

**The model in `model/` is a placeholder**: a logistic regression that shows the app
working until the model comparison picks a winner.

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

## Swap in the final model

Replace three files in `model/`. The app code should not need to change.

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

- The placeholder ignores monthly and total charges. A bill is almost fixed by the
  services, so the linear model wrongly suggested that higher bills lower churn. Leaving
  them out did not change ROC AUC (0.839) or PR AUC (0.63) on the test split.
- Gender and senior status are inputs because they are in the dataset. Decide whether
  they belong in the final model.
- Factors compare the prediction with the same customer given other customers' values,
  one detail at a time. This works with any model. The effects do not add up to the
  probability and do not show cause.
