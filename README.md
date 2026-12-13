# Smart Canteen Food Waste Planner

An educational, decision-support project that forecasts next-service demand for
menu items and suggests preparation quantities. All bundled historical records
are **SYNTHETIC**; they are not observed canteen sales. The app does not make
food-safety decisions.

## Setup and run

Use Python 3.11. From the project root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m src.generate_data
python -m src.train
streamlit run app.py
```

The generated project artifacts are committed so the app is usable without
retraining. Re-run generation and training after changing `config.yaml`.

## Test

```powershell
pytest -q
```

Acceptance-test output is also saved to `outputs/test_log.txt` when the test
suite is run using the repository's configured pytest hook.

## Retrain

Edit item assumptions and project settings in `config.yaml`, then run:

```powershell
python -m src.generate_data
python -m src.eda
python -m src.train
python -m src.simulate
python -m src.reports
```

Never put observed customer data into the synthetic training set. The optional
`data/raw/spot_counts_template.csv` is blank; keep any real data authorized,
minimal, and separate.

## Deploy

For Streamlit Community Cloud, push this repository to a GitHub repository you
control, sign in at Streamlit Community Cloud, create an app from that
repository, select branch `main`, set main file to `app.py`, and choose Python
3.11 in advanced settings. GitHub publishing and account actions require the
repository owner to sign in and complete them.

The publishing steps are: (1) sign in to GitHub and create an empty repository;
(2) configure that repository as this local repo's `origin` and push branch
`main`; (3) sign in to Streamlit Community Cloud; (4) click **Create app**,
choose the repository and `main` branch, enter `app.py` as the main file, set
Python 3.11 in advanced settings, and click **Deploy**. Do not upload secrets;
this app does not require any.

## Outputs and limits

The app and `outputs/` contain model scores, holdout scenarios, a reconciliation
ledger, and generated reports. Forecasts and costs are estimates from synthetic
data and explicit INR assumptions, not operational guarantees. A manager must
review all recommendations and safety limits.
