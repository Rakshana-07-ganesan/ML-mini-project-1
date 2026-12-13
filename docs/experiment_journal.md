# Experiment journal

## Initial reproducible run

- Dataset: 16 weeks, 6 configured menu items, one lunch slot; seed `2026`.
- Synthetic period: 2025-01-06 through 2025-04-27.
- Configured values: item-specific unit cost, selling price, shortage penalty,
  salvage value, shelf life, safe quantity cap, and popularity in
  `config.yaml`. Price/cost/safety values are labelled **ASSUMPTION** in INR.
- Reconciliation: 672 generated service-item rows; 667 accepted and 5 rejected
  due to deliberate reconciliation breaks. Six optional descriptive values
  are missing: weather (3) and price band (3).
- Censoring: 381 cleaned rows are marked censored. A correction uses same-item,
  uncensored training sales at or above the observed sold count; if none exist,
  the observed sales value is retained.
- Features: calendar, event, exam, weather, item code, lag-one, lag-seven, and
  prior rolling mean of four services. Features are shifted; same-service
  sales, leftovers, and synthetic truth are excluded.
- Split: train before validation 2025-03-31 to 2025-04-13; test
  2025-04-14 to 2025-04-27. Candidate selection used validation MAE only.
- Models: RandomForestRegressor (120 trees, min leaf 3), HistGradientBoosting
  (100 iterations, learning rate 0.06), and last-four same-weekday baseline.
- Observed validation MAE: random forest 6.56; histogram gradient boosting
  6.72; baseline 7.60 units. The random forest was saved.
- Test result: random forest MAE 6.42, RMSE 8.19, WAPE 0.166, bias -2.22
  units. Baseline test MAE 6.55 and histogram gradient boosting test MAE 6.73.
  Test values were not used for model selection.
- Nominal 80% residual interval actual coverage: 75.6% over 82 synthetic test
  item-services; this is imperfect calibration and should not be presented as
  a guarantee.
- On the same 14-day synthetic test period, aggregate assumption-based costs
  were INR 17,214 baseline, INR 16,016 model point, and INR 13,071 newsvendor.
  The newsvendor vs baseline difference is INR 4,143 for those dates only,
  with configured INR assumptions and no carry-over. It is not observed
  operational savings.
- Censored-only demand comparison: uncorrected sales MAE 6.02, training-only
  correction MAE 5.07 against separate synthetic truth, among 46 censored test
  item-services. Results are from the fixed-seed generator.
- Acceptance suite: see `outputs/test_log.txt`; test status and names are
  written from pytest outcomes.
- Final pins: pandas 3.1.2, NumPy 2.4.6, scikit-learn 1.9.1, Streamlit
  1.68.0, Plotly 7.2.0, matplotlib 3.11.2, PyYAML 6.0.4, joblib 1.6.0,
  pytest 9.2.0, and ReportLab 5.1.3. All ten pins resolved to binary wheels
  for Windows CPython 3.11 in pip's target-version dry run.
- A new isolated environment using the available Python 3.14.4 installed the
  pinned requirements from scratch; all 13 pytest tests passed, and the app
  and committed model loaded. This is not a runtime test on Python 3.11.
- GitHub publishing was not possible in this workspace: no `origin` remote is
  configured and no GitHub account action was available. See README for the
  exact steps the repository owner must complete.

## Changes and decisions

1. Kept raw service CSV immutable; cleaning outputs and the rejected-row log
   are separate.
2. Kept synthetic truth in a separate holdout file; the feature builder only
   selects declared lag/context features.
3. Selected on validation MAE. Random forest beat both other candidates, so it
   is the saved model.
4. Used empirical validation residual quantiles for recommendation adjustment
   and intervals. Small-sample quantiles and context drift limit confidence.
5. Treated shelf life as a no-carry-over handling constraint. No expiry timing
   distribution exists, so changing shelf-life hours does not invent an
   additional cost effect.
6. This workspace has Python 3.14.4, not Python 3.11. The pinned project
   dependencies installed and tests ran in isolated Python 3.14 environments.
   The pip target-version check confirmed Python 3.11 wheels, but a true
   Python 3.11 runtime clean install could not be run here.

## To reproduce

```powershell
python -m src.generate_data
python -m src.eda
python -m src.train
python -m src.simulate
python -m pytest -q
python -m src.reports
```
