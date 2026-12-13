# Requirement traceability

All numerical evidence below is generated from the committed SYNTHETIC dataset.

| Requirement | Implementation | Test | Evidence |
|---|---|---|---|
| FR-01 Reconciliation and disposal reason | `src/validate.py`, `src/generate_data.py`, Data ledger page in `app.py` | `test_reconciliation_and_disposal_reason_validation` | `outputs/reconciled_ledger.csv`; `data/processed/cleaning_log.json` |
| FR-02 Baseline and two candidates, chronological selection, metrics | `src/train.py`, `src/features.py` | `test_baseline_uses_only_pre_service_same_weekday_rows`, `test_features_do_not_use_current_service_sales` | `outputs/results_table.csv`; `models/model_metadata.json` |
| FR-03 Stock-out censoring and newsvendor | `src/censoring.py`, `src/policies.py`, `src/train.py` | `test_sold_out_day_is_censored_and_corrected_above_sales`, `test_shortage_penalty_increases_news_vendor_target_and_obeys_cap` | `outputs/censoring_comparison.csv`; holdout predictions |
| FR-04 Three-policy test simulation | `src/simulate.py`, `src/policies.py`, Scenario Simulator page | Policy bounds and acceptance tests | `outputs/policy_simulation.csv`, dates/cost assumptions per row |
| FR-05 Intervals and manager overrides | `src/policies.py`, Dashboard page in `app.py` | `test_actual_test_interval_coverage_is_saved`; UI page smoke test | `outputs/interval_coverage.csv`; downloadable `outputs/manager_overrides.csv` after a manager saves a change |
| NFR-01 Safety cap and no carry-over | `src/policies.py`, `config.yaml`, Scenario Simulator | `test_next_service_advice_respects_each_configured_safety_cap`, `test_negative_forecast_never_recommends_negative_quantity` | Configured cap in recommendations; policy simulation says no carry-over |
| NFR-02 Cost assumptions and horizon | `src/simulate.py`, `app.py`, `src/reports.py` | `test_at03_shortage_penalty_changes_quantity_and_expected_cost` | `outputs/policy_simulation.csv`, cost assumptions on every row |
| NFR-03 Correct closure days and exclude on retraining | `src/validate.py`, `src/train.py`, Data ledger page in `app.py` | `test_closure_correction_is_applied_to_copy_for_retraining` | `data/processed/closure_corrections.csv` is created only after manager action; retraining filters corrected closures |
| AT-01 Sold-out day is censored, estimate above sales | `src/validate.py`, `src/censoring.py` | `test_sold_out_day_is_censored_and_corrected_above_sales` | `outputs/censoring_comparison.csv` |
| AT-02 Event cancellation recalculates advice | `src/features.py`, `src/predict.py`, Dashboard event comparison | `test_at02_cancelled_event_recalculates_model_advice` | Dashboard shows forecasts/quantities for current and flipped event flags |
| AT-03 Shortage penalty changes quantity and expected cost | `src/policies.py`, Dashboard/Scenario Simulator | `test_at03_shortage_penalty_changes_quantity_and_expected_cost` | Scenario controls recompute advice and costs |
| Data schema and invalid upload | `src/validate.py`, Holdout upload page | `test_missing_exam_flag_lists_column_and_stops_cleanly`, `test_unknown_item_id_shows_clear_error_without_traceback`, `test_bad_unit_values_show_clear_error_without_traceback`, `test_bad_flags_show_clear_error_without_traceback`, `test_bad_reconciliation_shows_row_error_without_traceback` | Clear message is shown for missing/invalid fields; page provides `Download sample holdout CSV` |
| Synthetic source separation | `src/generate_data.py`, `src/features.py`, `src/train.py` | `test_generator_creates_truth_separate_and_broken_rows`, `test_features_do_not_use_current_service_sales` | `data/holdout/synthetic_truth.csv` is separate from model features |
| Three labelled EDA charts | `src/eda.py`, EDA page in `app.py` | App pages smoke-tested using Streamlit AppTest | `outputs/eda_*.png`; titles identify SYNTHETIC data |
| Report and viva material | `src/reports.py`, `docs/` | Report generation command | `docs/SRS.pdf`, `docs/final_report.pdf`, `docs/viva_notes.md` |

The test log is regenerated from actual pytest test-call outcomes at
`outputs/test_log.txt`.
