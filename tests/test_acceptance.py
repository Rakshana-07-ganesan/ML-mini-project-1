import pandas as pd

from src.config import ROOT, load_config
from src.predict import predict_next
from src.validate import apply_closure_corrections, validate_schema


def test_at02_cancelled_event_recalculates_model_advice():
    history = pd.read_csv(ROOT / "data" / "processed" / "services_clean.csv")
    before = predict_next(history, "2025-04-28", event=1)
    after = predict_next(history, "2025-04-28", event=0)
    assert (before["forecast"] != after["forecast"]).any()
    assert (before["recommended_quantity"] != after["recommended_quantity"]).any()


def test_at03_shortage_penalty_changes_quantity_and_expected_cost():
    history = pd.read_csv(ROOT / "data" / "processed" / "services_clean.csv")
    usual = predict_next(history, "2025-04-28", event=0, shortage_penalty=1)
    higher = predict_next(history, "2025-04-28", event=0, shortage_penalty=40)
    assert (higher["recommended_quantity"] != usual["recommended_quantity"]).any()
    assert (higher["expected_cost_inr"] != usual["expected_cost_inr"]).any()


def test_closure_correction_is_applied_to_copy_for_retraining():
    history = pd.DataFrame([{
        "service_date": "2025-01-06", "item_id": "idli", "closure_flag": 0,
    }])
    correction = pd.DataFrame([{
        "service_date": "2025-01-06", "item_id": "idli", "closure_flag": 1,
    }])
    changed = apply_closure_corrections(history, correction)
    assert changed.loc[0, "closure_flag"] == 1
    assert history.loc[0, "closure_flag"] == 0


def test_upload_schema_rejects_missing_required_columns():
    errors = validate_schema(pd.DataFrame([{"service_date": "2025-01-01"}]))
    assert errors
    assert errors[0].startswith("Missing required columns:")


def test_next_service_advice_respects_each_configured_safety_cap():
    history = pd.read_csv(ROOT / "data" / "processed" / "services_clean.csv")
    advice = predict_next(history, "2025-04-28")
    caps = {item["id"]: int(item["max_safe_quantity"]) for item in load_config()["items"]}
    assert (advice["recommended_quantity"] >= 0).all()
    assert all(row.recommended_quantity <= caps[row.item_id] for row in advice.itertuples())


def test_actual_test_interval_coverage_is_saved():
    coverage = pd.read_csv(ROOT / "outputs" / "interval_coverage.csv")
    predictions = pd.read_csv(ROOT / "outputs" / "holdout_predictions.csv")
    overall = coverage.loc[coverage["scope"].eq("overall"), "actual_coverage"].iloc[0]
    assert 0 <= overall <= 1
    assert overall == predictions["interval_covered"].mean()
