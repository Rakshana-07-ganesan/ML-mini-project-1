import pandas as pd

from src.censoring import add_training_target, estimate_censored_demand
from src.features import FEATURE_COLUMNS, build_features
from src.train import baseline_forecasts
from src.validate import reconcile


def test_sold_out_day_is_censored_and_corrected_above_sales():
    sold_out_row = pd.DataFrame([{
        "service_date": "2025-01-06", "meal_slot": "lunch", "item_id": "idli",
        "units_prepared": 20, "units_sold": 20, "leftover_units": 0,
        "other_disposal": 0, "disposal_reason": "", "price_band": "standard",
        "event_flag": 0, "exam_flag": 0, "day_type": "weekday", "closure_flag": 0,
        "source": "SYNTHETIC", "weather": "clear",
    }])
    checked = reconcile(sold_out_row)
    assert checked.loc[0, "censored"]
    training = pd.DataFrame([
        {"item_id": "idli", "units_sold": 35, "censored": False},
        {"item_id": "idli", "units_sold": 42, "censored": False},
        {"item_id": "idli", "units_sold": 20, "censored": bool(checked.loc[0, "censored"])},
    ])
    corrected = add_training_target(training)
    assert corrected.loc[2, "demand_target_uncorrected"] == 20
    assert corrected.loc[2, "demand_target"] > corrected.loc[2, "demand_target_uncorrected"]
    assert estimate_censored_demand("tea", 20, training) == 20


def test_features_do_not_use_current_service_sales():
    history = pd.DataFrame([
        {
            "service_date": date, "item_id": "idli", "units_sold": sales,
            "event_flag": 0, "weather": "clear", "exam_flag": 0,
        }
        for date, sales in [
            ("2025-01-06", 11), ("2025-01-07", 13), ("2025-01-08", 12),
        ]
    ])
    history["closure_flag"] = 0
    before = build_features(history, ["idli"])
    changed = history.copy()
    changed.loc[2, "units_sold"] = 999
    after = build_features(changed, ["idli"])
    assert list(before.columns) == FEATURE_COLUMNS
    assert before.loc[2].equals(after.loc[2])


def test_baseline_uses_only_pre_service_same_weekday_rows():
    history = pd.DataFrame([
        {"service_date": "2025-01-06", "item_id": "idli", "meal_slot": "lunch",
         "units_sold": 10, "closure_flag": 0},
        {"service_date": "2025-01-13", "item_id": "idli", "meal_slot": "lunch",
         "units_sold": 20, "closure_flag": 0},
    ])
    to_score = pd.DataFrame([
        {"service_date": "2025-01-20", "item_id": "idli", "meal_slot": "lunch",
         "units_sold": 999, "closure_flag": 0},
        {"service_date": "2025-01-27", "item_id": "idli", "meal_slot": "lunch",
         "units_sold": 800, "closure_flag": 0},
    ])
    predictions = baseline_forecasts(to_score, history)
    assert predictions.loc[0] == 15
