import pandas as pd

from src.censoring import add_training_target, estimate_censored_demand
from src.features import FEATURE_COLUMNS, build_features


def test_sold_out_day_is_censored_and_corrected_above_sales():
    training = pd.DataFrame([
        {"item_id": "idli", "units_sold": 35, "censored": False},
        {"item_id": "idli", "units_sold": 42, "censored": False},
        {"item_id": "idli", "units_sold": 20, "censored": True},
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
