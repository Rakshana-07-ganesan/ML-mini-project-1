import pandas as pd

from src.generate_data import build_data
from src.validate import clean_raw, reconcile, validate_schema
from src.config import load_config


def test_reconciliation_and_disposal_reason_validation():
    frame = pd.DataFrame([{
        "service_date": "2025-01-06", "meal_slot": "lunch", "item_id": "idli",
        "units_prepared": 10, "units_sold": 7, "leftover_units": 2,
        "other_disposal": 1, "disposal_reason": "", "price_band": "standard",
        "event_flag": 0, "exam_flag": 0, "day_type": "weekday", "closure_flag": 0,
        "source": "SYNTHETIC", "weather": "clear",
    }])
    checked = reconcile(frame)
    assert not checked.loc[0, "quality_ok"]
    assert checked.loc[0, "quality_issue"] == "disposal missing reason"


def test_generator_creates_truth_separate_and_broken_rows():
    raw, truth, _ = build_data(load_config())
    clean, rejected, log = clean_raw(raw)
    assert len(raw) == 16 * 7 * 6
    assert len(truth) == len(raw)
    assert "true_demand" not in raw.columns
    assert len(rejected) >= 5
    assert len(clean) + len(rejected) == len(raw)
    assert log["reconciliation_failures"] >= 5
    assert validate_schema(raw) == []
