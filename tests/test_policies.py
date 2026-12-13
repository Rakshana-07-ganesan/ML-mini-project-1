from src.policies import interval_and_quantity


def test_shortage_penalty_increases_news_vendor_target_and_obeys_cap():
    item = {
        "id": "test_item", "unit_cost": 10, "selling_price": 30,
        "shortage_penalty": 2, "salvage_value": 0, "max_safe_quantity": 100,
    }
    residuals = [-10, -5, 0, 5, 10, 15, 20]
    usual = interval_and_quantity(30, residuals, item)
    higher_penalty = interval_and_quantity(30, residuals, item, shortage_penalty=30)
    assert higher_penalty["newsvendor_quantity"] >= usual["newsvendor_quantity"]
    assert higher_penalty["newsvendor_quantity"] <= item["max_safe_quantity"]


def test_negative_forecast_never_recommends_negative_quantity():
    item = {
        "id": "small", "unit_cost": 5, "selling_price": 10,
        "shortage_penalty": 2, "salvage_value": 0, "max_safe_quantity": 8,
    }
    result = interval_and_quantity(-50, [-2, 0, 3], item)
    assert result["newsvendor_quantity"] == 0
    assert result["interval_low"] == 0
    assert result["interval_high"] <= item["max_safe_quantity"]
