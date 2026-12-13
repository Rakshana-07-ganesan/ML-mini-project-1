"""Leakage-safe historical and next-service feature construction."""
from __future__ import annotations

import pandas as pd

FEATURE_COLUMNS = [
    "item_code", "weekday", "is_weekend", "is_friday", "event_flag",
    "exam_flag", "is_rain", "is_cloudy", "lag_1", "lag_7", "rolling_mean_4",
]


def _calendar(date: pd.Timestamp, item_index: int, event: int, exam: int,
              weather: str) -> dict[str, float]:
    weekday = date.day_of_week
    return {
        "item_code": float(item_index),
        "weekday": float(weekday),
        "is_weekend": float(weekday >= 5),
        "is_friday": float(weekday == 4),
        "event_flag": float(event),
        "exam_flag": float(exam),
        "is_rain": float(weather == "rain"),
        "is_cloudy": float(weather == "cloudy"),
    }


def build_features(frame: pd.DataFrame, item_ids: list[str]) -> pd.DataFrame:
    """Use only the previous services' observed sales for lag features."""
    data = frame.copy()
    data["service_date"] = pd.to_datetime(data["service_date"])
    data = data.sort_values(["item_id", "service_date"]).reset_index()
    data["item_code"] = data["item_id"].map({item: i for i, item in enumerate(item_ids)}).astype(float)
    weekdays = data["service_date"].dt.day_of_week
    data["weekday"] = weekdays.astype(float)
    data["is_weekend"] = (weekdays >= 5).astype(float)
    data["is_friday"] = (weekdays == 4).astype(float)
    data["event_flag"] = pd.to_numeric(data["event_flag"], errors="coerce").fillna(0).astype(float)
    exam_values = data["exam_flag"] if "exam_flag" in data else pd.Series(0, index=data.index)
    data["exam_flag"] = pd.to_numeric(exam_values, errors="coerce")
    data["exam_flag"] = data["exam_flag"].fillna(0).astype(float)
    data["is_rain"] = data["weather"].fillna("").eq("rain").astype(float)
    data["is_cloudy"] = data["weather"].fillna("").eq("cloudy").astype(float)
    grouped = data.groupby("item_id", sort=False)["units_sold"]
    data["lag_1"] = grouped.shift(1)
    data["lag_7"] = grouped.shift(7)
    data["rolling_mean_4"] = grouped.transform(
        lambda values: values.shift(1).rolling(4, min_periods=1).mean()
    )
    data[["lag_1", "lag_7", "rolling_mean_4"]] = data[
        ["lag_1", "lag_7", "rolling_mean_4"]
    ].fillna(0.0)
    return data.set_index("index")[FEATURE_COLUMNS].sort_index()


def future_features(
    history: pd.DataFrame,
    item_ids: list[str],
    item_id: str,
    service_date: str | pd.Timestamp,
    event: int,
    exam: int,
    weather: str,
    day_type: str | None = None,
) -> pd.DataFrame:
    """Build one prediction row from closed services strictly before the date."""
    date = pd.Timestamp(service_date)
    if item_id not in item_ids:
        raise ValueError(f"Unknown item id: {item_id}")
    prior = history.loc[
        history["item_id"].eq(item_id)
        & (pd.to_datetime(history["service_date"]) < date)
        & ~history["closure_flag"].astype(bool)
    ].copy()
    prior = prior.sort_values("service_date")
    sales = pd.to_numeric(prior["units_sold"], errors="coerce").dropna()
    last_sales = sales.tail(4)
    lag7 = float(sales.iloc[-7]) if len(sales) >= 7 else float(sales.mean()) if len(sales) else 0.0
    values = _calendar(date, item_ids.index(item_id), event, exam, weather)
    if day_type not in (None, "weekday", "friday", "weekend"):
        raise ValueError("day_type must be weekday, friday, or weekend.")
    if day_type is not None:
        values["is_weekend"] = float(day_type == "weekend")
        values["is_friday"] = float(day_type == "friday")
    values.update({
        "lag_1": float(sales.iloc[-1]) if len(sales) else 0.0,
        "lag_7": lag7,
        "rolling_mean_4": float(last_sales.mean()) if len(last_sales) else 0.0,
    })
    return pd.DataFrame([values], columns=FEATURE_COLUMNS)
