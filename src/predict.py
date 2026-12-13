"""Load the committed model and make manager-facing next-service advice."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import ROOT
from src.features import future_features
from src.policies import cost_outcome, interval_and_quantity
from src.train import baseline_forecasts


def load_model(path: Path | None = None) -> dict[str, Any]:
    model_path = path or ROOT / "models" / "canteen_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError("Saved model is missing. Run `python -m src.train` first.")
    return joblib.load(model_path)


def predict_next(
    history: pd.DataFrame,
    service_date: str,
    event: int = 0,
    exam: int = 0,
    weather: str = "clear",
    model_artifact: dict[str, Any] | None = None,
    shortage_penalty: float | None = None,
    unit_cost: float | None = None,
    day_type_override: str | None = None,
) -> pd.DataFrame:
    artifact = model_artifact or load_model()
    config = artifact["config"]
    item_ids = artifact["item_ids"]
    output = []
    date = pd.Timestamp(service_date)
    day_type = day_type_override or (
        "weekend" if date.day_of_week >= 5 else ("friday" if date.day_of_week == 4 else "weekday")
    )
    for item in config["items"]:
        item_id = item["id"]
        if artifact["selected_model"] == "baseline":
            prior = history.loc[
                history["item_id"].eq(item_id)
                & (pd.to_datetime(history["service_date"]) < date)
                & (pd.to_datetime(history["service_date"]).dt.day_of_week == date.day_of_week)
                & history["meal_slot"].eq(config["project"]["meal_slot"])
                & ~history["closure_flag"].astype(bool)
            ].sort_values("service_date").tail(4)
            prediction = float(prior["units_sold"].mean()) if not prior.empty else 0.0
        else:
            row = future_features(
                history, item_ids, item_id, date, event, exam, weather, day_type
            )
            prediction = float(artifact["model"].predict(row[artifact["feature_columns"]])[0])
        item_cost = {**item}
        if unit_cost is not None:
            item_cost["unit_cost"] = float(unit_cost)
        details = interval_and_quantity(
            prediction, artifact["validation_residuals"].get(item_id, []),
            item_cost, shortage_penalty,
        )
        penalty = float(shortage_penalty if shortage_penalty is not None else item["shortage_penalty"])
        cost = float(unit_cost if unit_cost is not None else item["unit_cost"])
        residuals = artifact["validation_residuals"].get(item_id, [0.0]) or [0.0]
        q = int(details["newsvendor_quantity"])
        simulated_costs = [
            cost_outcome(q, max(0, prediction + float(residual)), cost,
                         float(item["selling_price"]), penalty,
                         float(item["salvage_value"]))["total_cost"]
            for residual in residuals
        ]
        output.append({
            "item_id": item_id,
            "item": item["label"],
            "service_date": date.strftime("%Y-%m-%d"),
            "day_type": day_type,
            "forecast": max(0.0, prediction),
            "interval_low": details["interval_low"],
            "interval_high": details["interval_high"],
            "recommended_quantity": details["newsvendor_quantity"],
            "expected_cost_inr": float(np.mean(simulated_costs)),
            "critical_ratio": details["critical_ratio"],
            "max_safe_quantity": int(item["max_safe_quantity"]),
            "shelf_life_hours": int(item["shelf_life_hours"]),
        })
    return pd.DataFrame(output)
