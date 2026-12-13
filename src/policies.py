"""Preparation quantity rules and explicit inventory cost calculations."""
from __future__ import annotations

import math
from typing import Any


def critical_ratio(item: dict[str, Any], shortage_penalty: float | None = None) -> float:
    cu = float(item["selling_price"]) - float(item["unit_cost"])
    cu += float(shortage_penalty if shortage_penalty is not None else item["shortage_penalty"])
    co = float(item["unit_cost"]) - float(item["salvage_value"])
    if cu < 0 or co < 0 or cu + co <= 0:
        raise ValueError(f"Invalid newsvendor costs for {item['id']}.")
    return cu / (cu + co)


def interval_and_quantity(
    forecast: float,
    residuals: list[float],
    item: dict[str, Any],
    shortage_penalty: float | None = None,
) -> dict[str, float | int]:
    import numpy as np

    residual_array = np.asarray(residuals or [0.0], dtype=float)
    lo_residual, hi_residual = np.quantile(residual_array, [0.1, 0.9])
    ratio = critical_ratio(item, shortage_penalty)
    adjustment = float(np.quantile(residual_array, ratio))
    cap = int(item["max_safe_quantity"])
    return {
        "forecast": float(forecast),
        "interval_low": max(0, int(math.floor(forecast + lo_residual))),
        "interval_high": min(cap, max(0, int(math.ceil(forecast + hi_residual)))),
        "newsvendor_quantity": min(cap, max(0, int(math.ceil(forecast + adjustment)))),
        "critical_ratio": ratio,
    }


def cost_outcome(
    quantity: float,
    demand: float,
    unit_cost: float,
    selling_price: float,
    shortage_penalty: float,
    salvage_value: float = 0,
) -> dict[str, float]:
    waste = max(quantity - demand, 0.0)
    lost = max(demand - quantity, 0.0)
    waste_cost = waste * max(unit_cost - salvage_value, 0.0)
    lost_cost = lost * max(selling_price - unit_cost + shortage_penalty, 0.0)
    return {
        "waste_units": waste,
        "waste_cost": waste_cost,
        "lost_units": lost,
        "lost_sales_cost": lost_cost,
        "total_cost": waste_cost + lost_cost,
        "stockout": float(lost > 0),
    }


def evaluate_scenario(
    predictions: list[float],
    demands: list[float],
    item: dict[str, Any],
    quantity_policy: str,
    residuals: list[float] | None = None,
    shortage_penalty: float | None = None,
    unit_cost: float | None = None,
) -> dict[str, float | str]:
    penalty = float(shortage_penalty if shortage_penalty is not None else item["shortage_penalty"])
    cost = float(unit_cost if unit_cost is not None else item["unit_cost"])
    quantities = []
    for prediction in predictions:
        if quantity_policy == "baseline":
            quantity = math.ceil(prediction)
        elif quantity_policy == "model_point":
            quantity = math.ceil(prediction)
        elif quantity_policy == "newsvendor":
            quantity = int(interval_and_quantity(
                prediction, residuals or [], {**item, "unit_cost": cost},
                penalty,
            )["newsvendor_quantity"])
        else:
            raise ValueError(f"Unknown quantity policy: {quantity_policy}")
        quantities.append(min(int(item["max_safe_quantity"]), max(0, quantity)))
    outcomes = [
        cost_outcome(q, d, cost, float(item["selling_price"]), penalty,
                     float(item["salvage_value"]))
        for q, d in zip(quantities, demands)
    ]
    n = max(1, len(outcomes))
    return {
        "policy": quantity_policy,
        "service_item_rows": len(outcomes),
        "waste_units": sum(row["waste_units"] for row in outcomes),
        "waste_cost_inr": sum(row["waste_cost"] for row in outcomes),
        "lost_units": sum(row["lost_units"] for row in outcomes),
        "lost_sales_cost_inr": sum(row["lost_sales_cost"] for row in outcomes),
        "total_cost_inr": sum(row["total_cost"] for row in outcomes),
        "stockout_rate": sum(row["stockout"] for row in outcomes) / n,
    }
