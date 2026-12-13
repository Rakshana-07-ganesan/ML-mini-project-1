"""Compare preparation policies on the untouched synthetic test window."""
from __future__ import annotations

import pandas as pd

from src.config import ROOT, load_config
from src.policies import evaluate_scenario
from src.predict import load_model


def simulate_test() -> pd.DataFrame:
    config = load_config()
    artifact = load_model()
    holdout = pd.read_csv(ROOT / "outputs" / "holdout_predictions.csv")
    if holdout.empty:
        raise ValueError("No holdout predictions found; run `python -m src.train` first.")
    start = str(holdout["service_date"].min())
    end = str(holdout["service_date"].max())
    rows = []
    for item in config["items"]:
        group = holdout.loc[holdout["item_id"].eq(item["id"])]
        if group.empty:
            continue
        demands = group["true_demand"].astype(float).tolist()
        residuals = artifact["validation_residuals"].get(item["id"], [])
        for policy, prediction_column in (
            ("baseline", "forecast_baseline"),
            ("model_point", "forecast_selected"),
            ("newsvendor", "forecast_selected"),
        ):
            result = evaluate_scenario(
                group[prediction_column].astype(float).tolist(),
                demands,
                item,
                policy,
                residuals=residuals,
            )
            result.update({
                "item_id": item["id"],
                "horizon_start": start,
                "horizon_end": end,
                "horizon_days": (
                    pd.Timestamp(end) - pd.Timestamp(start)
                ).days + 1,
                "unit_cost_assumption_inr": item["unit_cost"],
                "selling_price_assumption_inr": item["selling_price"],
                "shortage_penalty_assumption_inr": item["shortage_penalty"],
                "salvage_value_assumption_inr": item["salvage_value"],
                "shelf_life_hours_assumption": item["shelf_life_hours"],
                "assumptions": (
                    "One service/item row; unsold quantity is waste at unit cost minus salvage; "
                    "lost-sales cost includes missed contribution plus shortage penalty; "
                    "no carry-over beyond the service/shelf life."
                ),
                "source": "SYNTHETIC holdout; costs are ASSUMPTIONS in INR",
            })
            rows.append(result)
    result_frame = pd.DataFrame(rows)
    baselines = result_frame.loc[result_frame["policy"].eq("baseline")].set_index("item_id")["total_cost_inr"]
    result_frame["savings_vs_baseline_inr"] = result_frame.apply(
        lambda row: float(baselines[row["item_id"]] - row["total_cost_inr"]),
        axis=1,
    )
    output_path = ROOT / "outputs" / "policy_simulation.csv"
    result_frame.to_csv(output_path, index=False)
    return result_frame


if __name__ == "__main__":
    print(simulate_test().to_string(index=False))
