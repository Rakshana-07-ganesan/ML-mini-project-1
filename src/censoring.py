"""Training-only estimation for sales censored by stock-outs."""
from __future__ import annotations

import pandas as pd


def estimate_censored_demand(
    item_id: str,
    sold: float,
    references: pd.DataFrame,
) -> float:
    """Estimate demand from comparable, uncensored training sales only."""
    peers = references.loc[
        references["item_id"].eq(item_id)
        & ~references["censored"].astype(bool)
        & references["units_sold"].ge(sold),
        "units_sold",
    ]
    return float(peers.mean()) if not peers.empty else float(sold)


def add_training_target(training: pd.DataFrame) -> pd.DataFrame:
    """Add corrected target without consulting validation/test or truth files."""
    result = training.copy()
    result["demand_target_uncorrected"] = result["units_sold"].astype(float)
    result["demand_target"] = result["units_sold"].astype(float)
    for index, row in result.loc[result["censored"]].iterrows():
        references = result.loc[~result["censored"]]
        result.at[index, "demand_target"] = estimate_censored_demand(
            str(row["item_id"]), float(row["units_sold"]), references
        )
    return result
