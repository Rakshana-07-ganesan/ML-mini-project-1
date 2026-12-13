"""Schema, row-quality, and stock reconciliation checks."""
from __future__ import annotations

import pandas as pd

REQUIRED_COLUMNS = [
    "service_date", "meal_slot", "item_id", "units_prepared", "units_sold",
    "leftover_units", "other_disposal", "disposal_reason", "price_band",
    "event_flag", "day_type", "closure_flag", "source", "weather",
]
NUMERIC_COLUMNS = ["units_prepared", "units_sold", "leftover_units", "other_disposal"]


def validate_schema(frame: pd.DataFrame) -> list[str]:
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        return [f"Missing required columns: {', '.join(missing)}"]
    errors = []
    for column in NUMERIC_COLUMNS:
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any():
            errors.append(f"{column} contains missing or non-numeric values.")
        if (values.dropna() < 0).any():
            errors.append(f"{column} contains negative values.")
    return errors


def reconcile(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with explicit row-level quality and reconciliation flags."""
    data = frame.copy()
    errors = validate_schema(data)
    if errors:
        raise ValueError(" ".join(errors))
    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data["reconciliation_difference"] = (
        data["units_prepared"] - data["units_sold"] - data["leftover_units"]
        - data["other_disposal"]
    )
    data["has_disposal_reason"] = (
        data["other_disposal"].eq(0)
        | data["disposal_reason"].fillna("").astype(str).str.strip().ne("")
    )
    data["quality_ok"] = (
        data[NUMERIC_COLUMNS].notna().all(axis=1)
        & data["reconciliation_difference"].eq(0)
        & data["has_disposal_reason"]
        & pd.to_datetime(data["service_date"], errors="coerce").notna()
    )
    data["censored"] = (
        data["leftover_units"].eq(0)
        & data["units_sold"].ge(data["units_prepared"] - data["other_disposal"])
    )
    data["quality_issue"] = ""
    data.loc[~data["has_disposal_reason"], "quality_issue"] = "disposal missing reason"
    data.loc[data["reconciliation_difference"].ne(0), "quality_issue"] = "stock does not reconcile"
    data.loc[data[NUMERIC_COLUMNS].isna().any(axis=1), "quality_issue"] = "missing/invalid count"
    data.loc[pd.to_datetime(data["service_date"], errors="coerce").isna(), "quality_issue"] = "invalid service date"
    return data


def clean_raw(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Keep source rows immutable; return usable data, rejected rows and a log."""
    ledger = reconcile(frame)
    clean = ledger.loc[ledger["quality_ok"]].copy()
    rejected = ledger.loc[~ledger["quality_ok"]].copy()
    log = {
        "input_rows": int(len(frame)),
        "accepted_rows": int(len(clean)),
        "rejected_rows": int(len(rejected)),
        "missing_values_in_accepted_rows": int(clean.isna().sum().sum()),
        "reconciliation_failures": int(ledger["reconciliation_difference"].ne(0).sum()),
        "missing_disposal_reasons": int((~ledger["has_disposal_reason"]).sum()),
    }
    clean["service_date"] = pd.to_datetime(clean["service_date"]).dt.strftime("%Y-%m-%d")
    return clean, rejected, log
