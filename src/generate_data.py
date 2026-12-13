"""Generate labelled synthetic services and derive clean, separate datasets."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.validate import clean_raw, reconcile


def build_data(config: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    seed = int(config["project"]["random_seed"])
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(config["project"]["service_start"])
    dates = pd.date_range(start, periods=int(config["project"]["weeks"]) * 7, freq="D")
    items = config["items"]
    exam_days = {start + pd.Timedelta(days=34), start + pd.Timedelta(days=35),
                 start + pd.Timedelta(days=69), start + pd.Timedelta(days=70)}
    event_days = {start + pd.Timedelta(days=19), start + pd.Timedelta(days=53),
                  start + pd.Timedelta(days=82), start + pd.Timedelta(days=97)}
    rows, truth = [], []
    weather_by_day = {date: rng.choice(["clear", "rain", "cloudy"], p=[.67, .18, .15])
                      for date in dates}
    for day_index, date in enumerate(dates):
        dow = date.day_of_week
        day_type = "weekend" if dow >= 5 else ("friday" if dow == 4 else "weekday")
        weather = weather_by_day[date]
        event = date in event_days
        exam = date in exam_days
        for item_index, item in enumerate(items):
            weekday_factor = [1.04, 1.0, 1.03, .99, 1.08, .93, .78][dow]
            event_factor = 1.35 if event else 1.0
            exam_factor = .72 if exam else 1.0
            rain_factor = (1.12 if item["id"] in {"tea", "idli"} else .92) if weather == "rain" else 1.0
            seasonal_trend = 1.0 + day_index / (len(dates) * 8)
            mean = 32 * float(item.get("popularity", 1)) * weekday_factor * event_factor * exam_factor * rain_factor * seasonal_trend
            demand = max(0, int(round(rng.normal(mean, max(3.0, mean * .19)))))
            # A modest production cap makes genuine stock-outs part of the exercise.
            prepared = max(8, int(round(mean * rng.uniform(.78, 1.13))))
            sold = min(demand, prepared)
            unsold = prepared - sold
            disposal = int(rng.binomial(unsold, .12)) if unsold else 0
            leftover = unsold - disposal
            rows.append({
                "service_date": date.strftime("%Y-%m-%d"),
                "meal_slot": config["project"]["meal_slot"],
                "item_id": item["id"],
                "units_prepared": prepared,
                "units_sold": sold,
                "leftover_units": leftover,
                "other_disposal": disposal,
                "disposal_reason": "quality hold" if disposal else "",
                "price_band": "standard",
                "event_flag": int(event),
                "day_type": day_type,
                "closure_flag": 0,
                "source": "SYNTHETIC",
                "weather": weather,
                "exam_flag": int(exam),
            })
            truth.append({"service_date": date.strftime("%Y-%m-%d"),
                          "item_id": item["id"], "true_demand": demand,
                          "source": "SYNTHETIC evaluation target"})
    raw = pd.DataFrame(rows)
    # Deliberately represent ordinary data-quality problems in a few synthetic rows.
    missing_indices = rng.choice(raw.index, size=6, replace=False)
    raw.loc[missing_indices[:3], "weather"] = np.nan
    raw.loc[missing_indices[3:], "price_band"] = np.nan
    broken_indices = rng.choice(raw.index.difference(missing_indices), size=5, replace=False)
    raw.loc[broken_indices, "leftover_units"] += 1
    return raw, pd.DataFrame(truth), pd.DataFrame({"row_index": broken_indices, "source": "SYNTHETIC"})


def generate(config_path: Path | None = None) -> None:
    config = load_config(config_path)
    raw, truth, _ = build_data(config)
    raw_dir = ROOT / "data" / "raw"
    processed_dir = ROOT / "data" / "processed"
    holdout_dir = ROOT / "data" / "holdout"
    for folder in (raw_dir, processed_dir, holdout_dir):
        folder.mkdir(parents=True, exist_ok=True)
    raw.to_csv(raw_dir / "services_synthetic.csv", index=False)
    truth.to_csv(holdout_dir / "synthetic_truth.csv", index=False)
    template = raw_dir / "spot_counts_template.csv"
    template.write_text(
        "service_date,item_id,units_prepared,units_sold,spot_count,notes\n",
        encoding="utf-8",
    )
    clean, rejected, log = clean_raw(raw)
    clean.to_csv(processed_dir / "services_clean.csv", index=False)
    rejected.to_csv(processed_dir / "rejected_rows.csv", index=False)
    (ROOT / "outputs").mkdir(exist_ok=True)
    reconcile(raw).to_csv(ROOT / "outputs" / "reconciled_ledger.csv", index=False)
    with (processed_dir / "cleaning_log.json").open("w", encoding="utf-8") as handle:
        json.dump(log, handle, indent=2)
    # Evaluation demand remains in a separate file and is never joined into features.


if __name__ == "__main__":
    generate()
