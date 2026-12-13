"""Exploratory summaries and labelled figures for the synthetic sample."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import ROOT


def create_eda_outputs() -> dict:
    data = pd.read_csv(ROOT / "data" / "processed" / "services_clean.csv")
    output = ROOT / "outputs"
    output.mkdir(exist_ok=True)
    stats = {
        "label": "SYNTHETIC",
        "accepted_rows": int(len(data)),
        "date_start": str(data["service_date"].min()),
        "date_end": str(data["service_date"].max()),
        "missing_values_in_weather_or_price": {
            key: int(data[key].isna().sum()) for key in ("weather", "price_band")
            if data[key].isna().any()
        },
        "blank_disposal_reason_when_disposal_is_zero": int(
            (data["other_disposal"].eq(0) & data["disposal_reason"].isna()).sum()
        ),
        "censored_rows": int(data["censored"].astype(bool).sum()),
        "items": data["item_id"].value_counts().to_dict(),
    }
    (output / "eda_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    fig, axis = plt.subplots(figsize=(8, 4))
    data.groupby("item_id")["units_sold"].mean().sort_values().plot.barh(ax=axis, color="#177e89")
    axis.set(title="SYNTHETIC: Mean units sold by menu item", xlabel="Units sold per service")
    fig.tight_layout()
    fig.savefig(output / "eda_sales_by_item.png", dpi=140)
    plt.close(fig)

    data["weekday"] = pd.to_datetime(data["service_date"]).dt.day_name()
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    table = data.pivot_table(index="weekday", columns="item_id", values="units_sold", aggfunc="mean").reindex(order)
    fig, axis = plt.subplots(figsize=(9, 4))
    table.plot(ax=axis, marker="o")
    axis.set(title="SYNTHETIC: Observed sales by weekday", ylabel="Mean units sold",
             xlabel="Service weekday")
    fig.tight_layout()
    fig.savefig(output / "eda_weekday_pattern.png", dpi=140)
    plt.close(fig)

    effects = data.assign(
        condition=data.apply(
            lambda row: "Event" if row["event_flag"] else ("Rain" if row["weather"] == "rain" else "Ordinary"),
            axis=1,
        )
    )
    condition_means = effects.groupby("condition")["units_sold"].mean().reindex(["Ordinary", "Rain", "Event"])
    fig, axis = plt.subplots(figsize=(7, 4))
    condition_means.plot.bar(ax=axis, color=["#177e89", "#f4a261", "#7b2cbf"])
    axis.set(title="SYNTHETIC: Mean observed sales by weather/event condition",
             ylabel="Mean units sold", xlabel="Service condition")
    fig.tight_layout()
    fig.savefig(output / "eda_context.png", dpi=140)
    plt.close(fig)
    return stats


if __name__ == "__main__":
    print(json.dumps(create_eda_outputs(), indent=2))
