"""Time-split model training, validation-only selection, and holdout scoring."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.censoring import add_training_target, estimate_censored_demand
from src.config import ROOT, load_config
from src.features import FEATURE_COLUMNS, build_features
from src.policies import interval_and_quantity
from src.validate import apply_closure_corrections


def baseline_forecasts(frame: pd.DataFrame, train: pd.DataFrame) -> pd.Series:
    """Rolling mean of up to four previous same-weekday, same-slot services."""
    data = frame.copy()
    data["service_date"] = pd.to_datetime(data["service_date"])
    history = train.copy()
    history["service_date"] = pd.to_datetime(history["service_date"])
    history = pd.concat([history, data], ignore_index=True).drop_duplicates(
        ["service_date", "item_id", "meal_slot"], keep="last"
    )
    fallback = history.groupby("item_id")["units_sold"].mean().to_dict()
    predictions: dict[Any, float] = {}
    for index, row in data.iterrows():
        prior = history.loc[
            history["item_id"].eq(row["item_id"])
            & (history["service_date"] < row["service_date"])
            & (history["service_date"].dt.day_of_week == row["service_date"].day_of_week)
            & history["meal_slot"].eq(row["meal_slot"])
            & ~history["closure_flag"].astype(bool)
        ].sort_values("service_date")
        sales = prior["units_sold"].tail(4)
        predictions[index] = float(sales.mean()) if not sales.empty else float(fallback.get(row["item_id"], 0))
    return pd.Series(predictions)


def metric_rows(actual: pd.Series, predicted: pd.Series, frame: pd.DataFrame,
                split: str, model_name: str) -> list[dict[str, Any]]:
    scored = frame[["item_id", "day_type"]].copy()
    scored["actual"] = actual.to_numpy(dtype=float)
    scored["predicted"] = predicted.to_numpy(dtype=float)
    scored["absolute_error"] = (scored["actual"] - scored["predicted"]).abs()
    groups = [("overall", "all", scored)]
    groups.extend(("item", str(key), value) for key, value in scored.groupby("item_id"))
    groups.extend(("day_type", str(key), value) for key, value in scored.groupby("day_type"))
    rows = []
    for scope, scope_value, group in groups:
        denom = group["actual"].abs().sum()
        rows.append({
            "split": split, "model": model_name, "scope": scope,
            "scope_value": scope_value, "n": int(len(group)),
            "MAE": float(mean_absolute_error(group["actual"], group["predicted"])),
            "RMSE": float(np.sqrt(mean_squared_error(group["actual"], group["predicted"]))),
            "WAPE": float(group["absolute_error"].sum() / denom) if denom else 0.0,
            "bias": float((group["predicted"] - group["actual"]).mean()),
        })
    return rows


def fit_project(config: dict | None = None) -> dict[str, Any]:
    config = config or load_config()
    items = config["items"]
    item_ids = [item["id"] for item in items]
    processed_path = ROOT / "data" / "processed" / "services_clean.csv"
    truth_path = ROOT / "data" / "holdout" / "synthetic_truth.csv"
    data = pd.read_csv(processed_path, parse_dates=["service_date"])
    truth = pd.read_csv(truth_path)
    corrections_path = ROOT / "data" / "processed" / "closure_corrections.csv"
    if corrections_path.exists():
        corrections = pd.read_csv(corrections_path)
        data = apply_closure_corrections(data, corrections)
    data = data.loc[~data["closure_flag"].astype(bool)].copy().reset_index(drop=True)
    data["date_key"] = data["service_date"].dt.strftime("%Y-%m-%d")
    data = data.merge(truth[["service_date", "item_id", "true_demand"]],
                      left_on=["date_key", "item_id"],
                      right_on=["service_date", "item_id"], how="left",
                      suffixes=("", "_truth"))
    data["service_date"] = pd.to_datetime(data["service_date"])
    data["true_demand"] = pd.to_numeric(data["true_demand"], errors="raise")
    data = data.drop(columns=["date_key", "service_date_truth"])
    last_date = data["service_date"].max()
    test_start = last_date - pd.Timedelta(days=13)
    validation_start = test_start - pd.Timedelta(days=14)
    train_mask = data["service_date"] < validation_start
    validation_mask = data["service_date"].between(validation_start, test_start - pd.Timedelta(days=1))
    test_mask = data["service_date"] >= test_start
    train = data.loc[train_mask].copy()
    validation = data.loc[validation_mask].copy()
    test = data.loc[test_mask].copy()
    if train.empty or validation.empty or test.empty:
        raise ValueError("Time split is empty; check configured history length.")
    features = build_features(data, item_ids)
    corrected_train = add_training_target(train)
    x_train = features.loc[train.index, FEATURE_COLUMNS]
    y_train = corrected_train["demand_target"].astype(float)
    x_validation = features.loc[validation.index, FEATURE_COLUMNS]
    x_test = features.loc[test.index, FEATURE_COLUMNS]

    seed = int(config["project"]["random_seed"])
    estimators = {
        "random_forest": RandomForestRegressor(
            n_estimators=120, min_samples_leaf=3, max_features=0.9,
            random_state=seed, n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=100, learning_rate=0.06, l2_regularization=1.0,
            random_state=seed,
        ),
    }
    for estimator in estimators.values():
        estimator.fit(x_train, y_train)
    val_predictions = {name: estimator.predict(x_validation)
                       for name, estimator in estimators.items()}
    val_baseline = baseline_forecasts(validation, train).reindex(validation.index).to_numpy()
    val_predictions["baseline"] = val_baseline
    validation_scores = {
        name: float(mean_absolute_error(validation["true_demand"], values))
        for name, values in val_predictions.items()
    }
    selected = min(validation_scores, key=validation_scores.get)

    test_baseline = baseline_forecasts(test, data.loc[data.index < test.index.min()]).reindex(test.index).to_numpy()
    test_predictions = {name: estimator.predict(x_test) for name, estimator in estimators.items()}
    test_predictions["baseline"] = test_baseline
    selected_prediction = test_predictions[selected]
    validation_residuals = {
        item_id: (
            validation.loc[validation["item_id"].eq(item_id), "true_demand"].to_numpy()
            - val_predictions[selected][validation["item_id"].eq(item_id).to_numpy()]
        ).astype(float).tolist()
        for item_id in item_ids
    }
    item_by_id = {item["id"]: item for item in items}
    test_intervals = [
        interval_and_quantity(
            float(prediction),
            validation_residuals.get(str(item_id), []),
            item_by_id[str(item_id)],
        )
        for prediction, item_id in zip(selected_prediction, test["item_id"])
    ]
    all_metrics = []
    for name, prediction in val_predictions.items():
        all_metrics.extend(metric_rows(validation["true_demand"], pd.Series(prediction),
                                       validation, "validation", name))
    for name, prediction in test_predictions.items():
        all_metrics.extend(metric_rows(test["true_demand"], pd.Series(prediction),
                                       test, "test", name))
    test_out = test[["service_date", "meal_slot", "item_id", "day_type", "event_flag",
                     "exam_flag", "weather", "units_prepared", "units_sold",
                     "leftover_units", "censored", "true_demand"]].copy()
    for name, prediction in test_predictions.items():
        test_out[f"forecast_{name}"] = prediction
    test_out["forecast_selected"] = selected_prediction
    test_out["interval_low"] = [interval["interval_low"] for interval in test_intervals]
    test_out["interval_high"] = [interval["interval_high"] for interval in test_intervals]
    test_out["absolute_error_selected"] = (
        test_out["true_demand"] - test_out["forecast_selected"]
    ).abs()
    test_out["interval_covered"] = (
        test_out["true_demand"].ge(test_out["interval_low"])
        & test_out["true_demand"].le(test_out["interval_high"])
    )
    coverage_rows = [{
        "scope": "overall", "scope_value": "all", "n": int(len(test_out)),
        "nominal_coverage": 0.8,
        "actual_coverage": float(test_out["interval_covered"].mean()),
    }]
    coverage_rows.extend({
        "scope": "item", "scope_value": item_id, "n": int(len(group)),
        "nominal_coverage": 0.8,
        "actual_coverage": float(group["interval_covered"].mean()),
    } for item_id, group in test_out.groupby("item_id"))
    training_references = corrected_train
    test_out["demand_estimate_uncorrected"] = test_out["units_sold"]
    test_out["demand_estimate_corrected"] = test_out.apply(
        lambda row: estimate_censored_demand(
            str(row["item_id"]), float(row["units_sold"]), training_references
        ) if row["censored"] else float(row["units_sold"]),
        axis=1,
    )
    censor_rows = []
    censored_test = test_out.loc[test_out["censored"]]
    for label, column in (
        ("uncorrected_sales_lower_bound", "demand_estimate_uncorrected"),
        ("training_only_corrected_estimate", "demand_estimate_corrected"),
    ):
        if not censored_test.empty:
            censor_rows.extend(metric_rows(
                censored_test["true_demand"],
                censored_test[column],
                censored_test.assign(day_type="stockout"),
                "test_censored_only", label,
            ))
    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    pd.DataFrame(all_metrics).to_csv(outputs / "results_table.csv", index=False)
    pd.DataFrame(coverage_rows).to_csv(outputs / "interval_coverage.csv", index=False)
    test_out.to_csv(outputs / "holdout_predictions.csv", index=False)
    pd.DataFrame(censor_rows).to_csv(outputs / "censoring_comparison.csv", index=False)
    pd.DataFrame([{
        "item_id": item["id"], "unit_cost_inr_assumption": item["unit_cost"],
        "selling_price_inr_assumption": item["selling_price"],
        "shortage_penalty_inr_assumption": item["shortage_penalty"],
        "salvage_value_inr_assumption": item["salvage_value"],
        "shelf_life_hours_assumption": item["shelf_life_hours"],
        "max_safe_quantity_assumption": item["max_safe_quantity"],
        "source": "ASSUMPTION, INR",
    } for item in items]).to_csv(outputs / "cost_assumptions.csv", index=False)
    test_out.nlargest(3, "absolute_error_selected").to_csv(outputs / "error_examples.csv", index=False)
    surprise = test_out.nlargest(1, "absolute_error_selected").iloc[0].to_dict()
    surprise["label"] = "SYNTHETIC"
    surprise["possible_causes"] = "Synthetic demand noise; stock-out censoring; event, exam, or weather effects."
    (outputs / "surprising_day.json").write_text(json.dumps(surprise, default=str, indent=2), encoding="utf-8")
    version = f"synthetic-seed-{seed}-{selected}"
    artifact = {
        "version": version,
        "selected_model": selected,
        "model": estimators.get(selected),
        "item_ids": item_ids,
        "feature_columns": FEATURE_COLUMNS,
        "validation_residuals": validation_residuals,
        "validation_scores": validation_scores,
        "validation_start": str(validation["service_date"].min().date()),
        "validation_end": str(validation["service_date"].max().date()),
        "test_start": str(test["service_date"].min().date()),
        "test_end": str(test["service_date"].max().date()),
        "config": config,
    }
    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    joblib.dump(artifact, models_dir / "canteen_model.joblib")
    (models_dir / "model_metadata.json").write_text(json.dumps({
        key: value for key, value in artifact.items()
        if key not in {"model", "config"}
    }, indent=2), encoding="utf-8")
    return {"selected_model": selected, "validation_scores": validation_scores,
            "test_rows": len(test_out), "version": version, "surprising_day": surprise}


if __name__ == "__main__":
    print(json.dumps(fit_project(), default=str, indent=2))
