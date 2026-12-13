"""Streamlit decision-support app for the synthetic canteen planner."""
from __future__ import annotations

from datetime import date, datetime, timezone

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import ROOT, load_config
from src.features import FEATURE_COLUMNS, build_features
from src.policies import evaluate_scenario
from src.predict import load_model, predict_next
from src.simulate import simulate_test
from src.train import baseline_forecasts, fit_project
from src.validate import (
    REQUIRED_COLUMNS,
    apply_closure_corrections,
    reconcile,
    sample_upload_csv,
    unknown_item_ids,
    validate_schema,
)

st.set_page_config(page_title="Smart Canteen Food Waste Planner", layout="wide")


def load_history() -> pd.DataFrame:
    data = pd.read_csv(ROOT / "data" / "processed" / "services_clean.csv")
    corrections_path = ROOT / "data" / "processed" / "closure_corrections.csv"
    if corrections_path.exists():
        data = apply_closure_corrections(data, pd.read_csv(corrections_path))
    data["closure_flag"] = pd.to_numeric(data["closure_flag"], errors="coerce").fillna(0).astype(int)
    return data


def save_closure_correction(service_date: str, item_id: str, is_closed: bool) -> None:
    path = ROOT / "data" / "processed" / "closure_corrections.csv"
    corrections = pd.read_csv(path) if path.exists() else pd.DataFrame(
        columns=["service_date", "item_id", "closure_flag"]
    )
    key = corrections["service_date"].astype(str).eq(service_date) & corrections["item_id"].eq(item_id)
    record = {"service_date": service_date, "item_id": item_id, "closure_flag": int(is_closed)}
    if key.any():
        corrections.loc[key, "closure_flag"] = int(is_closed)
    else:
        corrections = pd.concat([corrections, pd.DataFrame([record])], ignore_index=True)
    corrections.to_csv(path, index=False)


def append_overrides(rows: list[dict]) -> None:
    path = ROOT / "outputs" / "manager_overrides.csv"
    existing = pd.read_csv(path) if path.exists() else pd.DataFrame()
    updated = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
    updated.to_csv(path, index=False)


def dashboard(config: dict, artifact: dict, history: pd.DataFrame) -> None:
    st.header("Next-service dashboard")
    st.caption("Bundled records and forecasts are **SYNTHETIC**. Review advice before use; no food-safety decisions are automated.")
    tomorrow = date.today() + pd.Timedelta(days=1)
    service_date = st.date_input("Next service date", value=tomorrow)
    derived_day = "weekend" if service_date.weekday() >= 5 else ("friday" if service_date.weekday() == 4 else "weekday")
    left, middle, right = st.columns(3)
    event = left.checkbox("Planned event", value=False)
    exam = middle.checkbox("Exam day", value=False)
    weather = right.selectbox("Weather forecast", ["clear", "cloudy", "rain"])
    day_type = st.selectbox(
        "Service day type (defaults from date)",
        ["weekday", "friday", "weekend"],
        index=["weekday", "friday", "weekend"].index(derived_day),
    )
    current = predict_next(history, str(service_date), int(event), int(exam),
                           weather, artifact, day_type_override=day_type)
    alternative = predict_next(history, str(service_date), int(not event), int(exam),
                               weather, artifact, day_type_override=day_type)
    st.caption(f"Saved model: `{artifact['version']}` · selected by validation MAE: `{artifact['selected_model']}`")
    st.subheader("Recommendation and uncertainty")
    st.dataframe(current[[
        "item", "forecast", "interval_low", "interval_high", "recommended_quantity",
        "expected_cost_inr", "critical_ratio", "max_safe_quantity", "shelf_life_hours",
    ]].rename(columns={
        "forecast": "Demand forecast (units)",
        "interval_low": "80% interval low",
        "interval_high": "80% interval high",
        "recommended_quantity": "Prepare (units)",
        "expected_cost_inr": "Expected cost (INR)",
        "critical_ratio": "Critical ratio",
        "max_safe_quantity": "Safety cap",
        "shelf_life_hours": "Shelf life (hours)",
    }), width="stretch", hide_index=True)
    st.subheader("Event flag: before / after comparison")
    comparison = current[["item", "forecast", "recommended_quantity"]].merge(
        alternative[["item", "forecast", "recommended_quantity"]],
        on="item", suffixes=("_current", "_flipped"),
    ).rename(columns={
        "forecast_current": f"Forecast (event={int(event)})",
        "recommended_quantity_current": f"Prepare (event={int(event)})",
        "forecast_flipped": f"Forecast (event={int(not event)})",
        "recommended_quantity_flipped": f"Prepare (event={int(not event)})",
    })
    st.dataframe(comparison, width="stretch", hide_index=True)
    st.caption("Both columns are recalculated by the saved model; change the event input above to cancel or restore an event.")

    st.subheader("Manager quantity override")
    with st.form("override_form"):
        entered: dict[str, tuple[int, str]] = {}
        for row in current.to_dict("records"):
            quantity, reason = st.columns([1, 2])
            entered[row["item_id"]] = (
                quantity.number_input(
                    f"{row['item']} prepare quantity",
                    min_value=0,
                    max_value=int(row["max_safe_quantity"]),
                    value=int(row["recommended_quantity"]),
                    step=1,
                    key=f"override_qty_{row['item_id']}",
                ),
                reason.text_input(
                    f"Override reason ({row['item']})",
                    key=f"override_reason_{row['item_id']}",
                ),
            )
        submitted = st.form_submit_button("Save quantity overrides")
    if submitted:
        changes = []
        errors = []
        for row in current.to_dict("records"):
            value, reason = entered[row["item_id"]]
            if value != int(row["recommended_quantity"]):
                if not reason.strip():
                    errors.append(f"{row['item']} override needs a reason.")
                else:
                    changes.append({
                        "service_date": str(service_date),
                        "item_id": row["item_id"],
                        "model_value": int(row["recommended_quantity"]),
                        "forecast_value": float(row["forecast"]),
                        "override_value": int(value),
                        "reason": reason.strip(),
                        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
                    })
        if errors:
            for message in errors:
                st.error(message)
        elif changes:
            append_overrides(changes)
            st.success(f"Saved {len(changes)} override(s).")
        else:
            st.info("No quantity changed; no override row was added.")
    override_path = ROOT / "outputs" / "manager_overrides.csv"
    if override_path.exists():
        override_bytes = override_path.read_bytes()
    else:
        override_bytes = b"service_date,item_id,model_value,override_value,reason,saved_at_utc\n"
    st.download_button("Download override log CSV", override_bytes,
                       file_name="manager_overrides.csv", mime="text/csv")


def data_ledger(history: pd.DataFrame) -> None:
    st.header("Data ledger and closure corrections")
    ledger_path = ROOT / "outputs" / "reconciled_ledger.csv"
    ledger = pd.read_csv(ledger_path)
    rejected = ledger.loc[~ledger["quality_ok"].astype(bool)]
    st.write(f"Input ledger rows: {len(ledger)} · rejected reconciliation/data-quality rows: {len(rejected)}")
    st.dataframe(rejected, width="stretch", hide_index=True)
    st.write(f"Censored rows in cleaned services: {int(history['censored'].astype(bool).sum())}")
    st.dataframe(history.loc[history["censored"].astype(bool), [
        "service_date", "item_id", "units_prepared", "units_sold", "leftover_units",
    ]].head(100), width="stretch", hide_index=True)
    st.subheader("Correct a closure flag")
    service_dates = sorted(history["service_date"].astype(str).unique())
    selected_date = st.selectbox("Service date", service_dates)
    item_ids = sorted(history.loc[history["service_date"].astype(str).eq(selected_date), "item_id"].unique())
    selected_item = st.selectbox("Menu item", item_ids)
    current_flag = int(history.loc[
        history["service_date"].astype(str).eq(selected_date)
        & history["item_id"].eq(selected_item), "closure_flag"
    ].iloc[0])
    is_closed = st.checkbox("Mark this service closed", value=bool(current_flag))
    st.caption("Saving writes a separate correction file; generated raw data remains unchanged. The model is retrained with closed rows excluded.")
    if st.button("Save correction and retrain"):
        try:
            save_closure_correction(selected_date, selected_item, is_closed)
            result = fit_project()
            simulate_test()
        except (ValueError, OSError, FileNotFoundError) as error:
            st.error(f"Could not apply closure correction: {error}")
        else:
            st.success(f"Closure correction saved; model retrained as {result['version']}.")


def eda_and_model(artifact: dict) -> None:
    st.header("EDA and model evaluation")
    st.caption("All charts and holdout errors below are SYNTHETIC.")
    data = pd.read_csv(ROOT / "data" / "processed" / "services_clean.csv")
    predictions = pd.read_csv(ROOT / "outputs" / "holdout_predictions.csv")
    c1, c2 = st.columns(2)
    item_means = data.groupby("item_id", as_index=False)["units_sold"].mean()
    c1.plotly_chart(px.bar(item_means, x="item_id", y="units_sold",
                           title="SYNTHETIC: Mean observed sales by item"),
                    width="stretch")
    weekday = data.copy()
    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    weekday["weekday"] = pd.Categorical(
        pd.to_datetime(weekday["service_date"]).dt.day_name(),
        categories=weekday_order,
        ordered=True,
    )
    weekday_means = (
        weekday.groupby(["weekday", "item_id"], as_index=False, observed=True)["units_sold"]
        .mean()
        .sort_values(["item_id", "weekday"])
    )
    c2.plotly_chart(px.line(
        weekday_means, x="weekday", y="units_sold", color="item_id",
        line_group="item_id", markers=True,
        category_orders={"weekday": weekday_order},
        title="SYNTHETIC: Mean observed sales by weekday",
    ), width="stretch")
    context = data.assign(
        condition=data.apply(
            lambda row: "Event" if row["event_flag"] else ("Rain" if row["weather"] == "rain" else "Ordinary"),
            axis=1,
        )
    ).groupby("condition", as_index=False)["units_sold"].mean()
    st.plotly_chart(px.bar(context, x="condition", y="units_sold",
                           title="SYNTHETIC: Observed sales by event/rain condition"),
                    width="stretch")
    selected_item = st.selectbox("Baseline forecast plot item", artifact["item_ids"])
    item_holdout = predictions.loc[predictions["item_id"].eq(selected_item)]
    plot_data = item_holdout.melt(
        id_vars=["service_date"], value_vars=["true_demand", "forecast_baseline", "forecast_selected"],
        var_name="series", value_name="units",
    )
    st.plotly_chart(px.line(plot_data, x="service_date", y="units", color="series",
                            title=f"SYNTHETIC: Holdout demand and baseline/model forecast — {selected_item}"),
                    width="stretch")
    metric_path = ROOT / "outputs" / "results_table.csv"
    metrics = pd.read_csv(metric_path)
    st.subheader("Validation and test metrics")
    st.dataframe(metrics, width="stretch", hide_index=True)
    st.caption("Candidate selection used validation MAE only. Test values are final holdout scores.")
    st.subheader("Censoring correction comparison")
    st.dataframe(pd.read_csv(ROOT / "outputs" / "censoring_comparison.csv"),
                 width="stretch", hide_index=True)
    st.subheader("80% interval coverage")
    st.caption("Intervals use per-item validation residual quantiles; coverage is measured on the synthetic test period.")
    coverage = pd.read_csv(ROOT / "outputs" / "interval_coverage.csv")
    overall_coverage = coverage.loc[coverage["scope"].eq("overall"), "actual_coverage"].iloc[0]
    st.metric("Actual test coverage", f"{overall_coverage:.1%}")
    st.dataframe(coverage, width="stretch", hide_index=True)
    st.subheader("Largest synthetic forecast error")
    surprise = pd.read_json(ROOT / "outputs" / "surprising_day.json", typ="series")
    st.json(surprise.to_dict())


def scenario_simulator(config: dict, artifact: dict) -> None:
    st.header("Scenario simulator")
    st.caption("Test-period scenarios use SYNTHETIC demand. Costs are ASSUMPTIONS in INR, not observed savings.")
    selected_item = st.selectbox("Item for scenario", [item["id"] for item in config["items"]])
    item = next(item for item in config["items"] if item["id"] == selected_item)
    shortage = st.slider("Shortage penalty per lost unit (INR)", 0.0,
                         float(max(60, item["shortage_penalty"] * 2)),
                         float(item["shortage_penalty"]), 1.0)
    shelf_life = st.slider("Shelf life (hours)", 1,
                           max(24, int(item["shelf_life_hours"])),
                           int(item["shelf_life_hours"]))
    unit_cost = st.slider("Unit cost (INR)", 0.0,
                          float(max(150, item["unit_cost"] * 2)),
                          float(item["unit_cost"]), 1.0)
    st.caption("This single-service simulation has no carry-over. Shelf life is shown as a handling constraint; without within-service expiry data, changing the hour value does not fabricate a cost effect.")
    test = pd.read_csv(ROOT / "outputs" / "holdout_predictions.csv")
    group = test.loc[test["item_id"].eq(selected_item)]
    residuals = artifact["validation_residuals"].get(selected_item, [])
    output = []
    for policy, col in [
        ("baseline", "forecast_baseline"),
        ("model_point", "forecast_selected"),
        ("newsvendor", "forecast_selected"),
    ]:
        result = evaluate_scenario(
            group[col].astype(float).tolist(),
            group["true_demand"].astype(float).tolist(),
            item,
            policy,
            residuals,
            shortage_penalty=shortage,
            unit_cost=unit_cost,
        )
        result.update({
            "item_id": selected_item,
            "shelf_life_hours": shelf_life,
            "horizon_start": group["service_date"].min(),
            "horizon_end": group["service_date"].max(),
            "unit_cost_assumption_inr": unit_cost,
            "shortage_penalty_assumption_inr": shortage,
            "source": "SYNTHETIC test period; costs ASSUMPTIONS in INR",
        })
        output.append(result)
    comparison = pd.DataFrame(output)
    baseline_cost = float(comparison.loc[comparison["policy"].eq("baseline"), "total_cost_inr"].iloc[0])
    comparison["savings_vs_baseline_inr"] = baseline_cost - comparison["total_cost_inr"]
    st.dataframe(comparison, width="stretch", hide_index=True)
    st.caption(
        f"Cost horizon: {group['service_date'].min()} to {group['service_date'].max()}. "
        "Waste cost = unit cost minus salvage; lost-sales cost = missed contribution plus shortage penalty."
    )


def holdout_upload(config: dict, artifact: dict) -> None:
    st.header("Holdout CSV upload")
    st.caption("Upload rows using the documented service schema. Do not upload personal/customer data.")
    try:
        sample_bytes = sample_upload_csv(load_history())
    except (OSError, ValueError) as error:
        st.error(f"Could not prepare the sample CSV: {error}")
        return
    st.download_button(
        "Download sample holdout CSV",
        sample_bytes,
        file_name="sample_holdout_synthetic.csv",
        mime="text/csv",
    )
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is None:
        return
    try:
        frame = pd.read_csv(uploaded)
    except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as error:
        st.error(f"Could not read the CSV: {error}")
        st.stop()
    if frame.empty:
        st.error("CSV has no data rows.")
        st.stop()
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing_columns:
        st.error(f"Missing required columns: {', '.join(missing_columns)}")
        st.stop()
    schema_errors = validate_schema(frame)
    if schema_errors:
        for message in schema_errors:
            st.error(message)
        st.stop()
    unknown = unknown_item_ids(frame, artifact["item_ids"])
    if unknown:
        st.error(f"Unknown item id(s): {', '.join(unknown)}. Add these items to config.yaml and retrain.")
        st.stop()
    try:
        checked = reconcile(frame)
    except ValueError as error:
        st.error(f"CSV validation failed: {error}")
        st.stop()
    invalid = checked.loc[~checked["quality_ok"]]
    if not invalid.empty:
        st.error(
            f"{len(invalid)} row(s) fail reconciliation or disposal-reason checks. "
            "Correct them before prediction."
        )
        st.dataframe(invalid, width="stretch", hide_index=True)
        st.stop()
    checked["item_id"] = checked["item_id"].astype(str).str.strip()
    checked["closure_flag"] = pd.to_numeric(checked["closure_flag"]).astype(int)
    checked["event_flag"] = pd.to_numeric(checked["event_flag"]).astype(int)
    checked["exam_flag"] = pd.to_numeric(checked["exam_flag"]).astype(int)
    try:
        features = build_features(checked, artifact["item_ids"])
        if artifact["selected_model"] == "baseline":
            score_frame = baseline_forecasts(checked, checked)
            score_values = score_frame.reindex(checked.index).to_numpy()
        else:
            score_values = artifact["model"].predict(features[FEATURE_COLUMNS])
    except (ValueError, KeyError, TypeError, IndexError) as error:
        st.error(f"Could not score the uploaded rows: {error}")
        st.stop()
    checked["estimated_demand"] = score_values
    checked["error_vs_observed_sales_lower_bound"] = (
        checked["estimated_demand"] - checked["units_sold"]
    ).abs()
    st.subheader("Retrospective errors (observed sales are a lower bound when censored)")
    st.metric("MAE vs observed sales, not latent demand",
              f"{checked['error_vs_observed_sales_lower_bound'].mean():.2f} units")
    st.dataframe(checked[[
        "service_date", "item_id", "estimated_demand", "units_sold",
        "censored", "error_vs_observed_sales_lower_bound",
    ]], width="stretch", hide_index=True)
    event = st.checkbox("Next service has an event", key="upload_event")
    weather = st.selectbox("Next service weather", ["clear", "cloudy", "rain"], key="upload_weather")
    next_date = (pd.to_datetime(checked["service_date"]).max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    try:
        advice = predict_next(checked, next_date, int(event), weather=weather, model_artifact=artifact)
    except (ValueError, KeyError, TypeError, IndexError) as error:
        st.error(f"Could not predict the next service from this CSV: {error}")
        st.stop()
    st.subheader(f"Next-service prediction ({next_date})")
    st.dataframe(advice, width="stretch", hide_index=True)


def main() -> None:
    st.title("Smart Canteen Food Waste Planner")
    try:
        config = load_config()
        artifact = load_model()
        history = load_history()
    except (OSError, ValueError, FileNotFoundError) as error:
        st.error(f"Project data or model is unavailable: {error}")
        st.stop()
    st.sidebar.caption(f"Model: {artifact['version']}")
    page = st.sidebar.radio("Page", [
        "Dashboard", "Data ledger", "EDA and model",
        "Scenario simulator", "Holdout upload",
    ])
    if page == "Dashboard":
        dashboard(config, artifact, history)
    elif page == "Data ledger":
        data_ledger(history)
    elif page == "EDA and model":
        eda_and_model(artifact)
    elif page == "Scenario simulator":
        scenario_simulator(config, artifact)
    else:
        holdout_upload(config, artifact)


if __name__ == "__main__":
    main()
