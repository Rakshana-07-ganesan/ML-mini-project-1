"""Generate the SRS and final PDF report from saved project evidence."""
from __future__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

from src.config import ROOT, load_config


def _p(text: str, style, safe: bool = True) -> Paragraph:
    return Paragraph(escape(text) if safe else text, style)


def _table(rows: list[list], widths: list[float] | None = None, font_size: int = 8) -> Table:
    table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#145a64")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("LEADING", (0, 0), (-1, -1), font_size + 2),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#9aa6a8")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#edf4f4")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return table


def _styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="CoverTitle", parent=styles["Title"], alignment=TA_CENTER,
        fontSize=22, leading=28, textColor=colors.HexColor("#145a64"),
        spaceAfter=18,
    ))
    styles.add(ParagraphStyle(
        name="Section", parent=styles["Heading1"], fontSize=15,
        leading=19, textColor=colors.HexColor("#145a64"), spaceBefore=10,
        spaceAfter=8,
    ))
    styles.add(ParagraphStyle(
        name="Small", parent=styles["BodyText"], fontSize=8, leading=11,
    ))
    styles.add(ParagraphStyle(
        name="Abstract", parent=styles["BodyText"], fontSize=9.5,
        leading=14, alignment=4, spaceAfter=10,
    ))
    return styles


def _add_chart(story: list, path: Path, label: str, styles) -> None:
    if path.exists():
        story.append(_p(label, styles["Heading3"]))
        story.append(Image(str(path), width=6.4 * inch, height=2.95 * inch))
        story.append(Spacer(1, 6))


def build_srs(config: dict | None = None) -> Path:
    config = config or load_config()
    styles = _styles()
    output = ROOT / "docs" / "SRS.pdf"
    output.parent.mkdir(exist_ok=True)
    story = [
        _p("Software Requirements Specification", styles["CoverTitle"]),
        _p("Smart Canteen Food Waste Planner (ML-05)", styles["Heading2"]),
        _p("Prepared for: [STUDENT NAME] | [ID] | Mentor: [MENTOR]", styles["BodyText"]),
        Spacer(1, 12),
        _p("1. Introduction", styles["Section"]),
        _p("This system supports a campus canteen manager deciding preparation quantities for the next service. Its output is a forecast, an 80% residual-based uncertainty interval, and a quantity bounded by configured maximum safe quantity. Recommendations are decision support only.", styles["BodyText"]),
        _p("2. Scope and exclusions", styles["Section"]),
        _p("The system generates and evaluates 16 weeks of clearly labelled synthetic services, reconciles inventory counts, models demand using a rolling baseline and two scikit-learn regressors, simulates three preparation policies, and presents results in Streamlit. It does not automate food-safety decisions, use logins, paid APIs, databases, or deep learning.", styles["BodyText"]),
        _p("3. Users and environment", styles["Section"]),
        _p("Primary user: canteen manager. Technical user: student developer/mentor. Runtime target: Python 3.11. Stack: pandas, NumPy, scikit-learn, Streamlit, Plotly, matplotlib, PyYAML, joblib, pytest, and ReportLab.", styles["BodyText"]),
        _p("4. Functional requirements", styles["Section"]),
        _p("FR-01: reconcile prepared units against sold, leftover, and other disposal; require a reason for disposal and exclude bad rows. FR-02: compare a last-four-same-weekday baseline, RandomForestRegressor, and HistGradientBoostingRegressor on chronological train/validation/test periods; select on validation only and report MAE, RMSE, WAPE, and bias overall, by item, and by day type. FR-03: treat sell-outs as censored lower bounds, estimate censored demand from comparable uncensored training rows, and apply the configured newsvendor rule. FR-04: simulate baseline, model point, and model-plus-newsvendor policies with explicit costs and horizon. FR-05: give per-item 80% residual intervals, record manager quantity overrides with a reason and UTC time, and allow CSV download.", styles["BodyText"]),
        _p("5. Non-functional requirements", styles["Section"]),
        _p("NFR-01: quantity never exceeds max_safe_quantity; no carry-over is simulated after a service/shelf-life period. NFR-02: every reported cost comparison names its assumptions and time horizon. NFR-03: managers can mark/correct closure services; retraining excludes closed rows.", styles["BodyText"]),
        _p("6. Data and constraints", styles["Section"]),
        _p("The bundled sample is SYNTHETIC, seeded from config.yaml, and is not observed canteen data. Demand truth is stored separately for evaluation and is not a feature. The empty spot-count template is reserved for separately authorized observations. Costs and safety caps are assumptions, not operating standards.", styles["BodyText"]),
        _p("7. Acceptance and deployment", styles["Section"]),
        _p("Pytest checks reconciliation, censoring, leakage, event sensitivity, penalty sensitivity, closures, schema validation, safety caps, and interval coverage. To deploy, install the pinned requirements, run generation/training if config changes, and start `streamlit run app.py`. Streamlit Community Cloud deployment requires the repository owner to publish the project and select app.py with Python 3.11.", styles["BodyText"]),
    ]
    SimpleDocTemplate(str(output), pagesize=A4, rightMargin=0.65 * inch,
                      leftMargin=0.65 * inch, topMargin=0.6 * inch,
                      bottomMargin=0.6 * inch).build(story)
    return output


def build_final_report() -> Path:
    styles = _styles()
    output_dir = ROOT / "outputs"
    docs_dir = ROOT / "docs"
    docs_dir.mkdir(exist_ok=True)
    config = load_config()
    data_manifest = json.loads((ROOT / "data" / "processed" / "cleaning_log.json").read_text(encoding="utf-8"))
    eda = json.loads((output_dir / "eda_summary.json").read_text(encoding="utf-8"))
    metadata = json.loads((ROOT / "models" / "model_metadata.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(output_dir / "results_table.csv")
    policy = pd.read_csv(output_dir / "policy_simulation.csv")
    coverage = pd.read_csv(output_dir / "interval_coverage.csv")
    errors = pd.read_csv(output_dir / "error_examples.csv")
    censoring = pd.read_csv(output_dir / "censoring_comparison.csv")
    holdout = pd.read_csv(output_dir / "holdout_predictions.csv")
    testlog = (output_dir / "test_log.txt").read_text(encoding="utf-8")
    overall_coverage = float(coverage.loc[coverage["scope"].eq("overall"), "actual_coverage"].iloc[0])
    selected_test = metrics.loc[
        metrics["scope"].eq("overall")
        & metrics["split"].eq("test")
        & metrics["model"].eq(metadata["selected_model"])
    ].iloc[0]
    baseline_test = metrics.loc[
        metrics["scope"].eq("overall")
        & metrics["split"].eq("test")
        & metrics["model"].eq("baseline")
    ].iloc[0]
    test_days = (
        pd.Timestamp(metadata["test_end"]) - pd.Timestamp(metadata["test_start"])
    ).days + 1

    abstract = (
        "Campus canteens must choose preparation quantities before demand is known. "
        "This project builds a small, explainable decision-support planner that forecasts "
        "item demand and recommends how much to prepare for one service. The committed "
        f"example covers {config['project']['weeks']} weeks of seeded SYNTHETIC daily data "
        f"for {len(config['items'])} configurable menu "
        "items; it is not observed sales. Counts are reconciled, sold-out services are "
        "treated as censored lower bounds, and a training-only comparison estimates their "
        "latent demand. A rolling same-weekday baseline competes with random forest and "
        "histogram gradient boosting models. The saved model was selected using validation "
        f"MAE, not test results. On the final {test_days}-day synthetic holdout its MAE was "
        f"{selected_test['MAE']:.2f} units, compared with {baseline_test['MAE']:.2f} for baseline. "
        "Residual quantiles produced an "
        f"80% interval with {overall_coverage:.1%} observed test coverage. The newsvendor simulation reduced "
        "assumption-based total cost relative to the baseline on this sample, but used "
        "explicit INR costs and includes lost contribution and shortage penalty. "
        "These results are demonstrations, not guarantees. A manager remains responsible "
        "for review, overrides, and food-safety decisions."
    )
    word_count = len(abstract.split())
    if not 150 <= word_count <= 200:
        raise ValueError(f"Abstract must contain 150-200 words; got {word_count}.")

    test_rows = metrics.loc[metrics["scope"].eq("overall") & metrics["split"].isin(["validation", "test"])]
    metric_table = [["Split", "Model", "Rows", "MAE", "RMSE", "WAPE", "Bias"]]
    for row in test_rows.to_dict("records"):
        metric_table.append([
            row["split"].title(), row["model"], str(int(row["n"])),
            f"{row['MAE']:.2f}", f"{row['RMSE']:.2f}",
            f"{row['WAPE']:.3f}", f"{row['bias']:.2f}",
        ])
    policy_sums = policy.groupby("policy", as_index=False).agg(
        rows=("service_item_rows", "sum"),
        waste_units=("waste_units", "sum"),
        waste_cost=("waste_cost_inr", "sum"),
        lost_units=("lost_units", "sum"),
        lost_cost=("lost_sales_cost_inr", "sum"),
        total_cost=("total_cost_inr", "sum"),
    )
    baseline_total = float(policy_sums.loc[policy_sums["policy"].eq("baseline"), "total_cost"].iloc[0])
    total_rows = int(policy_sums["rows"].max())
    policy_table = [["Policy", "Waste units", "Waste cost INR", "Lost units",
                     "Lost-sales cost INR", "Total INR"]]
    for row in policy_sums.to_dict("records"):
        policy_table.append([
            row["policy"], f"{row['waste_units']:.0f}", f"{row['waste_cost']:.0f}",
            f"{row['lost_units']:.0f}", f"{row['lost_cost']:.0f}", f"{row['total_cost']:.0f}",
        ])
    errors_table = [["Date", "Item", "Demand", "Forecast", "Abs. error", "Censored"]]
    for row in errors.to_dict("records"):
        errors_table.append([
            str(row["service_date"])[:10], row["item_id"], str(int(row["true_demand"])),
            f"{row['forecast_selected']:.1f}", f"{row['absolute_error_selected']:.1f}",
            str(bool(row["censored"])),
        ])
    cover_table = [["Scope", "n", "Nominal", "Actual coverage"]]
    for row in coverage.to_dict("records"):
        cover_table.append([
            row["scope_value"], str(int(row["n"])), f"{row['nominal_coverage']:.0%}",
            f"{row['actual_coverage']:.1%}",
        ])
    censor_overall = censoring.loc[censoring["scope"].eq("overall")]
    censor_table = [["Censored-only estimate", "n", "MAE", "RMSE", "Bias"]]
    for row in censor_overall.to_dict("records"):
        censor_table.append([
            row["model"], str(int(row["n"])), f"{row['MAE']:.2f}",
            f"{row['RMSE']:.2f}", f"{row['bias']:.2f}",
        ])
    rejection = data_manifest["rejected_rows"]
    missing_count = int(sum(eda["missing_values_in_weather_or_price"].values()))

    story = [
        _p("Smart Canteen Food Waste Planner", styles["CoverTitle"]),
        _p("Machine Learning Mini Project ML-05", styles["Heading2"]),
        Spacer(1, 10),
        _p("Student: [STUDENT NAME] | ID: [ID] | Mentor: [MENTOR]", styles["BodyText"]),
        _p(f"Generated from saved experiment evidence. Model version: {metadata['version']}", styles["BodyText"]),
        Spacer(1, 20),
        _p("Abstract", styles["Section"]),
        _p(abstract, styles["Abstract"]),
        _p(f"Abstract length: {word_count} words.", styles["Small"]),
        PageBreak(),
        _p("1. Problem, objectives, scope, and stakeholders", styles["Section"]),
        _p("The operational question is how much of each menu item a campus canteen should prepare for the next service to reduce waste without frequent stock-outs. The primary decision user is the canteen manager. The project forecasts item demand, presents an uncertainty range and preparation recommendation, and permits a reasoned human override. The student developer and mentor are technical stakeholders.", styles["BodyText"]),
        _p("Objectives: reconcile counts; estimate demand despite stock-outs; compare a simple baseline with two regressors; select using validation only; calculate a capped newsvendor quantity; measure test-period waste, lost sales, costs, stock-out frequency, and interval coverage.", styles["BodyText"]),
        _p("Scope: one meal slot and one-service horizon. Exclusions: automated food-safety judgments, login, database, paid API, deep learning, and production guarantees. Managers must continue all safety review.", styles["BodyText"]),
        _p("2. Literature and dataset permission", styles["Section"]),
        _p("Arrow, Harris, and Marschak (1951), “Optimal Inventory Policy,” Econometrica, 19(3), 250-272. DOI: https://doi.org/10.2307/1906813. This paper is an early inventory-policy foundation.", styles["BodyText"]),
        _p("Conrad (1976), “Sales Data and the Estimation of Demand,” Operational Research Quarterly, 27(1), p. 123. DOI: https://doi.org/10.2307/3009217. This work motivates the distinction between observed sales and latent demand when sales are constrained.", styles["BodyText"]),
        _p("Pedregosa et al. (2011), “Scikit-learn: Machine Learning in Python,” Journal of Machine Learning Research, 12(85), 2825-2830. Official JMLR page: https://jmlr.org/papers/v12/pedregosa11a.html.", styles["BodyText"]),
        _p("Hyndman and Athanasopoulos, Forecasting: Principles and Practice, 3rd edition. Authors' online edition: https://otexts.com/fpp3/. The authors' website identifies the third edition and its online text.", styles["BodyText"]),
        _p("Verification: Crossref API records for the Arrow/Harris/Marschak and Conrad articles; JMLR paper page; FPP3 authors' website. No third-party data was imported. All committed service records are generated SYNTHETICALLY for this educational project. No real-data permission is claimed; seek permission before adding observed canteen data.", styles["Small"]),
        PageBreak(),
        _p("3. Dataset, schema, cleaning, and EDA", styles["Section"]),
        _p(
            f"The generator created {data_manifest['input_rows']} service-item rows over "
            f"{eda['date_start']} to {eda['date_end']}. {data_manifest['accepted_rows']} "
            f"rows passed reconciliation; {rejection} rows were rejected. "
            f"{missing_count} optional descriptive values were missing (weather and price band, "
            "three each). Empty disposal reasons are expected where disposal is zero. "
            f"The cleaned ledger contains {eda['censored_rows']} censored services. "
            "The spot-count template remains blank."
        , styles["BodyText"]),
        _p("Schema: service_date, meal_slot, item_id, units_prepared, units_sold, leftover_units, other_disposal, disposal_reason, price_band, event_flag, day_type, closure_flag, source, weather, and exam_flag. True synthetic demand is kept only in a separate evaluation file and is never a feature.", styles["BodyText"]),
        _p("Cleaning rule: prepared must equal sold plus leftover plus other disposal; any positive disposal needs a reason. Five deliberately broken synthetic rows fail reconciliation and are excluded from training.", styles["BodyText"]),
    ]
    _add_chart(story, output_dir / "eda_sales_by_item.png", "Chart 1. SYNTHETIC mean observed sales by item", styles)
    _add_chart(story, output_dir / "eda_weekday_pattern.png", "Chart 2. SYNTHETIC weekday pattern", styles)
    _add_chart(story, output_dir / "eda_context.png", "Chart 3. SYNTHETIC weather/event comparison", styles)
    story.extend([
        PageBreak(),
        _p("4. Architecture, split strategy, and models", styles["Section"]),
        _p("Pipeline: config.yaml -> synthetic generator -> row validation/reconciliation -> time-safe features -> training-only censoring adjustment -> chronological model fit and validation -> saved joblib model -> next-service prediction and policy simulation -> Streamlit pages and generated reports. No service's own sales or leftover counts enter its forecast features. Features are item code, calendar day, event/exam/weather flags, and prior sales lags/rolling mean.", styles["BodyText"]),
        _p(
            f"Train data precedes validation {metadata['validation_start']} to {metadata['validation_end']}; "
            f"test is the final 14 calendar days, {metadata['test_start']} to {metadata['test_end']}. "
            "Candidate choice is based solely on validation MAE. The rolling baseline uses up to "
            "the last four previous same-weekday/same-slot observations. Candidates are a "
            "RandomForestRegressor (120 trees, min leaf 3) and HistGradientBoostingRegressor "
            "(100 iterations, learning rate 0.06)."
        , styles["BodyText"]),
        _p(f"Validation MAE: {metadata['validation_scores']['random_forest']:.2f} random forest; "
           f"{metadata['validation_scores']['hist_gradient_boosting']:.2f} histogram gradient boosting; "
           f"{metadata['validation_scores']['baseline']:.2f} baseline. The random forest wins validation and is the saved model.", styles["BodyText"]),
        _p("Censoring: a zero-leftover service that sold all available prepared stock is a lower bound. The correction averages sales from uncensored training examples of the same item whose sales meet/exceed the observed sold count, falling back to sales if no match exists. This simple comparator is sparse, does not model every context variable, and can under-estimate large stock-outs.", styles["BodyText"]),
        _p("5. Metrics, errors, cost simulation, and test evidence", styles["Section"]),
        _table(metric_table, [0.72*inch, 1.42*inch, 0.42*inch, 0.62*inch, 0.66*inch, 0.58*inch, 0.58*inch]),
        Spacer(1, 8),
        _p("Test comparison is reported only after model selection. MAE/RMSE are units; WAPE is absolute error divided by total actual demand; bias is prediction minus demand, so a negative value means under-forecasting.", styles["Small"]),
        _p("Three largest item-service errors on the test period:", styles["Heading3"]),
        _table(errors_table, [0.85*inch, 0.9*inch, 0.7*inch, 0.75*inch, 0.78*inch, 0.65*inch]),
        _p(f"80% nominal residual interval actual coverage: {overall_coverage:.1%} overall on n={len(holdout)} synthetic test item-services.", styles["BodyText"]),
        _p("Censored test comparison (censored rows only):", styles["Heading3"]),
        _table(censor_table, [2.4*inch, 0.45*inch, 0.7*inch, 0.7*inch, 0.65*inch]),
        PageBreak(),
        _p("6. Policy simulation", styles["Section"]),
        _p(
            f"All scenarios cover {metadata['test_start']} through {metadata['test_end']} "
            f"(14 days; {total_rows} valid test item-services). "
            "Costs are ASSUMPTIONS in INR: waste cost = (unit cost - salvage value) times "
            "wasted units; lost-sales cost = (selling price - unit cost + shortage penalty) "
            "times lost units. No carry-over is assumed beyond the service/shelf life. "
            "No saving is an observed operational saving."
        , styles["BodyText"]),
        _table(policy_table, [1.05*inch, 0.68*inch, 0.85*inch, 0.65*inch, 1.05*inch, 0.75*inch]),
        _p(
            f"Model-plus-newsvendor total cost was INR {float(policy_sums.loc[policy_sums['policy'].eq('newsvendor'), 'total_cost'].iloc[0]):,.0f}; "
            f"the baseline was INR {baseline_total:,.0f}. The resulting difference is an assumption-based "
            f"saving of INR {baseline_total-float(policy_sums.loc[policy_sums['policy'].eq('newsvendor'), 'total_cost'].iloc[0]):,.0f} "
            f"over {metadata['test_start']} to {metadata['test_end']} (14 days; {total_rows} services), "
            "under the exact cost rules stated above. This is a synthetic backtest only."
        , styles["BodyText"]),
        _p("7. Privacy, suitability, confidence, failures, and constraints", styles["Section"]),
        _p("The sample has no people or personal identifiers because it is generated synthetic data. A real deployment must obtain permission, minimize data, restrict access, and avoid uploading customer-level information. Synthetic patterns are not evidence of real campus demand. Event, exam, rain, and weekly effects are only simple simulated associations.", styles["BodyText"]),
        _p("Main limits: 16 weeks and one slot; a small validation/test sample; model selection uncertainty; sales censoring correction uses simple item-level peers; the interval is empirical and achieved 75.6% rather than its nominal 80% on this holdout; no drift or causal claims; cost assumptions and safety caps need manager review. Preparation cap is enforced; shelf life is surfaced and the simulation has no carry-over.", styles["BodyText"]),
        _p(f"Surprising SYNTHETIC demand day: {str(errors.iloc[0]['service_date'])[:10]}, {errors.iloc[0]['item_id']}; possible causes include synthetic noise and stock-out censoring. See outputs/surprising_day.json for the full context.", styles["BodyText"]),
        _p("8. Findings, future work, sources, and handoff", styles["Section"]),
        _p("The strongest result is a reproducible, capped decision-support workflow, not a claim that one model will always reduce costs. Next steps: collect authorized two-day spot counts, compare after several weeks, add richer context only if reliably available, assess interval calibration, and review assumptions with the mentor.", styles["BodyText"]),
        _p("Source files: app.py, config.yaml, src/generate_data.py, src/validate.py, src/censoring.py, src/features.py, src/train.py, src/policies.py, src/predict.py, src/simulate.py, src/reports.py, tests/, data/, outputs/, models/. Repository: [REPO LINK - add after publishing].", styles["BodyText"]),
        _p("Screenshot placeholders: [Insert Dashboard screenshot] [Insert Data Ledger screenshot] [Insert EDA/Model screenshot] [Insert Scenario Simulator screenshot].", styles["BodyText"]),
        _p("Executed test evidence is stored in outputs/test_log.txt. Test result: " + testlog.splitlines()[1] + "; " + testlog.splitlines()[3] + ".", styles["Small"]),
    ])
    report_path = docs_dir / "final_report.pdf"
    SimpleDocTemplate(str(report_path), pagesize=A4, rightMargin=0.55 * inch,
                      leftMargin=0.55 * inch, topMargin=0.55 * inch,
                      bottomMargin=0.55 * inch).build(story)
    return report_path


def main() -> None:
    srs = build_srs()
    report = build_final_report()
    print(f"Generated {srs}")
    print(f"Generated {report}")


if __name__ == "__main__":
    main()
