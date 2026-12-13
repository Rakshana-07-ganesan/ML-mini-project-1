import pandas as pd
from streamlit.testing.v1 import AppTest

from src.config import ROOT
from src.validate import REQUIRED_COLUMNS, sample_upload_csv, validate_schema


def _sample_frame() -> pd.DataFrame:
    history = pd.read_csv(ROOT / "data" / "processed" / "services_clean.csv")
    return history.loc[:, REQUIRED_COLUMNS].head(6).copy()


def _upload_app(csv_bytes: bytes) -> AppTest:
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    app.sidebar.radio[0].set_value("Holdout upload").run()
    app.file_uploader[0].set_value(
        ("test_upload.csv", csv_bytes, "text/csv")
    ).run()
    return app


def test_missing_exam_flag_lists_column_and_stops_cleanly():
    frame = _sample_frame().drop(columns=["exam_flag"])
    app = _upload_app(frame.to_csv(index=False).encode("utf-8"))
    assert any("Missing required columns: exam_flag" in error.value for error in app.error)
    assert not app.exception


def test_unknown_item_id_shows_clear_error_without_traceback():
    frame = _sample_frame()
    frame.loc[0, "item_id"] = "not_configured"
    app = _upload_app(frame.to_csv(index=False).encode("utf-8"))
    assert any("Unknown item id(s): not_configured" in error.value for error in app.error)
    assert not app.exception


def test_bad_unit_values_show_clear_error_without_traceback():
    frame = _sample_frame()
    frame["units_sold"] = frame["units_sold"].astype(object)
    frame.loc[0, "units_sold"] = "not-a-number"
    app = _upload_app(frame.to_csv(index=False).encode("utf-8"))
    assert any("units_sold contains missing or non-numeric values" in error.value
               for error in app.error)
    assert not app.exception


def test_bad_flags_show_clear_error_without_traceback():
    frame = _sample_frame()
    frame.loc[0, "exam_flag"] = 2
    app = _upload_app(frame.to_csv(index=False).encode("utf-8"))
    assert any("exam_flag must contain only 0 or 1" in error.value
               for error in app.error)
    assert not app.exception


def test_bad_reconciliation_shows_row_error_without_traceback():
    frame = _sample_frame()
    frame.loc[0, "leftover_units"] += 1
    app = _upload_app(frame.to_csv(index=False).encode("utf-8"))
    assert any("fail reconciliation or disposal-reason checks" in error.value
               for error in app.error)
    assert not app.exception


def test_sample_download_matches_required_upload_schema_and_is_valid():
    sample = pd.read_csv(pd.io.common.BytesIO(sample_upload_csv(_sample_frame())))
    assert list(sample.columns) == REQUIRED_COLUMNS
    assert validate_schema(sample) == []
    assert sample["source"].eq("SYNTHETIC SAMPLE").all()


def test_upload_page_offers_downloadable_sample():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    app.sidebar.radio[0].set_value("Holdout upload").run()
    assert any(button.label == "Download sample holdout CSV"
               for button in app.get("download_button"))
    assert not app.exception
