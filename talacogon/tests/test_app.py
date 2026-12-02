"""
Tests for the dashboard.  Run from the project folder with:   python -m pytest tests -v

Part A (plain Python): data cleaning, models, clusters, SSRI, What-If, PDF and Excel.
Part B (Streamlit AppTest): opens all 6 pages with demo data, with changed filters,
        with an uploaded file (the template filled with demo data), and with an
        uploaded file that is missing the optional columns.
Part B is skipped automatically if Streamlit is not installed.
"""
import io
import os
import py_compile
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import data_utils as du  # noqa: E402
import insights as ins  # noqa: E402
import models as mdl  # noqa: E402
import report as rpt  # noqa: E402

PAGES = ["Figure 1. Data Exploration", "Figure 2. Data Mining Analysis", "Figure 3. Interactive Visualization",
         "Figure 4. Interpretation and Insights", "Figure 5. Decision Support", "Figure 6. Reporting"]
FILES = ["app.py", "data_utils.py", "models.py", "insights.py", "report.py", "pages.py"]


def filled_template_csv() -> bytes:
    """The blank template filled with the demo data."""
    tmpl = pd.read_csv(os.path.join(ROOT, "data", "template.csv"))
    demo = du.generate_demo_data(42)
    return demo[list(tmpl.columns)].to_csv(index=False).encode("utf-8")


# ----------------------------- Part A -------------------------------------
@pytest.mark.parametrize("name", FILES)
def test_py_compile(name):
    py_compile.compile(os.path.join(ROOT, name), doraise=True)


def test_demo_data_shape_and_missing():
    raw = du.generate_demo_data(42)
    assert raw["barangay"].nunique() == 16 and raw["year"].min() == 2014 and raw["year"].max() == 2024
    assert 0.005 < raw.drop(columns=["year", "barangay"]).isna().mean().mean() < 0.04   # about 2% on purpose
    df, q = du.prepare_dataset(raw)
    assert q["cells_filled"] > 0 and abs(df.loc[df.year == 2024, "total_population"].sum() - 37744) < 400


def test_cleaning_edge_cases():
    raw = pd.DataFrame({"Year": [2020, 2020, 2021], "Barangay": [" culi ", "CULI", "Culi"], "seniors_60plus": [10, 10, "x"]})
    df, q = du.clean_data(raw)
    assert list(df["barangay"].unique()) == ["Culi"] and q["duplicates_dropped"] >= 1
    with pytest.raises(ValueError):
        du.clean_data(pd.DataFrame({"year": [2020]}))        # required column missing
    with pytest.raises(ValueError):
        du.clean_data(pd.DataFrame(columns=du.COLUMNS))      # header only


def test_safe_divide_has_no_inf():
    out = du.safe_divide([1, 2, 3], [0, np.nan, 2])
    assert np.isfinite(out.dropna()).all() and out.isna().sum() == 2


def test_forecast_never_negative_and_ordered():
    res = mdl.forecast_series((2018, 2019, 2020, 2021, 2022, 2023, 2024), (5, 4, 3, 2, 1, 0, 0), 5)
    assert res["ok"]
    f = res["forecast"]
    assert (f[["forecast", "lo80", "hi80", "lo95", "hi95"]] >= 0).all().all()
    assert (f["lo95"] <= f["lo80"]).all() and (f["hi80"] <= f["hi95"]).all()


def test_short_series_warns():
    res = mdl.forecast_series((2022, 2023, 2024), (100, 110, 121), 3)
    assert res["ok"] and res["short"] and any("hort series" in m for m in res["messages"])


def test_metrics_handle_zero():
    m = mdl.compute_metrics([0, 0], [1, 1])
    assert np.isnan(m["MAPE"]) and m["MAE"] == 1


def test_kmeans_and_small_k():
    df, _ = du.load_demo()
    cl = mdl.compute_clusters(df, 2024)
    assert cl["ok"] and 2 <= cl["chosen_k"] <= 6
    assert not mdl.compute_clusters(df[df.barangay.isin(["Culi", "Labnig"])], 2024)["ok"]   # fewer than 3 barangays
    assert mdl.compute_clusters(df[df.barangay.isin(df.barangay.unique()[:4])], 2024, 6)["chosen_k"] <= 3


def test_ssri_and_whatif():
    df, _ = du.load_demo()
    fcs = ins.decision_forecasts(df, 3)
    base = ins.planner_base(df, fcs, 2027, list(ins.REQUEST_TYPES.values()))
    inputs = ins.ssri_inputs(df, fcs["seniors_60plus"], 2027)
    table, w, _ = ins.compute_ssri(inputs, {"growth": 3, "unmet": 3, "gap": 3, "vuln": 3})
    assert abs(sum(w.values()) - 100) < 1e-6 and table["ssri"].between(0, 100).all()
    out = ins.what_if(base, ins.default_assumptions(df))
    assert "TOTAL" in out.index and out.loc["TOTAL", "Staff needed"] > 0


@pytest.mark.parametrize("rtype", rpt.REPORT_TYPES)
def test_reports_non_empty(rtype):
    df, _ = du.load_demo()
    doc = rpt.build_report(df, rtype, 2014, 2024, "Culi" if rtype == "Barangay profile" else None, 3, True, [{"Scenario": "S1"}])
    pdf, xlsx = rpt.make_pdf(doc), rpt.make_excel(doc)
    assert pdf[:5] == b"%PDF-" and len(pdf) > 2000 and len(xlsx) > 2000
    assert du.DEMO_BANNER in str(doc["demo_banner"]) and ins.DISCLAIMER == doc["disclaimer"]


def test_report_with_only_required_columns():
    raw = du.generate_demo_data(42)[["year", "barangay", "seniors_60plus"]]
    df, _ = du.prepare_dataset(raw)
    doc = rpt.build_report(df, "Municipal summary", 2014, 2024, None, 3, False)
    assert len(rpt.make_pdf(doc)) > 2000 and len(rpt.make_excel(doc)) > 2000


# ----------------------------- Part B -------------------------------------
def _apptest():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    return AppTest


def _open(AppTest, page, **state):
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=240)
    for k, v in state.items():
        at.session_state[k] = v
    at.session_state["nav_page"] = page
    return at.run()


@pytest.mark.parametrize("page", PAGES)
def test_pages_with_demo_data(page):
    at = _open(_apptest(), page)
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("page", PAGES)
def test_pages_with_changed_filters(page):
    state = {"w_years": (2018, 2022), "w_barangays": ["Culi", "Labnig", "Zamora"]}
    at = _open(_apptest(), page, **state)
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("page", PAGES)
def test_pages_with_empty_and_single_filters(page):
    AppTest = _apptest()
    for state in ({"w_barangays": []}, {"w_barangays": ["Culi"]}, {"w_years": (2020, 2020)}):
        at = _open(AppTest, page, **state)
        assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("page", PAGES)
def test_pages_with_uploaded_template(page):
    at = _open(_apptest(), page, data_mode="Upload CSV or XLSX", _test_upload=(filled_template_csv(), "filled_template.csv"))
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("page", PAGES)
def test_pages_with_missing_optional_columns(page):
    minimal = du.generate_demo_data(42)[["year", "barangay", "seniors_60plus"]].to_csv(index=False).encode("utf-8")
    at = _open(_apptest(), page, data_mode="Upload CSV or XLSX", _test_upload=(minimal, "minimal.csv"))
    assert not at.exception, [e.value for e in at.exception]


def test_invalid_upload_shows_friendly_error():
    at = _open(_apptest(), PAGES[0], data_mode="Upload CSV or XLSX", _test_upload=(b"foo,bar\n1,2\n", "bad.csv"))
    assert not at.exception
