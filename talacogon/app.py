"""
app.py  -  Senior Citizen Population Growth Forecasting and Service Demand Planning
for Talacogon, Agusan del Sur (Time-Series Analysis dashboard).

Run with:  streamlit run app.py

This file only does the "frame": page setup, sidebar menu, data source,
the shared filter bar, and sending you to the chosen page.
"""
import streamlit as st

# set_page_config must be the FIRST Streamlit command
st.set_page_config(page_title="Talacogon Senior Citizen Forecasting", page_icon=None, layout="wide",
                   initial_sidebar_state="expanded")

import data_utils as du  # noqa: E402
import pages  # noqa: E402

CSS = """
<style>
html, body, [class*="st-"], .stMarkdown, p, li, label { font-size: 17px; }
h1 { font-size: 2.0rem; } h2 { font-size: 1.7rem; } h3 { font-size: 1.4rem; }
.stButton > button, .stDownloadButton > button { min-height: 3rem; font-size: 1.05rem; font-weight: 600; border-radius: 10px; }
[data-testid="stMetricValue"] { font-size: 1.7rem; color: #0B4F6C; }
[data-testid="stMetricLabel"] p { font-size: 1rem; }
.demo-banner { background:#B42318; color:#fff; padding:10px 16px; border-radius:8px; font-weight:700; font-size:1.05rem;
               text-align:center; margin-bottom:10px; }
table.rec { border-collapse: collapse; width: 100%; font-size: 0.95rem; }
table.rec th { background:#D5ECF2; text-align:left; padding:8px; border:1px solid #98A2B3; }
table.rec td { padding:8px; border:1px solid #CBD5DC; vertical-align: top; }
@media (max-width: 640px) { html, body, [class*="st-"] { font-size: 16px; } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar: menu + data source
# ---------------------------------------------------------------------------
st.sidebar.title("Senior Citizen Forecasting")
st.sidebar.caption("Talacogon, Agusan del Sur")
page = st.sidebar.radio("Menu", pages.PAGES, key="nav_page")

st.sidebar.divider()
st.sidebar.subheader("Data source")
MODES = ["Demo data (synthetic)", "Upload CSV or XLSX", "Blank template (CSV)"]
mode = st.sidebar.radio("Choose data", MODES, key="data_mode")

uploaded = None
if mode == MODES[1]:
    uploaded = st.sidebar.file_uploader("Upload a CSV or XLSX file", type=["csv", "xlsx"], key="uploader")
    st.sidebar.caption("Required columns: year, barangay, seniors_60plus. Other columns are optional.")
elif mode == MODES[2]:
    st.sidebar.download_button("Download blank template (CSV)", du.template_csv_bytes(), "template.csv", "text/csv",
                               key="dl_template", use_container_width=True)
    st.sidebar.caption("Fill it in, then choose 'Upload CSV or XLSX'. Until then, demo data is shown.")
st.sidebar.divider()
st.sidebar.caption(du.PRIVACY_NOTE)

# ---------------------------------------------------------------------------
# Load the data (cached). Any problem falls back to the demo data with a message.
# ---------------------------------------------------------------------------
df, quality, is_demo, data_name = None, None, True, "Demo data"
# (bytes, name) of the file to read. "_test_upload" is a hook used only by tests/test_app.py,
# because Streamlit's test tool cannot click the file uploader.
file_info = (uploaded.getvalue(), uploaded.name) if uploaded is not None else st.session_state.get("_test_upload")
if mode == MODES[1] and file_info:
    try:
        df, quality = du.load_upload(file_info[0], file_info[1])
        is_demo, data_name = False, file_info[1]
        st.sidebar.success(f"Loaded {quality['rows_out']} rows from {file_info[1]}.")
        if quality.get("cells_filled"):
            st.sidebar.info(f"{quality['cells_filled']} small gap(s) were filled by interpolation.")
    except ValueError as exc:
        st.sidebar.error(f"Could not use this file: {exc}")
if df is None:
    if mode == MODES[1] and not file_info:
        st.sidebar.info("No file yet: showing demo data.")
    df, quality = du.load_demo()

# ---------------------------------------------------------------------------
# Filter bar + chosen page
# ---------------------------------------------------------------------------
ctx = pages.build_context(df, quality, is_demo, data_name)
ROUTES = dict(zip(pages.PAGES, [pages.page_explore, pages.page_mining, pages.page_visual,
                                pages.page_insights, pages.page_decision, pages.page_reporting]))
ROUTES[page](ctx)
