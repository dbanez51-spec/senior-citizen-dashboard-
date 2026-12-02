"""
data_utils.py
-------------
Everything about DATA: the demo data generator, file loading, cleaning,
and the derived columns (senior share, growth rate, and so on).

Privacy note: the app only uses AGGREGATED data (one row per barangay per
year). No names, addresses, or personal records (Data Privacy Act, RA 10173).
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# A tiny helper so this file also works when Streamlit is not installed
# (for example when we test the logic from a plain Python script).
# ---------------------------------------------------------------------------
try:
    import streamlit as st

    cache_data = st.cache_data(show_spinner=False)
except ImportError:  # pragma: no cover - only used outside Streamlit

    def cache_data(func=None, **_kwargs):
        """Fallback: do nothing (no caching)."""
        if func is None:
            return lambda f: f
        return func


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BARANGAYS = [
    "Batucan", "BuenaGracia", "Causwagan", "Culi", "Del Monte",
    "Desamparados", "La Flora", "Labnig", "Maharlika", "Marbon",
    "Sabang Gibung", "San Agustin (Poblacion)", "San Isidro (Poblacion)",
    "San Nicolas (Poblacion)", "Zamora", "Zillovia",
]

COLUMNS = [
    "record_id", "year", "barangay", "total_population", "households",
    "seniors_60plus", "seniors_60_69", "seniors_70_79", "seniors_80plus",
    "male_seniors", "female_seniors", "osca_registered", "osca_id",
    "pension_recipients", "indigent_identified", "indigent_awaiting_pension",
    "medical_requests", "burial_requests", "financial_requests",
    "assistance_amount_php", "health_consultations", "programs_held",
    "participants", "living_alone", "with_disability",
]
# The proposal text says "29 columns" but lists 25 names. We use the 25 listed
# names; the 4 derived columns below make 29 in total once the app adds them.
DERIVED_COLUMNS = [
    "senior_share_pct", "growth_rate_pct", "pension_coverage_pct",
    "assistance_per_senior_php",
]
REQUIRED = ["year", "barangay", "seniors_60plus"]

# Columns that are never filled or interpolated (they are labels, not data)
ID_COLUMNS = ["record_id", "year", "barangay"]

DEMO_BANNER = "DEMO DATA - synthetic, not real Talacogon records"
PRIVACY_NOTE = (
    "Privacy: this dashboard uses aggregated data only (one row per barangay "
    "per year). It holds no names, addresses, or personal records, in line "
    "with the Data Privacy Act of 2012 (RA 10173)."
)

# Plain-language names for indicators (used in menus and charts)
LABELS = {
    "seniors_60plus": "Seniors (60 and over)",
    "seniors_60_69": "Seniors aged 60-69",
    "seniors_70_79": "Seniors aged 70-79",
    "seniors_80plus": "Seniors aged 80+",
    "total_population": "Total population",
    "households": "Households",
    "male_seniors": "Male seniors",
    "female_seniors": "Female seniors",
    "osca_registered": "OSCA registered",
    "osca_id": "OSCA ID holders",
    "pension_recipients": "Pension recipients",
    "indigent_identified": "Indigent seniors identified",
    "indigent_awaiting_pension": "Indigent seniors awaiting pension",
    "medical_requests": "Medical requests",
    "burial_requests": "Burial requests",
    "financial_requests": "Financial requests",
    "assistance_amount_php": "Assistance amount (PHP)",
    "health_consultations": "Health consultations",
    "programs_held": "Programs held",
    "participants": "Program participants",
    "living_alone": "Seniors living alone",
    "with_disability": "Seniors with disability",
    "senior_share_pct": "Senior share of population (%)",
    "growth_rate_pct": "Yearly growth of seniors (%)",
    "pension_coverage_pct": "Pension coverage (%)",
    "assistance_per_senior_php": "Assistance per senior (PHP)",
    "living_alone_share_pct": "Living alone (% of seniors)",
}


def label(col: str) -> str:
    """Return a friendly label for a column name."""
    return LABELS.get(col, col.replace("_", " ").capitalize())


# ---------------------------------------------------------------------------
# Small safe helpers
# ---------------------------------------------------------------------------
def safe_divide(a, b):
    """Divide a by b and return NaN (not an error or infinity) when b is 0/NaN."""
    a = pd.to_numeric(pd.Series(a), errors="coerce").astype(float)
    b = pd.to_numeric(pd.Series(b), errors="coerce").astype(float)
    b = b.where(b != 0)  # zero -> NaN
    out = a / b
    return out.replace([np.inf, -np.inf], np.nan)


def has_col(df: pd.DataFrame | None, col: str) -> bool:
    """True when the column exists AND has at least one real value."""
    return df is not None and col in df.columns and df[col].notna().any()


# ---------------------------------------------------------------------------
# 1) DEMO DATA (synthetic, seed 42)
# ---------------------------------------------------------------------------
@cache_data
def generate_demo_data(seed: int = 42) -> pd.DataFrame:
    """
    Make synthetic data for 16 barangays, 2014 to 2024.
    The 2024 municipal population is scaled to about 37,744.
    About 2% of the numbers are removed on purpose, so the missing-value
    chart and the cleaning step have something to show.
    """
    rng = np.random.default_rng(seed)
    years = list(range(2014, 2025))
    n_b = len(BARANGAYS)

    # Each barangay gets its own size, growth speed and "character"
    weights = rng.uniform(0.6, 1.8, n_b)
    weights = weights / weights.sum()
    pop_2024 = weights * 37744
    pop_growth = rng.uniform(0.006, 0.018, n_b)          # yearly population growth
    base_share = rng.uniform(0.062, 0.095, n_b)          # senior share in 2014
    share_speed = rng.uniform(0.0012, 0.0042, n_b)       # share rises each year
    base_cov = rng.uniform(0.45, 0.80, n_b)              # pension coverage in 2014
    cov_speed = rng.uniform(0.002, 0.020, n_b)
    alone_rate = rng.uniform(0.05, 0.14, n_b)
    disab_rate = rng.uniform(0.07, 0.16, n_b)
    indigent_rate = rng.uniform(0.28, 0.55, n_b)

    rows = []
    rid = 1
    for i, name in enumerate(BARANGAYS):
        for y in years:
            t = y - 2014
            back = 2024 - y
            pop = pop_2024[i] / ((1 + pop_growth[i]) ** back)
            pop *= rng.normal(1.0, 0.004)
            share = base_share[i] + share_speed[i] * t + rng.normal(0, 0.0015)
            seniors = max(20, int(round(pop * share)))
            s60, s70 = int(round(seniors * rng.uniform(0.52, 0.58))), int(round(seniors * rng.uniform(0.29, 0.33)))
            s80 = max(0, seniors - s60 - s70)
            male = int(round(seniors * rng.uniform(0.44, 0.48)))
            reg = int(round(seniors * min(0.97, 0.70 + 0.025 * t + rng.normal(0, 0.02))))
            osca_id = int(round(reg * rng.uniform(0.80, 0.92)))
            indigent = int(round(seniors * indigent_rate[i] * rng.uniform(0.95, 1.05)))
            cov = min(0.98, base_cov[i] + cov_speed[i] * t + rng.normal(0, 0.02))
            pension = int(round(indigent * cov))
            awaiting = max(0, indigent - pension)
            medical = rng.poisson(seniors * 0.060)
            burial = rng.poisson(seniors * 0.012)
            financial = rng.poisson(seniors * 0.035)
            amount = medical * rng.normal(3200, 150) + burial * rng.normal(5200, 200) + financial * rng.normal(2400, 120)
            consult = rng.poisson(seniors * 1.9)
            programs = rng.poisson(5 + seniors / 150)
            partic = int(round(programs * rng.uniform(18, 32)))
            alone = int(round(seniors * alone_rate[i] * rng.uniform(0.9, 1.1)))
            disab = int(round(seniors * disab_rate[i] * rng.uniform(0.9, 1.1)))
            rows.append({
                "record_id": rid, "year": y, "barangay": name,
                "total_population": int(round(pop)),
                "households": int(round(pop / rng.uniform(4.3, 4.9))),
                "seniors_60plus": seniors, "seniors_60_69": s60,
                "seniors_70_79": s70, "seniors_80plus": s80,
                "male_seniors": male, "female_seniors": seniors - male,
                "osca_registered": reg, "osca_id": osca_id,
                "pension_recipients": pension, "indigent_identified": indigent,
                "indigent_awaiting_pension": awaiting,
                "medical_requests": int(medical), "burial_requests": int(burial),
                "financial_requests": int(financial),
                "assistance_amount_php": float(round(amount, 2)),
                "health_consultations": int(consult), "programs_held": int(programs),
                "participants": partic, "living_alone": alone, "with_disability": disab,
            })
            rid += 1
    df = pd.DataFrame(rows, columns=COLUMNS)

    # Remove about 2% of the numbers on purpose (never year or barangay)
    data_cols = [c for c in COLUMNS if c not in ID_COLUMNS]
    df[data_cols] = df[data_cols].astype(float)
    mask = rng.random((len(df), len(data_cols))) < 0.02
    values = df[data_cols].to_numpy(copy=True)
    values[mask] = np.nan
    df[data_cols] = values
    return df


def template_csv_bytes() -> bytes:
    """A blank template (header row only) with every column."""
    return (",".join(COLUMNS) + "\n").encode("utf-8")


# ---------------------------------------------------------------------------
# 2) LOADING uploaded files
# ---------------------------------------------------------------------------
def read_uploaded(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    """Read an uploaded CSV or XLSX. Raises ValueError with a friendly message."""
    name = (file_name or "").lower()
    if not file_bytes:
        raise ValueError("The uploaded file is empty.")
    try:
        if name.endswith(".csv"):
            return pd.read_csv(io.BytesIO(file_bytes))
        if name.endswith(".xlsx") or name.endswith(".xlsm"):
            return pd.read_excel(io.BytesIO(file_bytes), engine="openpyxl")
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, ValueError, OSError, KeyError) as exc:
        raise ValueError(f"Could not read the file. Please check that it is a valid CSV or XLSX. ({exc})") from exc
    raise ValueError("Unsupported file type. Please upload a .csv or .xlsx file.")


# ---------------------------------------------------------------------------
# 3) CLEANING
# ---------------------------------------------------------------------------
def clean_data(raw: pd.DataFrame, max_gap: int = 3) -> tuple[pd.DataFrame, dict]:
    """
    Clean a raw table. Returns (clean_df, report).
    Raises ValueError (friendly text) when the data cannot be used.

    Steps: trim text, match barangay names (case-insensitive), drop duplicates,
    convert to numbers, count missing values, and fill SMALL gaps by
    interpolation inside each barangay series.
    """
    if raw is None or raw.empty:
        raise ValueError("The file has no data rows. Please fill in the template and upload again.")

    df = raw.copy()
    # Column names: trim, lower case, spaces -> underscores
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    df = df.loc[:, ~pd.Index(df.columns).duplicated()]

    missing_req = [c for c in REQUIRED if c not in df.columns]
    if missing_req:
        raise ValueError(
            "Required column(s) missing: " + ", ".join(missing_req)
            + ". Only year, barangay and seniors_60plus are required."
        )

    report: dict = {"rows_in": int(len(df)), "notes": []}

    # Keep only known columns (extra columns are ignored, never shown)
    known = [c for c in COLUMNS if c in df.columns]
    ignored = [c for c in df.columns if c not in COLUMNS and c not in DERIVED_COLUMNS]
    if ignored:
        report["notes"].append("Ignored unknown columns: " + ", ".join(ignored[:8]) + ("..." if len(ignored) > 8 else "") + ".")
    df = df[known].copy()

    # Text: trim and match barangay names without caring about upper/lower case
    df["barangay"] = df["barangay"].astype("string").str.strip()
    df["barangay"] = df["barangay"].str.replace(r"\s+", " ", regex=True)
    lookup = {b.lower(): b for b in BARANGAYS}
    df["barangay"] = df["barangay"].apply(lambda s: lookup.get(str(s).lower(), s) if pd.notna(s) else s)
    unknown = sorted({b for b in df["barangay"].dropna().unique() if b not in BARANGAYS})
    if unknown:
        report["notes"].append("Barangay names not in the official list were kept as typed: " + ", ".join(unknown[:6]) + ".")

    # Numbers
    for col in [c for c in df.columns if c != "barangay"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)

    # Rows without a year or barangay cannot be used
    before = len(df)
    df = df.dropna(subset=["year", "barangay"])
    dropped_bad = before - len(df)
    if dropped_bad:
        report["notes"].append(f"Dropped {dropped_bad} row(s) with no year or no barangay.")
    if df.empty:
        raise ValueError("No usable rows: every row is missing a year or a barangay.")
    df["year"] = df["year"].round().astype(int)

    # Duplicates: same barangay and year -> keep the first one
    before = len(df)
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset=["barangay", "year"], keep="first")
    n_dup = before - len(df)
    report["duplicates_dropped"] = int(n_dup)
    if n_dup:
        report["notes"].append(f"Dropped {n_dup} duplicate row(s).")

    # Negative counts make no sense: treat them as missing
    data_cols = [c for c in df.columns if c not in ID_COLUMNS]
    neg = int((df[data_cols] < 0).sum().sum())
    if neg:
        df[data_cols] = df[data_cols].where(df[data_cols] >= 0)
        report["notes"].append(f"Set {neg} negative value(s) to missing.")

    df = df.sort_values(["barangay", "year"]).reset_index(drop=True)

    # Missing values BEFORE filling (this feeds the missing-value chart)
    miss_before = df[data_cols].isna().sum()
    report["missing_by_column"] = {c: int(v) for c, v in miss_before.items()}
    report["missing_total"] = int(miss_before.sum())
    report["cells_total"] = int(df[data_cols].size)

    # Fill small gaps by straight-line interpolation inside each barangay
    fill_cols = [c for c in data_cols if c != "record_id"]
    filled = df.groupby("barangay", group_keys=False)[fill_cols].transform(
        lambda s: s.interpolate(method="linear", limit=max_gap, limit_direction="both")
    )
    df[fill_cols] = filled
    # Counts are whole numbers, so round the filled values (money keeps 2 decimals)
    for c in fill_cols:
        df[c] = df[c].round(2 if c == "assistance_amount_php" else 0)
    miss_after = df[data_cols].isna().sum()
    report["cells_filled"] = int(miss_before.sum() - miss_after.sum())
    report["missing_after"] = int(miss_after.sum())

    # The main target must exist
    if df["seniors_60plus"].notna().sum() == 0:
        raise ValueError("The column seniors_60plus has no numbers. Please check the file.")

    # Gaps in years inside a barangay series (e.g., 2016 missing)
    gaps = 0
    for _, g in df.groupby("barangay"):
        ys = g["year"].to_numpy()
        if len(ys) > 1:
            gaps += int((ys.max() - ys.min() + 1) - len(ys))
    if gaps:
        report["notes"].append(f"{gaps} year(s) are missing inside some barangay series; the models fill them by straight-line interpolation.")

    report["missing_optional"] = [c for c in COLUMNS if c not in df.columns or df[c].isna().all()]
    report["rows_out"] = int(len(df))
    return df, report


# ---------------------------------------------------------------------------
# 4) DERIVED COLUMNS
# ---------------------------------------------------------------------------
def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Add senior share, growth rate, pension coverage, assistance per senior."""
    out = df.sort_values(["barangay", "year"]).reset_index(drop=True).copy()
    if "total_population" in out.columns:
        out["senior_share_pct"] = safe_divide(out["seniors_60plus"], out["total_population"]).to_numpy() * 100
    # Growth: yearly % change of seniors inside each barangay
    prev = out.groupby("barangay")["seniors_60plus"].shift(1)
    out["growth_rate_pct"] = (safe_divide(out["seniors_60plus"] - prev, prev).to_numpy()) * 100
    if "pension_recipients" in out.columns and "indigent_identified" in out.columns:
        out["pension_coverage_pct"] = safe_divide(out["pension_recipients"], out["indigent_identified"]).to_numpy() * 100
    if "assistance_amount_php" in out.columns:
        out["assistance_per_senior_php"] = safe_divide(out["assistance_amount_php"], out["seniors_60plus"]).to_numpy()
    if "living_alone" in out.columns:
        out["living_alone_share_pct"] = safe_divide(out["living_alone"], out["seniors_60plus"]).to_numpy() * 100
    return out.replace([np.inf, -np.inf], np.nan)


def prepare_dataset(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean and derive in one step. Returns (df, quality_report)."""
    clean, report = clean_data(raw)
    return add_derived(clean), report


@cache_data
def load_demo() -> tuple[pd.DataFrame, dict]:
    """Demo data, cleaned. Missing values are counted before they are filled."""
    return prepare_dataset(generate_demo_data(42))


@cache_data
def load_upload(file_bytes: bytes, file_name: str) -> tuple[pd.DataFrame, dict]:
    """Uploaded file, cleaned. Raises ValueError with a friendly message."""
    return prepare_dataset(read_uploaded(file_bytes, file_name))


# ---------------------------------------------------------------------------
# 5) SMALL AGGREGATION HELPERS used by several pages
# ---------------------------------------------------------------------------
SUM_COLS_EXCLUDE = {"record_id", "year", "barangay"}


def municipality_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Sum all count columns over barangays for each year, then recompute ratios."""
    count_cols = [c for c in df.columns if c not in SUM_COLS_EXCLUDE and c not in DERIVED_COLUMNS and c != "living_alone_share_pct"]
    tot = df.groupby("year")[count_cols].sum(min_count=1).reset_index()
    return add_derived(tot.assign(barangay="Municipality"))


def format_int(x) -> str:
    """Format a number with thousands separators; '-' when not available."""
    try:
        if x is None or pd.isna(x):
            return "-"
        return f"{int(round(float(x))):,}"
    except (TypeError, ValueError):
        return "-"


def format_num(x, digits: int = 1) -> str:
    """Format a decimal number; '-' when not available."""
    try:
        if x is None or pd.isna(x):
            return "-"
        return f"{float(x):,.{digits}f}"
    except (TypeError, ValueError):
        return "-"
