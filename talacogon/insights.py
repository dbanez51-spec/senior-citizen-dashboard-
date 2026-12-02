"""
insights.py
-----------
Rule-based text ("Interpretation" boxes), the Senior Service Readiness Index
(SSRI), the What-If Planner, and recommended actions.

Important: every sentence here is built from a TEMPLATE plus numbers taken from
the loaded data. Nothing is hard-coded as a claim about Talacogon.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from data_utils import format_int, format_num, has_col, label, safe_divide
from models import AUTO, forecast_all_barangays

DISCLAIMER = (
    "This dashboard supports the judgment of officials. It does not replace the "
    "official eligibility rules for social pension or other benefits."
)
FORECAST_NOTE = "Forecasts are estimates, not certainties. Always read them together with their prediction range and error."

TIER_COLORS = {"High": "#B42318", "Medium": "#B54708", "Low": "#067647"}
TIER_SYMBOL = {"High": "▲", "Medium": "◆", "Low": "●"}  # triangle, diamond, circle (so colour is not the only clue)

SSRI_PARTS = {
    "growth": "Expected senior growth",
    "unmet": "Unmet pension need",
    "gap": "Pension coverage gap",
    "vuln": "Vulnerability",
}
DEFAULT_WEIGHTS = {"growth": 30, "unmet": 25, "gap": 25, "vuln": 20}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def pct_change(old, new):
    """Percent change from old to new (NaN when old is 0 or missing)."""
    try:
        if old is None or new is None or pd.isna(old) or pd.isna(new) or float(old) == 0:
            return np.nan
        return (float(new) - float(old)) / float(old) * 100
    except (TypeError, ValueError):
        return np.nan


def cagr(old, new, years):
    """Average yearly growth in % (compound)."""
    try:
        if years <= 0 or old is None or new is None or pd.isna(old) or pd.isna(new) or float(old) <= 0 or float(new) <= 0:
            return np.nan
        return ((float(new) / float(old)) ** (1 / years) - 1) * 100
    except (TypeError, ValueError, ZeroDivisionError):
        return np.nan


def tier_from_score(score) -> str:
    """High at 60 and above, Medium at 40 to 59.9, Low below 40."""
    if score is None or pd.isna(score):
        return "Low"
    return "High" if score >= 60 else ("Medium" if score >= 40 else "Low")


def badge_html(tier: str) -> str:
    """A coloured badge. It also has a symbol and a word, so it works without colour."""
    color = TIER_COLORS.get(tier, "#475467")
    sym = TIER_SYMBOL.get(tier, "")
    return (f'<span style="background:{color};color:#fff;padding:3px 12px;border-radius:14px;'
            f'font-weight:700;white-space:nowrap;">{sym} {tier}</span>')


# ---------------------------------------------------------------------------
# Figure 1: Data exploration
# ---------------------------------------------------------------------------
def explore_interpretation(df: pd.DataFrame, year: int, quality: dict) -> str:
    """Text for the data exploration page. `df` is already filtered by barangay and years."""
    if df.empty:
        return "There is no data for the current filters."
    snap = df[df["year"] == year]
    lines = []
    total = snap["seniors_60plus"].sum()
    line = f"In {year}, the {snap['barangay'].nunique()} selected barangay(s) have {format_int(total)} seniors (age 60 and over)"
    if has_col(snap, "total_population") and snap["total_population"].sum() > 0:
        line += f", about {format_num(total / snap['total_population'].sum() * 100)}% of their population"
    lines.append(line + ".")
    yearly = df.groupby("year")["seniors_60plus"].sum()
    if len(yearly) >= 2:
        y0, y1 = int(yearly.index.min()), int(yearly.index.max())
        g = cagr(yearly.iloc[0], yearly.iloc[-1], y1 - y0)
        lines.append(f"From {y0} to {y1}, the number of seniors changed from {format_int(yearly.iloc[0])} to {format_int(yearly.iloc[-1])} "
                     f"({format_num(pct_change(yearly.iloc[0], yearly.iloc[-1]))}%), about {format_num(g)}% per year.")
    else:
        lines.append("Only one year is selected, so no trend can be described.")
    if len(snap) > 1:
        top = snap.sort_values("seniors_60plus", ascending=False).iloc[0]
        lines.append(f"The barangay with the most seniors in {year} is {top['barangay']} ({format_int(top['seniors_60plus'])}).")
    if has_col(snap, "seniors_80plus") and total > 0:
        lines.append(f"Seniors aged 80 and over are {format_num(snap['seniors_80plus'].sum() / total * 100)}% of all seniors; they usually need the most care.")
    miss, cells = quality.get("missing_total", 0), max(quality.get("cells_total", 0), 1)
    lines.append(f"Data quality: {format_int(miss)} of {format_int(cells)} data cells ({format_num(miss / cells * 100)}%) were missing in the original data; "
                 f"{format_int(quality.get('cells_filled', 0))} were filled by interpolation.")
    return " ".join(lines)


def quality_notes(quality: dict, df: pd.DataFrame) -> list[str]:
    """Bullet points for the Data Quality notes box."""
    notes = [
        f"Rows read: {format_int(quality.get('rows_in'))}; rows kept after cleaning: {format_int(quality.get('rows_out'))}.",
        f"Duplicate rows removed: {format_int(quality.get('duplicates_dropped', 0))}.",
        f"Missing cells in the original data: {format_int(quality.get('missing_total', 0))}. Filled by interpolation: {format_int(quality.get('cells_filled', 0))}. "
        f"Still missing: {format_int(quality.get('missing_after', 0))}.",
    ]
    notes += quality.get("notes", [])
    absent = [label(c) for c in quality.get("missing_optional", []) if c not in ("record_id", "osca_id")]
    if absent:
        notes.append("Optional columns not in this data (related visuals are hidden): " + ", ".join(absent[:10]) + ("..." if len(absent) > 10 else "") + ".")
    n_years = df["year"].nunique() if not df.empty else 0
    if n_years < 6:
        notes.append(f"Only {n_years} year(s) of data: forecasts will use short-series methods and need extra caution.")
    return notes


# ---------------------------------------------------------------------------
# Figure 2: Data mining
# ---------------------------------------------------------------------------
def forecast_interpretation(res: dict, target: str, scope: str) -> str:
    """Plain-language reading of one forecast result (from models.forecast_series)."""
    if not res or not res.get("ok"):
        return "No forecast could be made for this selection."
    f, hist, used = res["forecast"], res["hist"], res["used"]
    last_y, last_v = int(hist["year"].iloc[-1]), hist["value"].iloc[-1]
    end = f.iloc[-1]
    name = label(target).lower()
    text = (f"Using the {used} model, {name} for {scope} is expected to go from {format_int(last_v)} in {last_y} to "
            f"{format_int(end['forecast'])} in {int(end['year'])} (95% range: {format_int(end['lo95'])} to {format_int(end['hi95'])}; "
            f"80% range: {format_int(end['lo80'])} to {format_int(end['hi80'])}), a change of {format_num(pct_change(last_v, end['forecast']))}%.")
    met = res["models"][used]["metrics"]
    if not np.isnan(met["RMSE"]):
        text += (f" On the last years held back for testing, this model's errors were MAE {format_num(met['MAE'])}, "
                 f"RMSE {format_num(met['RMSE'])}, MAPE {format_num(met['MAPE'])}%.")
        if not np.isnan(met["MAPE"]):
            m = met["MAPE"]
            text += " That is a " + ("small" if m < 5 else "moderate" if m < 15 else "large") + " average error, so the forecast should be read " + \
                    ("as fairly reliable." if m < 5 else "with some care." if m < 15 else "with strong caution.")
    else:
        text += " Errors could not be measured because the series is too short."
    if res.get("recommended") and res["recommended"] != used:
        text += f" Note: {res['recommended']} had the lowest test error, but you selected {used}."
    return text + " " + FORECAST_NOTE


def cluster_interpretation(cl: dict) -> str:
    """Plain-language reading of the K-Means result."""
    if not cl or not cl.get("ok"):
        return cl.get("msg", "Clustering is not available for this selection.") if cl else "Clustering is not available."
    kt = cl["k_table"]
    row = kt[kt["k"] == cl["chosen_k"]].iloc[0]
    sil = row["silhouette"]
    quality = "no score" if pd.isna(sil) else ("strong" if sil > 0.5 else "fair" if sil > 0.25 else "weak")
    sizes = ", ".join(f"{r['cluster_name']} ({r['size']})" for _, r in cl["summary"].iterrows())
    text = (f"K-Means grouped {cl['n_barangays']} barangays into {cl['chosen_k']} clusters (best silhouette at k = {cl['best_k']}). "
            f"The silhouette score is {format_num(sil, 2)} ({quality} separation) and the Davies-Bouldin index is {format_num(row['davies_bouldin'], 2)} (lower is better). "
            f"Groups: {sizes}.")
    if quality == "weak":
        text += " Because the separation is weak, treat the groups as a rough guide, not firm categories."
    return text + " " + " ".join(cl.get("notes", []))


# ---------------------------------------------------------------------------
# Figure 3 and 4: ranking, clusters, growth
# ---------------------------------------------------------------------------
def ranking_interpretation(snap: pd.DataFrame, metric: str, year: int) -> str:
    """Text for the ranking chart."""
    d = snap.dropna(subset=[metric])
    if d.empty:
        return "There are no values to rank for the current filters."
    d = d.sort_values(metric, ascending=False)
    hi, lo = d.iloc[0], d.iloc[-1]
    text = f"In {year}, by {label(metric).lower()}, {hi['barangay']} ranks first ({format_num(hi[metric])}) "
    if len(d) > 1:
        text += f"and {lo['barangay']} ranks last ({format_num(lo[metric])}); the municipal-level average of the selected barangays is {format_num(d[metric].mean())}."
    else:
        text += "(only one barangay is selected)."
    return text


def comparison_interpretation(df: pd.DataFrame, barangays: list, y1: int, y2: int, col: str) -> str:
    """Text for the side-by-side comparison."""
    if len(barangays) < 2 or y1 == y2:
        return "Pick at least 2 barangays and 2 different years to see a comparison."
    a = df[(df["year"] == y1) & df["barangay"].isin(barangays)].set_index("barangay")[col]
    b = df[(df["year"] == y2) & df["barangay"].isin(barangays)].set_index("barangay")[col]
    ch = (b - a).dropna()
    if ch.empty:
        return "There is no data for these barangays in both years."
    up, down = ch.idxmax(), ch.idxmin()
    return (f"Between {y1} and {y2}, {label(col).lower()} changed most in {up} ({format_num(ch[up], 1)}) "
            f"and least in {down} ({format_num(ch[down], 1)}).")


def fastest_growing(df: pd.DataFrame, year: int, n: int = 5, window: int = 3) -> pd.DataFrame:
    """Top n barangays by average yearly growth of seniors over the last `window` years up to `year`."""
    d = df[(df["year"] <= year) & (df["year"] > year - window)]
    if d.empty or "growth_rate_pct" not in d:
        return pd.DataFrame(columns=["barangay", "avg_growth_pct", "seniors", "added"])
    g = d.groupby("barangay")["growth_rate_pct"].mean().dropna()
    cur = df[df["year"] == year].set_index("barangay")["seniors_60plus"]
    old = df[df["year"] == year - window].set_index("barangay")["seniors_60plus"]
    out = pd.DataFrame({"avg_growth_pct": g}).join(cur.rename("seniors"))
    out["added"] = out["seniors"] - old.reindex(out.index)
    return out.sort_values("avg_growth_pct", ascending=False).head(n).reset_index()


def trend_summary_text(df: pd.DataFrame) -> str:
    """Whole-municipality trend sentence set (df = all barangays, any year range)."""
    yearly = df.groupby("year")["seniors_60plus"].sum()
    if len(yearly) < 2:
        return "Only one year of data is available, so no trend can be described."
    y0, y1 = int(yearly.index.min()), int(yearly.index.max())
    g = cagr(yearly.iloc[0], yearly.iloc[-1], y1 - y0)
    text = (f"Seniors in the municipality changed from {format_int(yearly.iloc[0])} in {y0} to {format_int(yearly.iloc[-1])} in {y1}, "
            f"about {format_num(g)}% per year.")
    if len(yearly) >= 6:
        half = len(yearly) // 2
        early = cagr(yearly.iloc[0], yearly.iloc[half], half)
        late = cagr(yearly.iloc[half], yearly.iloc[-1], len(yearly) - 1 - half)
        if not (pd.isna(early) or pd.isna(late)):
            word = "faster" if late > early + 0.3 else "slower" if late < early - 0.3 else "about the same pace"
            text += f" Growth in the later half ({format_num(late)}% per year) is {word} than in the earlier half ({format_num(early)}% per year)." \
                if word != "about the same pace" else f" Growth in the later half ({format_num(late)}% per year) is about the same pace as in the earlier half ({format_num(early)}% per year)."
    return text


def cluster_meaning(row: dict, overall: dict) -> str:
    """What a cluster means: compare each of its averages with the all-barangay average."""
    parts, advice = [], []
    spec = [
        ("senior_share_pct", "senior share", "higher", "lower"),
        ("growth_rate_pct", "yearly growth", "faster", "slower"),
        ("pension_coverage_pct", "pension coverage", "higher", "lower"),
        ("living_alone_share_pct", "share living alone", "higher", "lower"),
    ]
    for key, nm, up, down in spec:
        v, o = row.get(key), overall.get(key)
        if v is None or o is None or pd.isna(v) or pd.isna(o):
            continue
        diff = v - o
        if abs(diff) < 0.05 * max(abs(o), 1):
            parts.append(f"{nm} is about average ({format_num(v)}%)")
        else:
            parts.append(f"{nm} is {up if diff > 0 else down} than average ({format_num(v)}% vs {format_num(o)}%)")
        if key == "growth_rate_pct" and diff > 0.05 * max(abs(o), 1):
            advice.append("plan ahead for more seniors")
        if key == "pension_coverage_pct" and diff < -0.05 * max(abs(o), 1):
            advice.append("check pension enrolment and the waiting list")
        if key == "living_alone_share_pct" and diff > 0.05 * max(abs(o), 1):
            advice.append("consider outreach and home visits")
    text = "In these barangays, " + "; ".join(parts) + "." if parts else "Not enough measures to describe this group."
    if advice:
        text += " Possible focus: " + ", ".join(advice) + "."
    return text


# ---------------------------------------------------------------------------
# Figure 5: SSRI
# ---------------------------------------------------------------------------
def normalize_weights(weights: dict, parts: list) -> dict:
    """Make the weights of the available parts add up to 100."""
    w = {p: max(float(weights.get(p, 0)), 0.0) for p in parts}
    total = sum(w.values())
    if total <= 0:
        return {p: 100.0 / len(parts) for p in parts} if parts else {}
    return {p: v / total * 100 for p, v in w.items()}


def _minmax_100(s: pd.Series) -> pd.Series:
    """Scale to 0-100 (smallest = 0, largest = 100). A constant column gets a neutral 50."""
    s = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)
    lo, hi = s.min(), s.max()
    if pd.isna(lo) or pd.isna(hi) or hi == lo:
        return pd.Series(50.0, index=s.index)
    out = (s - lo) / (hi - lo) * 100
    return out.fillna(out.mean())


def ssri_inputs(df: pd.DataFrame, fc_seniors: pd.DataFrame, fyear: int) -> pd.DataFrame:
    """
    Raw ingredients per barangay for the SSRI.
    df         : all barangays, with derived columns
    fc_seniors : long forecast table (barangay, year, forecast)
    fyear      : the forecast year
    """
    last_year = int(df["year"].max())
    last = df[df["year"] == last_year].set_index("barangay")
    t = pd.DataFrame(index=last.index)
    t["seniors_last"] = last["seniors_60plus"]
    exp = fc_seniors[fc_seniors["year"] == fyear].set_index("barangay")["forecast"] if not fc_seniors.empty else pd.Series(dtype=float)
    t["seniors_expected"] = exp.reindex(t.index).fillna(t["seniors_last"])  # no forecast -> keep last count
    t["growth_pct"] = safe_divide(t["seniors_expected"] - t["seniors_last"], t["seniors_last"]).to_numpy() * 100
    if "indigent_awaiting_pension" in last.columns and "indigent_identified" in last.columns:
        t["unmet_pct"] = safe_divide(last["indigent_awaiting_pension"], last["indigent_identified"]).to_numpy() * 100
    if "pension_coverage_pct" in last.columns:
        t["gap_pct"] = 100 - last["pension_coverage_pct"].clip(0, 100)
    vul = [c for c in ("living_alone", "with_disability") if c in last.columns]
    if vul:
        t["vuln_pct"] = (safe_divide(last[vul].sum(axis=1, min_count=1), last["seniors_60plus"]).to_numpy() * 100).clip(0, 100)
    return t


def compute_ssri(inputs: pd.DataFrame, weights: dict) -> tuple[pd.DataFrame, dict, list]:
    """
    Score 0-100 for every barangay.
    Returns (table, normalized weights, list of parts that could not be used).
    """
    src = {"growth": "growth_pct", "unmet": "unmet_pct", "gap": "gap_pct", "vuln": "vuln_pct"}
    parts = [p for p, col in src.items() if col in inputs.columns and inputs[col].notna().any()]
    skipped = [SSRI_PARTS[p] for p in src if p not in parts]
    t = inputs.copy()
    if not parts:
        t["ssri"], t["tier"], t["rank"] = np.nan, "Low", np.nan
        return t, {}, skipped
    w = normalize_weights(weights, parts)
    for p in parts:
        t[f"score_{p}"] = _minmax_100(t[src[p]])
    t["ssri"] = sum(t[f"score_{p}"] * w[p] / 100 for p in parts)
    t["tier"] = t["ssri"].apply(tier_from_score)
    t["rank"] = t["ssri"].rank(ascending=False, method="min")
    return t.sort_values("ssri", ascending=False), w, skipped


def why_ranked(name: str, table: pd.DataFrame, w: dict) -> str:
    """'Why is this barangay ranked here?' - names the two biggest drivers."""
    if name not in table.index or not w:
        return "No SSRI score is available for this barangay."
    row = table.loc[name]
    contrib = {p: row.get(f"score_{p}", 0) * w[p] / 100 for p in w}
    top = sorted(contrib, key=lambda p: -contrib[p])[:2]
    if len(top) == 1:
        drivers = SSRI_PARTS[top[0]].lower()
    else:
        drivers = f"{SSRI_PARTS[top[0]].lower()} (score {format_num(row[f'score_{top[0]}'], 0)}) and {SSRI_PARTS[top[1]].lower()} (score {format_num(row[f'score_{top[1]}'], 0)})"
    return (f"{name} is ranked #{format_int(row['rank'])} of {len(table)} with an SSRI of {format_num(row['ssri'])} ({row['tier']} priority), "
            f"mainly because of {drivers}.")


# ---------------------------------------------------------------------------
# Figure 5: What-If planner
# ---------------------------------------------------------------------------
def default_assumptions(df: pd.DataFrame) -> dict:
    """Starting values for the planner. They come from the latest actual year when possible."""
    last = df[df["year"] == df["year"].max()]
    cov = np.nan
    if has_col(last, "pension_recipients") and has_col(last, "indigent_identified") and last["indigent_identified"].sum() > 0:
        cov = last["pension_recipients"].sum() / last["indigent_identified"].sum() * 100
    cost = np.nan
    req_cols = [c for c in ("medical_requests", "burial_requests", "financial_requests") if c in last.columns]
    if req_cols and has_col(last, "assistance_amount_php"):
        n_req = last[req_cols].sum().sum()
        if n_req > 0:
            cost = last["assistance_amount_php"].sum() / n_req
    return {
        "monthly_pension": 1000,
        "coverage": int(min(max(round(cov), 0), 100)) if pd.notna(cov) else 70,
        "cost_per_request": int(round(cost, -1)) if pd.notna(cost) else 3000,
        "seniors_per_staff": 500,   # a planning assumption the user can change
        "growth_adj": 0,
    }


def what_if(base: pd.DataFrame, a: dict) -> pd.DataFrame:
    """
    Live What-If outputs per barangay and in total.
    base columns (index = barangay):
      seniors_expected, seniors_last, indigent_ratio (indigent / seniors, optional),
      recipients_last (optional), requests_expected (optional), requests_last (optional),
      assistance_last (optional)
    """
    t = pd.DataFrame(index=base.index)
    adj = 1 + a["growth_adj"] / 100
    t["Expected seniors"] = base["seniors_expected"] * adj
    t["Seniors, latest actual"] = base["seniors_last"]
    if "indigent_ratio" in base.columns:
        t["Expected pension recipients"] = t["Expected seniors"] * base["indigent_ratio"] * a["coverage"] / 100
        t["Annual pension budget (PHP)"] = t["Expected pension recipients"] * a["monthly_pension"] * 12
        if "recipients_last" in base.columns:
            t["Recipients, latest actual"] = base["recipients_last"]
            t["Pension budget, latest actual (PHP)"] = base["recipients_last"] * a["monthly_pension"] * 12
    if "requests_expected" in base.columns:
        t["Expected assistance requests"] = base["requests_expected"] * adj
        t["Assistance budget (PHP)"] = t["Expected assistance requests"] * a["cost_per_request"]
        if "assistance_last" in base.columns:
            t["Assistance budget, latest actual (PHP)"] = base["assistance_last"]
    spf = max(float(a["seniors_per_staff"]), 1.0)
    t["Staff needed"] = np.ceil(t["Expected seniors"] / spf)
    t["Staff, latest actual basis"] = np.ceil(base["seniors_last"] / spf)
    t.loc["TOTAL"] = t.sum(min_count=1)
    # Staff total should be the sum of rounded barangay staff (staff are whole people)
    t.loc["TOTAL", "Staff needed"] = t.loc[t.index != "TOTAL", "Staff needed"].sum()
    t.loc["TOTAL", "Staff, latest actual basis"] = t.loc[t.index != "TOTAL", "Staff, latest actual basis"].sum()
    t["Change in seniors vs latest (%)"] = safe_divide(t["Expected seniors"] - t["Seniors, latest actual"], t["Seniors, latest actual"]).to_numpy() * 100
    if "Recipients, latest actual" in t.columns:
        t["Change in recipients vs latest (%)"] = safe_divide(t["Expected pension recipients"] - t["Recipients, latest actual"], t["Recipients, latest actual"]).to_numpy() * 100
    if "Assistance budget, latest actual (PHP)" in t.columns:
        t["Change in assistance budget vs latest (%)"] = safe_divide(t["Assistance budget (PHP)"] - t["Assistance budget, latest actual (PHP)"], t["Assistance budget, latest actual (PHP)"]).to_numpy() * 100
    t["Change in staff vs latest"] = t["Staff needed"] - t["Staff, latest actual basis"]
    return t.replace([np.inf, -np.inf], np.nan)


# ---------------------------------------------------------------------------
# Figure 5: recommended actions
# ---------------------------------------------------------------------------
def driver_action(part: str, row: pd.Series) -> str:
    """One service action sentence for the main driver of a barangay's SSRI."""
    if part == "growth":
        return (f"Prepare for about {format_int(row['seniors_expected'] - row['seniors_last'])} more seniors than in the latest year: "
                "schedule OSCA registration and ID issuance early.")
    if part == "unmet":
        return (f"About {format_num(row.get('unmet_pct'))}% of identified indigent seniors are still waiting for a pension: "
                "review and process the waiting list with MSWDO.")
    if part == "gap":
        return (f"Pension coverage is {format_num(100 - row.get('gap_pct', np.nan))}%: check enrolment of qualified seniors under the official rules.")
    if part == "vuln":
        return (f"About {format_num(row.get('vuln_pct'))}% of seniors live alone or have a disability: "
                "plan home visits, a barangay health worker check, and accessible services.")
    return "Keep regular services and monitor yearly."


def recommendations(table: pd.DataFrame, w: dict, a: dict, fyear: int) -> pd.DataFrame:
    """
    One row per barangay: priority, budget action, staffing action, service action.
    `table` is the SSRI table; `a` holds the planner assumptions.
    """
    rows = []
    for name, r in table.iterrows():
        contrib = {p: r.get(f"score_{p}", 0) * w[p] / 100 for p in w} if w else {}
        main = max(contrib, key=contrib.get) if contrib else None
        staff = math.ceil(r["seniors_expected"] / max(a["seniors_per_staff"], 1))
        staff_last = math.ceil(r["seniors_last"] / max(a["seniors_per_staff"], 1))
        diff = staff - staff_last
        staffing = (f"Plan {staff} staff/volunteer(s) for about {format_int(r['seniors_expected'])} seniors in {fyear} "
                    f"(1 per {format_int(a['seniors_per_staff'])}); that is {'+' if diff > 0 else ''}{diff} compared with the latest year.")
        budget = ("Add a budget line that follows expected growth: "
                  f"expected seniors change by {format_num(r['growth_pct'])}% by {fyear}."
                  if pd.notna(r.get("growth_pct")) else "Review the budget using the latest counts.")
        rows.append({"Barangay": name, "Priority": r["tier"], "SSRI": r["ssri"], "Budget": budget, "Staffing": staffing,
                     "Service": driver_action(main, r) if main else "Keep regular services and monitor yearly."})
    return pd.DataFrame(rows)


def decision_interpretation(total_seniors, last_seniors, fyear, n_high, high_names, budget_pension=None, budget_assist=None) -> str:
    """Summary sentence for the Decision Support page."""
    text = (f"For {fyear}, about {format_int(total_seniors)} seniors are expected in the selected barangays "
            f"({format_num(pct_change(last_seniors, total_seniors))}% versus the latest actual year).")
    if n_high:
        text += f" {n_high} barangay(s) fall in the High priority tier: {', '.join(high_names[:5])}{'...' if len(high_names) > 5 else ''}."
    else:
        text += " No barangay falls in the High priority tier with the current weights."
    if budget_pension is not None and pd.notna(budget_pension):
        text += f" The estimated yearly social pension budget under the planner assumptions is PHP {format_int(budget_pension)}."
    if budget_assist is not None and pd.notna(budget_assist):
        text += f" The estimated assistance budget is PHP {format_int(budget_assist)}."
    return text + " " + DISCLAIMER


# ---------------------------------------------------------------------------
# Shared building blocks for Decision Support and the reports
# ---------------------------------------------------------------------------
REQUEST_TYPES = {"Medical": "medical_requests", "Burial": "burial_requests", "Financial": "financial_requests"}
DECISION_TARGETS = ["seniors_60plus", "pension_recipients", "medical_requests", "burial_requests", "financial_requests"]


def decision_forecasts(df: pd.DataFrame, horizon: int, model_choice: str = AUTO) -> dict:
    """Barangay-level forecasts (long tables) for every target that exists in the data."""
    out = {}
    for tgt in DECISION_TARGETS:
        if has_col(df, tgt):
            out[tgt] = forecast_all_barangays(df[["barangay", "year", tgt]].dropna(subset=[tgt]), tgt, int(horizon), model_choice)
    return out


def planner_base(df: pd.DataFrame, fcs: dict, fyear: int, request_cols: list) -> pd.DataFrame:
    """
    Per-barangay inputs for the What-If planner.
    request_cols: which request columns to count, e.g. ["medical_requests", "burial_requests"].
    """
    last_year = int(df["year"].max())
    last = df[df["year"] == last_year].set_index("barangay")
    base = pd.DataFrame(index=last.index)
    base["seniors_last"] = last["seniors_60plus"]
    fs = fcs.get("seniors_60plus", pd.DataFrame())
    exp = fs[fs["year"] == fyear].set_index("barangay")["forecast"] if not fs.empty else pd.Series(dtype=float)
    base["seniors_expected"] = exp.reindex(base.index).fillna(base["seniors_last"])
    if "indigent_identified" in last.columns and "pension_recipients" in last.columns:
        base["indigent_ratio"] = safe_divide(last["indigent_identified"], last["seniors_60plus"]).to_numpy()
        base["recipients_last"] = last["pension_recipients"]
    req = [c for c in request_cols if c in last.columns]
    if req:
        base["requests_last"] = last[req].sum(axis=1, min_count=1)
        parts = []
        for c in req:
            f = fcs.get(c, pd.DataFrame())
            if not f.empty:
                parts.append(f[f["year"] == fyear].set_index("barangay")["forecast"].reindex(base.index))
        if parts:
            base["requests_expected"] = pd.concat(parts, axis=1).sum(axis=1, min_count=1).fillna(base["requests_last"])
        else:
            base["requests_expected"] = base["requests_last"]
        if "assistance_amount_php" in last.columns:
            base["assistance_last"] = last["assistance_amount_php"]
    return base.replace([np.inf, -np.inf], np.nan)
