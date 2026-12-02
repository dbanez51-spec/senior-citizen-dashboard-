"""
report.py
---------
Builds the report content (one plain Python dict) and turns it into a PDF
(reportlab) or an Excel file (openpyxl).

Every report has: the DEMO banner when the data is demo data, forecasts with
their errors, a cluster summary, recommendations, saved What-If scenarios,
the date generated, and the "supports judgment, not eligibility rules" note.
"""
from __future__ import annotations

import io
from datetime import datetime
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

from data_utils import DEMO_BANNER, PRIVACY_NOTE, format_int, format_num, has_col, label
from insights import (DEFAULT_WEIGHTS, DISCLAIMER, FORECAST_NOTE, REQUEST_TYPES, cagr, cluster_meaning, compute_ssri,
                      decision_forecasts, default_assumptions, planner_base, recommendations, ssri_inputs,
                      trend_summary_text, what_if, why_ranked)
from models import AUTO, TARGETS, compute_clusters, forecast_for

REPORT_TYPES = ["Municipal summary", "Barangay profile", "Forecast and budget"]


# ---------------------------------------------------------------------------
# Small table builders
# ---------------------------------------------------------------------------
def _range_text(lo, hi) -> str:
    return f"{format_int(lo)} to {format_int(hi)}"


def forecast_tables(res: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(forecast table with ranges, model comparison table) from models.forecast_series."""
    if not res or not res.get("ok"):
        return pd.DataFrame(), pd.DataFrame()
    f = res["forecast"]
    ft = pd.DataFrame({
        "Year": f["year"].astype(int), "Forecast": f["forecast"],
        "80% range": [_range_text(a, b) for a, b in zip(f["lo80"], f["hi80"])],
        "95% range": [_range_text(a, b) for a, b in zip(f["lo95"], f["hi95"])],
    })
    mt = res["table"][["Model", "MAE", "RMSE", "MAPE (%)", "Status", "Recommended"]].copy()
    mt.insert(1, "Used in forecast", np.where(mt["Model"] == res["used"], "Yes", ""))
    return ft, mt


def _fc_paragraph(res: dict, target: str, scope: str) -> str:
    if not res or not res.get("ok"):
        return f"No forecast could be made for {label(target).lower()} ({scope}). " + " ".join(res.get("messages", [])) if res else "No forecast."
    met = res["models"][res["used"]]["metrics"]
    err = (f"MAE {format_num(met['MAE'])}, RMSE {format_num(met['RMSE'])}, MAPE {format_num(met['MAPE'])}%"
           if not np.isnan(met["RMSE"]) else "errors could not be measured (series too short)")
    txt = f"{label(target)} for {scope}: model used = {res['used']} (recommended = {res['recommended']}); test errors: {err}."
    if res["short"]:
        txt += " Short series, use with caution."
    return txt


def _cluster_section(df: pd.DataFrame, year: int, k, only_barangay: str | None = None) -> dict:
    cl = compute_clusters(df, year, k)
    if not cl.get("ok"):
        return {"heading": "Cluster summary", "paras": [cl.get("msg", "Clustering is not available.")], "table": None}
    summ = cl["summary"]
    overall = {f: df.loc[df["year"] == year, f].mean() for f in cl["features"] if f in df.columns}
    paras = [f"K-Means (k = {cl['chosen_k']}, silhouette {format_num(cl['k_table'].set_index('k').loc[cl['chosen_k'], 'silhouette'], 2)}) "
             f"grouped {cl['n_barangays']} barangays using data of {year}."]
    rows = []
    for _, r in summ.iterrows():
        if only_barangay and only_barangay not in r["members"]:
            continue
        row = {"Cluster": f"{int(r['cluster'])}. {r['cluster_name']}", "Barangays": int(r["size"]),
               "Members": ", ".join(r["members"])}
        for f in cl["features"]:
            row[label(f)] = round(float(r[f]), 1)
        rows.append(row)
        paras.append(f"{r['cluster_name']}: " + cluster_meaning(r.to_dict(), overall))
    return {"heading": "Cluster summary", "paras": paras, "table": pd.DataFrame(rows)}


def _scenario_section(scenarios) -> dict:
    if scenarios:
        return {"heading": "Saved What-If scenarios", "paras": ["These scenarios were saved in the Decision Support page during this session."],
                "table": pd.DataFrame(scenarios)}
    return {"heading": "Saved What-If scenarios", "paras": ["No What-If scenario was saved for this report."], "table": None}


# ---------------------------------------------------------------------------
# The main builder
# ---------------------------------------------------------------------------
def build_report(df: pd.DataFrame, report_type: str, y_from: int, y_to: int, barangay: str | None = None,
                 horizon: int = 3, is_demo: bool = False, scenarios: list | None = None, weights: dict | None = None,
                 k: int | None = None, assumptions: dict | None = None) -> dict:
    """Return the report content. Raises ValueError (friendly text) when it cannot be built."""
    if df is None or df.empty:
        raise ValueError("There is no data to report on. Please load data first.")
    if report_type not in REPORT_TYPES:
        raise ValueError("Unknown report type.")
    if y_from > y_to:
        y_from, y_to = y_to, y_from
    upto = df[df["year"] <= y_to]
    window = upto[upto["year"] >= y_from]
    if window.empty:
        raise ValueError("There is no data in the chosen period.")
    if report_type == "Barangay profile" and (not barangay or barangay not in set(df["barangay"])):
        raise ValueError("Please choose a barangay for the barangay profile.")
    horizon = int(min(max(horizon, 1), 5))
    fyear = int(y_to + horizon)
    weights = weights or DEFAULT_WEIGHTS
    a = assumptions or default_assumptions(upto)

    sections: list[dict] = []
    title = {"Municipal summary": "Municipal Summary Report", "Barangay profile": f"Barangay Profile Report: {barangay}",
             "Forecast and budget": "Forecast and Budget Report"}[report_type]

    # Forecasts used by SSRI and recommendations
    fcs = decision_forecasts(upto, horizon, AUTO)
    base = planner_base(upto, fcs, fyear, [REQUEST_TYPES[t] for t in REQUEST_TYPES])
    inputs = ssri_inputs(upto, fcs.get("seniors_60plus", pd.DataFrame()), fyear)
    inputs["seniors_expected"], inputs["seniors_last"] = base["seniors_expected"], base["seniors_last"]
    ssri_table, w, skipped = compute_ssri(inputs, weights)

    # --- Section: overview -------------------------------------------------
    snap = window[window["year"] == y_to]
    tot = snap["seniors_60plus"].sum()
    over = [f"Period: {y_from} to {y_to}; forecast horizon: {horizon} year(s) (up to {fyear}).",
            f"In {y_to}, {format_int(tot)} seniors (60 and over) were recorded in {snap['barangay'].nunique()} barangay(s).",
            trend_summary_text(window)]
    if report_type == "Barangay profile":
        over = [f"Barangay: {barangay}. Period: {y_from} to {y_to}; forecast horizon: {horizon} year(s) (up to {fyear})."]
        b = window[window["barangay"] == barangay]
        if not b.empty:
            over.append(f"{barangay} had {format_int(b.iloc[-1]['seniors_60plus'])} seniors in {int(b.iloc[-1]['year'])}.")
            if len(b) > 1:
                over.append(f"From {int(b.iloc[0]['year'])} to {int(b.iloc[-1]['year'])}, seniors changed by "
                            f"{format_num(cagr(b.iloc[0]['seniors_60plus'], b.iloc[-1]['seniors_60plus'], int(b.iloc[-1]['year'] - b.iloc[0]['year'])))}% per year on average.")
    sections.append({"heading": "Overview", "paras": over, "table": None})

    # --- Section: data tables ---------------------------------------------
    if report_type == "Barangay profile":
        cols = [c for c in ["year", "total_population", "seniors_60plus", "senior_share_pct", "growth_rate_pct", "pension_recipients",
                            "pension_coverage_pct", "medical_requests", "burial_requests", "financial_requests"] if c in window.columns]
        tbl = window[window["barangay"] == barangay][cols].copy().round(1)
        tbl.columns = [label(c) if c != "year" else "Year" for c in cols]
        sections.append({"heading": "History", "paras": [], "table": tbl})
    else:
        cols = [c for c in ["barangay", "total_population", "seniors_60plus", "senior_share_pct", "growth_rate_pct", "pension_coverage_pct"] if c in snap.columns]
        tbl = snap[cols].copy().round(1)
        tbl.columns = ["Barangay" if c == "barangay" else label(c) for c in cols]
        sections.append({"heading": f"Barangays in {y_to}", "paras": [], "table": tbl})

    # --- Section: forecasts with errors -------------------------------------
    scope_name = barangay if report_type == "Barangay profile" else "the municipality"
    scope_key = barangay if report_type == "Barangay profile" else None
    targets = ["seniors_60plus"] if report_type == "Municipal summary" else [t for t in TARGETS if has_col(upto, t)]
    if report_type == "Barangay profile":
        targets = [t for t in ["seniors_60plus", "pension_recipients", "medical_requests"] if has_col(upto, t)]
    summary_rows = []
    for tgt in targets:
        res = forecast_for(upto, tgt, scope_key, horizon, AUTO)
        paras = [_fc_paragraph(res, tgt, scope_name)] + ([m for m in res.get("messages", [])] if res else [])
        ft, mt = forecast_tables(res)
        if tgt == "seniors_60plus" or report_type != "Forecast and budget":
            sections.append({"heading": f"Forecast: {label(tgt)}", "paras": paras + [FORECAST_NOTE], "table": ft if not ft.empty else None})
            if not mt.empty:
                sections.append({"heading": f"Model errors: {label(tgt)} (hold-out test)", "paras": [], "table": mt})
        if res and res.get("ok"):
            last = res["forecast"].iloc[-1]
            met = res["models"][res["used"]]["metrics"]
            summary_rows.append({"Indicator": label(tgt), "Model": res["used"], "Forecast year": int(last["year"]), "Forecast": last["forecast"],
                                 "95% range": _range_text(last["lo95"], last["hi95"]), "MAE": met["MAE"], "RMSE": met["RMSE"],
                                 "MAPE (%)": met["MAPE"], "Short series": "Yes" if res["short"] else "No"})
    if report_type == "Forecast and budget" and summary_rows:
        sections.append({"heading": "All forecasts with prediction range and error", "paras": [FORECAST_NOTE], "table": pd.DataFrame(summary_rows)})

    # --- Section: barangay-level expected values and budget (forecast report)
    if report_type == "Forecast and budget":
        wi = what_if(base, a)
        keep = [c for c in ["Expected seniors", "Expected pension recipients", "Annual pension budget (PHP)", "Expected assistance requests",
                            "Assistance budget (PHP)", "Staff needed"] if c in wi.columns]
        t = wi[keep].round(0).reset_index().rename(columns={"index": "Barangay"})
        paras = [f"Budget estimate for {fyear} using these planning assumptions: monthly social pension PHP {format_int(a['monthly_pension'])}, "
                 f"target pension coverage {a['coverage']}%, average assistance cost per request PHP {format_int(a['cost_per_request'])}, "
                 f"{format_int(a['seniors_per_staff'])} seniors per staff member, growth adjustment {a['growth_adj']}%. "
                 "These are planning assumptions, not findings."]
        sections.append({"heading": f"Expected seniors, recipients and budget for {fyear}", "paras": paras, "table": t})

    # --- Section: SSRI / priority ------------------------------------------
    if w:
        t = ssri_table[["ssri", "tier"]].copy()
        t["ssri"] = t["ssri"].round(1)
        if report_type == "Barangay profile":
            t = t.loc[[barangay]] if barangay in t.index else t
        t = t.reset_index().rename(columns={"index": "Barangay", "barangay": "Barangay", "ssri": "SSRI (0-100)", "tier": "Priority"})
        paras = ["SSRI weights used: " + ", ".join(f"{p} {v:.0f}" for p, v in w.items()) + "."]
        if report_type == "Barangay profile":
            paras.append(why_ranked(barangay, ssri_table, w))
        if skipped:
            paras.append("Parts not available in this data: " + ", ".join(skipped) + ".")
        sections.append({"heading": f"Senior Service Readiness Index for {fyear}", "paras": paras, "table": t})

    # --- Section: clusters --------------------------------------------------
    sections.append(_cluster_section(upto, y_to, k, barangay if report_type == "Barangay profile" else None))

    # --- Section: recommendations ------------------------------------------
    if w:
        rec = recommendations(ssri_table, w, a, fyear)
        if report_type == "Barangay profile":
            rec = rec[rec["Barangay"] == barangay]
        rec = rec.copy()
        rec["SSRI"] = rec["SSRI"].round(1)
        sections.append({"heading": "Recommended actions (budget, staffing, service)", "paras": [DISCLAIMER], "table": rec})
    else:
        sections.append({"heading": "Recommended actions", "paras": ["Not enough data to rank barangays. " + DISCLAIMER], "table": None})

    # --- Section: scenarios --------------------------------------------------
    sections.append(_scenario_section(scenarios))

    return {"title": title, "report_type": report_type, "demo": bool(is_demo), "demo_banner": DEMO_BANNER,
            "generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "disclaimer": DISCLAIMER, "privacy": PRIVACY_NOTE,
            "period": f"{y_from} to {y_to}", "sections": sections}


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------
def _cell(v) -> str:
    """Format a table value for the PDF."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    if isinstance(v, (int, np.integer)):
        return str(int(v)) if 1900 <= int(v) <= 2200 else f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:,.1f}"
    return str(v)


def make_pdf(doc: dict) -> bytes:
    """Create the PDF with reportlab and return its bytes."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buf = io.BytesIO()
    page = landscape(A4)
    pdf = SimpleDocTemplate(buf, pagesize=page, leftMargin=14 * mm, rightMargin=14 * mm, topMargin=22 * mm, bottomMargin=18 * mm,
                            title=doc["title"], author="Senior Citizen Forecasting Dashboard")
    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["BodyText"], fontSize=10, leading=13)
    small = ParagraphStyle("small", parent=body, fontSize=7.5, leading=9)
    head = ParagraphStyle("head", parent=ss["Heading2"], textColor=colors.HexColor("#0B4F6C"), spaceBefore=10)
    avail = page[0] - 28 * mm

    def decorate(canvas, _doc):
        """Banner (if demo) at the top and the note at the bottom of EVERY page."""
        canvas.saveState()
        w, h = page
        if doc["demo"]:
            canvas.setFillColor(colors.HexColor("#B42318"))
            canvas.rect(0, h - 12 * mm, w, 12 * mm, stroke=0, fill=1)
            canvas.setFillColor(colors.white)
            canvas.setFont("Helvetica-Bold", 11)
            canvas.drawCentredString(w / 2, h - 8 * mm, doc["demo_banner"])
        canvas.setFillColor(colors.HexColor("#344054"))
        canvas.setFont("Helvetica", 7.5)
        canvas.drawString(14 * mm, 11 * mm, "Supports officials' judgment; does not replace official eligibility rules for benefits.")
        canvas.drawRightString(w - 14 * mm, 11 * mm, f"Generated {doc['generated']}  |  Page {canvas.getPageNumber()}")
        canvas.restoreState()

    story = [Paragraph(escape(doc["title"]), ss["Title"]),
             Paragraph(escape(f"Period: {doc['period']}  |  Generated: {doc['generated']}"), body)]
    if doc["demo"]:
        banner = Table([[Paragraph(f"<b>{escape(doc['demo_banner'])}</b>", ParagraphStyle("b", parent=body, textColor=colors.white, alignment=1))]],
                       colWidths=[avail])
        banner.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#B42318")), ("TOPPADDING", (0, 0), (-1, -1), 6),
                                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
        story += [Spacer(1, 4), banner]
    story += [Spacer(1, 6), Paragraph(escape(doc["disclaimer"]), body), Paragraph(escape(doc["privacy"]), small)]

    for sec in doc["sections"]:
        story.append(Paragraph(escape(sec["heading"]), head))
        for p in sec["paras"]:
            story.append(Paragraph(escape(str(p)), body))
        t = sec.get("table")
        if t is not None and not t.empty:
            data = [[Paragraph(f"<b>{escape(str(c))}</b>", small) for c in t.columns]]
            for _, r in t.iterrows():
                data.append([Paragraph(escape(_cell(v)), small) for v in r.tolist()])
            lens = [max([len(str(c))] + [len(_cell(v)) for v in t[c].tolist()]) for c in t.columns]
            lens = [min(max(n, 6), 60) for n in lens]
            widths = [avail * n / sum(lens) for n in lens]
            tb = Table(data, colWidths=widths, repeatRows=1)
            tb.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D5ECF2")),
                                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#98A2B3")),
                                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5FAFB")])]))
            story += [Spacer(1, 3), tb]
    story += [Spacer(1, 10), Paragraph(escape(FORECAST_NOTE + " " + DISCLAIMER), small)]
    pdf.build(story, onFirstPage=decorate, onLaterPages=decorate)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Excel
# ---------------------------------------------------------------------------
def _sheet_name(name: str, used: set) -> str:
    """Excel sheet names: max 31 characters, no special characters, unique."""
    bad = '[]:*?/\\'
    clean = "".join("_" if ch in bad else ch for ch in name)[:28] or "Sheet"
    out, i = clean, 2
    while out in used:
        out = f"{clean[:26]}_{i}"
        i += 1
    used.add(out)
    return out


def make_excel(doc: dict) -> bytes:
    """Create the Excel workbook with openpyxl and return its bytes."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    used = {"Summary"}
    row = 1
    if doc["demo"]:
        ws.cell(row=row, column=1, value=doc["demo_banner"]).font = Font(bold=True, color="FFFFFF", size=13)
        ws.cell(row=row, column=1).fill = PatternFill("solid", fgColor="B42318")
        row += 2
    ws.cell(row=row, column=1, value=doc["title"]).font = Font(bold=True, size=15)
    row += 1
    ws.cell(row=row, column=1, value=f"Period: {doc['period']}   Generated: {doc['generated']}")
    row += 1
    ws.cell(row=row, column=1, value=doc["disclaimer"]).font = Font(bold=True)
    row += 1
    ws.cell(row=row, column=1, value=doc["privacy"])
    row += 2
    for sec in doc["sections"]:
        ws.cell(row=row, column=1, value=sec["heading"]).font = Font(bold=True, size=12, color="0B4F6C")
        row += 1
        for p in sec["paras"]:
            c = ws.cell(row=row, column=1, value=str(p))
            c.alignment = Alignment(wrap_text=True, vertical="top")
            row += 1
        row += 1
    ws.column_dimensions["A"].width = 150

    for sec in doc["sections"]:
        t = sec.get("table")
        if t is None or t.empty:
            continue
        sh = wb.create_sheet(_sheet_name(sec["heading"], used))
        for j, col in enumerate(t.columns, start=1):
            c = sh.cell(row=1, column=j, value=str(col))
            c.font = Font(bold=True)
            c.fill = PatternFill("solid", fgColor="D5ECF2")
        for i, vals in enumerate(t.itertuples(index=False), start=2):
            for j, v in enumerate(vals, start=1):
                if isinstance(v, (np.integer,)):
                    v = int(v)
                elif isinstance(v, (np.floating,)):
                    v = None if np.isnan(v) else float(v)
                elif isinstance(v, float) and np.isnan(v):
                    v = None
                elif isinstance(v, (list, tuple)):
                    v = ", ".join(map(str, v))
                sh.cell(row=i, column=j, value=v)
        for j, col in enumerate(t.columns, start=1):
            width = max([len(str(col))] + [len(str(x)) for x in t[col].tolist()[:200]]) + 2
            sh.column_dimensions[sh.cell(row=1, column=j).column_letter].width = min(width, 70)
        sh.cell(row=len(t) + 3, column=1, value=doc["disclaimer"])
        if doc["demo"]:
            sh.cell(row=len(t) + 4, column=1, value=doc["demo_banner"]).font = Font(bold=True, color="B42318")
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
