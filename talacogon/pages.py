"""
pages.py
--------
All the screens of the dashboard (6 pages), plus the shared helpers:
banner, figure caption, filter bar, interpretation box, and chart styling.

Each page function takes `ctx`, a dictionary with the loaded data and the
current filters (built by `build_context`).
"""
from __future__ import annotations

from html import escape

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import insights as ins
import models as mdl
import report as rpt
from data_utils import (DEMO_BANNER, PRIVACY_NOTE, format_int, format_num, has_col, label,
                        municipality_totals)

# Colour-blind-safe palette (Okabe-Ito)
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#7F7F7F"]
BLUE, ORANGE, GREEN = PALETTE[0], PALETTE[1], PALETTE[2]
TIER_COLOR_MAP = {"High": ins.TIER_COLORS["High"], "Medium": ins.TIER_COLORS["Medium"], "Low": ins.TIER_COLORS["Low"]}

PAGES = [
    "Figure 1. Data Exploration",
    "Figure 2. Data Mining Analysis",
    "Figure 3. Interactive Visualization",
    "Figure 4. Interpretation and Insights",
    "Figure 5. Decision Support",
    "Figure 6. Reporting",
]

INDICATOR_CANDIDATES = [
    "seniors_60plus", "senior_share_pct", "growth_rate_pct", "pension_recipients", "pension_coverage_pct",
    "indigent_awaiting_pension", "medical_requests", "burial_requests", "financial_requests", "assistance_amount_php",
    "assistance_per_senior_php", "health_consultations", "living_alone_share_pct", "with_disability", "osca_registered",
    "programs_held", "participants",
]
FILTER_KEYS = ["w_years", "w_barangays", "w_cluster"]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def indicator_options(df: pd.DataFrame) -> dict:
    """label -> column for indicators that exist in this data."""
    return {label(c): c for c in INDICATOR_CANDIDATES if has_col(df, c)}


def remembered(options: list, state_key: str, default=None):
    """Index of the value we remembered in session_state (so a page remembers its choice)."""
    saved = st.session_state.get(state_key, default)
    return options.index(saved) if saved in options else 0


def banner(ctx: dict) -> None:
    """Red DEMO banner on every page when demo data is used."""
    if ctx["is_demo"]:
        st.markdown(f'<div class="demo-banner">{escape(DEMO_BANNER)}</div>', unsafe_allow_html=True)


def page_header(ctx: dict, number: int, name: str) -> None:
    """Page heading, 'Figure N' caption (for screenshots) and the DEMO banner."""
    banner(ctx)
    st.header(name)
    st.caption(f"Figure {number}. {name}")


def cards(items: list) -> None:
    """Summary cards. items = [(label, value), ...]"""
    cols = st.columns(len(items))
    for col, (lab, val) in zip(cols, items):
        col.metric(lab, val)


def interpretation(text: str, extra: list | None = None) -> None:
    """Auto-generated Interpretation box at the bottom of a page."""
    with st.container(border=True):
        st.subheader("Interpretation")
        st.write(text)
        for e in extra or []:
            st.write(e)
        st.caption("Auto-generated from the loaded data using fixed templates. " + ins.DISCLAIMER)


def style_fig(fig: go.Figure, title: str = "", height: int = 420) -> go.Figure:
    """Same look for every chart."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=18)), height=height, template="plotly_white",
        colorway=PALETTE, font=dict(size=14), margin=dict(l=10, r=10, t=60, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), hoverlabel=dict(font_size=14),
    )
    return fig


def show(fig: go.Figure, key: str) -> None:
    """Draw a chart that fills the width."""
    st.plotly_chart(fig, use_container_width=True, key=key)


def empty_guard(ctx: dict) -> bool:
    """True (and a friendly message) when the filters leave no data."""
    if ctx["fdf"].empty:
        st.warning("No data matches the current filters. Choose at least one barangay and a valid year range in the filter bar above.")
        return True
    return False


def highlight_recommended(table: pd.DataFrame):
    """Highlight the recommended model row (falls back to a plain table if styling is not possible)."""
    try:
        return table.style.apply(
            lambda r: ["background-color:#CDEFE0;font-weight:700" if r.get("Recommended") == "Recommended" else "" for _ in r], axis=1
        ).format(precision=1, na_rep="-")
    except (ImportError, ValueError, AttributeError, KeyError):
        return table


# ---------------------------------------------------------------------------
# Context + filter bar (shared by all pages)
# ---------------------------------------------------------------------------
def build_context(df: pd.DataFrame, quality: dict, is_demo: bool, data_name: str) -> dict:
    """Draw the filter bar and return everything the pages need."""
    years = sorted(int(y) for y in df["year"].unique())
    all_b = sorted(df["barangay"].unique())
    sig = f"{data_name}|{len(df)}|{years[0]}|{years[-1]}|{len(all_b)}"
    if st.session_state.get("filters_sig") != sig:  # new data: forget old filter choices
        for k in FILTER_KEYS:
            st.session_state.pop(k, None)
        st.session_state["filters_sig"] = sig
        st.session_state["data_sig"] = str(abs(hash(sig)) % 10**8)

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.3, 1.6, 1.3, 1])
        with c1:
            if len(years) > 1:
                y0, y1 = st.slider("Years", years[0], years[-1], (years[0], years[-1]), key="w_years")
            else:
                y0 = y1 = years[0]
                st.caption(f"Only one year of data ({years[0]}).")
        with c2:
            chosen_b = st.multiselect("Barangays", all_b, default=all_b, key="w_barangays")
        sel_year = int(y1)

        k_choice = st.session_state.get("k_choice", 0)
        cl = mdl.compute_clusters(df, sel_year, k_choice or None)
        cl_names = ["All clusters"] + (list(cl["summary"]["cluster_name"]) if cl.get("ok") else [])
        with c3:
            cl_pick = st.selectbox("Cluster", cl_names, key="w_cluster")
        if cl_pick != "All clusters" and cl.get("ok"):
            members = set(cl["members"].loc[cl["members"]["cluster_name"] == cl_pick, "barangay"])
            chosen_b = [b for b in chosen_b if b in members]

        fdf = df[(df["year"] >= y0) & (df["year"] <= y1) & (df["barangay"].isin(chosen_b))].copy()
        with c4:
            st.write("")  # small spacer so the button lines up with the other widgets
            st.download_button("Download filtered data (CSV)", data=fdf.to_csv(index=False).encode("utf-8"),
                               file_name="filtered_senior_data.csv", mime="text/csv", key="dl_filtered", disabled=fdf.empty,
                               use_container_width=True)

    st.session_state["filters"] = {"years": (y0, y1), "barangays": chosen_b, "cluster": cl_pick}
    return {"df": df, "quality": quality, "is_demo": is_demo, "data_name": data_name, "sel_year": sel_year, "y0": int(y0), "y1": int(y1),
            "barangays": chosen_b, "all_barangays": all_b, "fdf": fdf, "hist": df[df["year"] <= sel_year], "clusters": cl,
            "years": years, "sig": st.session_state["data_sig"]}


# ===========================================================================
# FIGURE 1 - DATA EXPLORATION
# ===========================================================================
def page_explore(ctx: dict) -> None:
    page_header(ctx, 1, "Data Exploration")
    st.caption(PRIVACY_NOTE)
    if empty_guard(ctx):
        return
    fdf, sel, q = ctx["fdf"], ctx["sel_year"], ctx["quality"]
    snap = fdf[fdf["year"] == sel]

    items = [("Total seniors", format_int(snap["seniors_60plus"].sum())), ("Barangays", format_int(snap["barangay"].nunique())),
             ("Years covered", f"{ctx['y0']}-{ctx['y1']} ({fdf['year'].nunique()})")]
    items.append(("Pension recipients", format_int(snap["pension_recipients"].sum()) if has_col(snap, "pension_recipients") else "n/a"))
    items.append(("Missing values (original)", format_int(q.get("missing_total", 0))))
    cards(items)
    st.caption(f"Cards show the year {sel} (end of the selected years) for the selected barangays.")

    c1, c2 = st.columns(2)
    with c1:
        yearly = fdf.groupby("year")["seniors_60plus"].sum().reset_index()
        fig = go.Figure(go.Scatter(x=yearly["year"], y=yearly["seniors_60plus"], mode="lines+markers", line=dict(color=BLUE, width=3), name="Seniors"))
        fig.update_xaxes(dtick=1, tickformat="d", title="Year")
        fig.update_yaxes(title="Seniors (60 and over)")
        show(style_fig(fig, "Seniors per year (selected barangays)"), "p1_trend")
    with c2:
        bar = snap.sort_values("seniors_60plus")
        fig = go.Figure(go.Bar(x=bar["seniors_60plus"], y=bar["barangay"], orientation="h", marker_color=BLUE))
        fig.update_xaxes(title=f"Seniors in {sel}")
        show(style_fig(fig, f"Seniors by barangay, {sel}", max(380, 28 * len(bar) + 120)), "p1_bar")

    c3, c4 = st.columns(2)
    with c3:
        bands = [("seniors_60_69", "60-69"), ("seniors_70_79", "70-79"), ("seniors_80plus", "80 and over")]
        if all(has_col(snap, b) for b, _ in bands):
            fig = go.Figure()
            for (col, nm), colr in zip(bands, [BLUE, ORANGE, GREEN]):
                fig.add_trace(go.Bar(x=snap["barangay"], y=snap[col], name=nm, marker_color=colr))
            fig.update_layout(barmode="stack")
            fig.update_yaxes(title="Seniors")
            show(style_fig(fig, f"Age bands by barangay, {sel}"), "p1_age")
        else:
            st.info("The age band chart needs the columns seniors_60_69, seniors_70_79 and seniors_80plus. They are not in this data, so the chart is hidden.")
    with c4:
        miss = pd.Series(q.get("missing_by_column", {}))
        miss = miss[miss > 0].sort_values()
        if miss.empty:
            st.success("No missing values were found in the original data.")
        else:
            fig = go.Figure(go.Bar(x=miss.values, y=[label(c) for c in miss.index], orientation="h", marker_color=ORANGE))
            fig.update_xaxes(title="Missing cells (before cleaning)")
            show(style_fig(fig, "Missing values by column", max(380, 24 * len(miss) + 120)), "p1_missing")

    st.subheader("Summary statistics")
    stat_cols = [c for c in ["seniors_60plus", "total_population", "senior_share_pct", "growth_rate_pct", "pension_recipients",
                             "pension_coverage_pct", "medical_requests", "health_consultations"] if has_col(fdf, c)]
    stats = fdf[stat_cols].describe().T[["count", "mean", "std", "min", "50%", "max"]].round(1)
    stats.index = [label(c) for c in stats.index]
    stats.columns = ["Count", "Average", "Std. dev.", "Minimum", "Median", "Maximum"]
    st.dataframe(stats, use_container_width=True)

    st.subheader("Data quality notes")
    for n in ins.quality_notes(q, ctx["df"]):
        st.markdown(f"- {n}")
    interpretation(ins.explore_interpretation(fdf, sel, q))


# ===========================================================================
# FIGURE 2 - DATA MINING ANALYSIS
# ===========================================================================
def forecast_figure(res: dict, ylabel: str) -> go.Figure:
    """History + forecast line + shaded 80% and 95% ranges."""
    hist, f = res["hist"], res["forecast"]
    ly, lv = int(hist["year"].iloc[-1]), float(hist["value"].iloc[-1])
    fx = [ly] + f["year"].astype(int).tolist()
    fig = go.Figure()
    for lvl, colr in (("95", "rgba(0,114,178,0.14)"), ("80", "rgba(0,114,178,0.28)")):
        hi = [lv] + f[f"hi{lvl}"].tolist()
        lo = [lv] + f[f"lo{lvl}"].tolist()
        fig.add_trace(go.Scatter(x=fx + fx[::-1], y=hi + lo[::-1], fill="toself", fillcolor=colr, line=dict(width=0),
                                 hoverinfo="skip", name=f"{lvl}% range"))
    fig.add_trace(go.Scatter(x=hist["year"], y=hist["value"], mode="lines+markers", name="History", line=dict(color=BLUE, width=3)))
    fig.add_trace(go.Scatter(x=fx, y=[lv] + f["forecast"].tolist(), mode="lines+markers", name=f"Forecast ({res['used']})",
                             line=dict(color=ORANGE, width=3, dash="dash"), marker=dict(symbol="diamond", size=9)))
    fig.update_xaxes(dtick=1, tickformat="d", title="Year")
    fig.update_yaxes(title=ylabel, rangemode="tozero")
    return fig


def page_mining(ctx: dict) -> None:
    page_header(ctx, 2, "Data Mining Analysis")
    if empty_guard(ctx):
        return
    hist = ctx["hist"]
    targets = mdl.available_targets(hist)
    if not targets:
        st.error("No forecastable column was found. The column seniors_60plus is needed.")
        return

    st.subheader("Controls")
    c1, c2, c3, c4, c5 = st.columns(5)
    tkeys = list(targets)
    with c1:
        target = st.selectbox("Indicator to forecast", tkeys, index=remembered(tkeys, "s_target", "seniors_60plus"),
                              format_func=lambda k: targets[k], key="p2_target")
    with c2:
        horizon = st.slider("Forecast years ahead", 1, 5, int(st.session_state.get("s_horizon", 3)), key="p2_horizon")
    models_list = [mdl.AUTO] + mdl.MODEL_NAMES
    with c3:
        choice = st.selectbox("Model", models_list, index=remembered(models_list, "s_model"), key="p2_model")
    scope_opts = ["Municipality total (all barangays)"] + [b for b in ctx["barangays"]]
    with c4:
        scope = st.selectbox("Area", scope_opts, index=remembered(scope_opts, "s_scope"), key="p2_scope")
    k_opts = ["Auto (best silhouette)"] + [2, 3, 4, 5, 6]
    with c5:
        k_pick = st.selectbox("Number of clusters", k_opts, index=remembered(k_opts, "s_k_label"), key="p2_k")
    st.session_state.update({"s_target": target, "s_horizon": horizon, "s_model": choice, "s_scope": scope, "s_k_label": k_pick})
    new_k = 0 if k_pick == k_opts[0] else int(k_pick)
    if st.session_state.get("k_choice", 0) != new_k:
        # The cluster filter in the top bar depends on k, so save it and redraw the page once.
        st.session_state["k_choice"] = new_k
        st.rerun()

    scope_key = None if scope == scope_opts[0] else scope
    with st.spinner("Fitting forecasting models..."):
        res = mdl.forecast_for(hist, target, scope_key, horizon, choice)

    st.caption(f"Forecasts use the history up to {ctx['sel_year']} (the end of the selected years).")
    scope_name = "the municipality" if scope_key is None else scope
    if res["ok"]:
        used = res["models"][res["used"]]["metrics"]
        cards([("Model used", res["used"]), ("MAE", format_num(used["MAE"])), ("RMSE", format_num(used["RMSE"])),
               ("MAPE", f"{format_num(used['MAPE'])}%" if not np.isnan(used["MAPE"]) else "-")])
        for m in res["messages"]:
            (st.warning if "hort series" in m or "not available" in m else st.info)(m)
        show(style_fig(forecast_figure(res, label(target)), f"{label(target)} for {scope_name}: history and forecast with 80% and 95% ranges", 460), "p2_forecast")
        ft, _ = rpt.forecast_tables(res)
        st.dataframe(ft, use_container_width=True, hide_index=True)
        st.subheader("Model comparison (hold-out test)")
        tbl = res["table"][["Model", "MAE", "RMSE", "MAPE (%)", "Status", "Recommended", "Note"]]
        st.dataframe(highlight_recommended(tbl), use_container_width=True, hide_index=True)
        failed = [f"{r.Model}: {r.Note}" for r in res["table"].itertuples() if r.Status != "OK" and r.Note]
        if failed:
            st.caption("Models not used: " + " | ".join(failed))
    else:
        for m in res["messages"]:
            st.warning(m)

    st.subheader("Grouping barangays (K-Means)")
    cl = ctx["clusters"]
    if not cl.get("ok"):
        st.info(cl.get("msg", "Clustering is not available."))
    else:
        kt = cl["k_table"]
        row = kt[kt["k"] == cl["chosen_k"]].iloc[0]
        cards([("Clusters (k)", str(cl["chosen_k"])), ("Best k by silhouette", str(cl["best_k"])),
               ("Silhouette", format_num(row["silhouette"], 2)), ("Davies-Bouldin", format_num(row["davies_bouldin"], 2))])
        a1, a2 = st.columns(2)
        with a1:
            fig = go.Figure(go.Scatter(x=kt["k"], y=kt["inertia"], mode="lines+markers", line=dict(color=BLUE, width=3)))
            fig.update_xaxes(title="Number of clusters (k)", dtick=1)
            fig.update_yaxes(title="Inertia")
            show(style_fig(fig, "Elbow chart (inertia)", 340), "p2_elbow")
        with a2:
            fig = go.Figure(go.Scatter(x=kt["k"], y=kt["silhouette"], mode="lines+markers", line=dict(color=GREEN, width=3)))
            fig.update_xaxes(title="Number of clusters (k)", dtick=1)
            fig.update_yaxes(title="Silhouette score (higher is better)")
            show(style_fig(fig, "Silhouette score by k", 340), "p2_sil")
        b1, b2 = st.columns(2)
        with b1:
            m = cl["members"]
            fig = px.scatter(m, x="pc1", y="pc2", color="cluster_name", text="barangay", color_discrete_sequence=PALETTE,
                             labels={"pc1": "PCA component 1", "pc2": "PCA component 2", "cluster_name": "Cluster"})
            fig.update_traces(textposition="top center", marker=dict(size=13))
            show(style_fig(fig, f"Barangay clusters in {ctx['sel_year']} (PCA view)", 420), "p2_scatter")
        with b2:
            s = cl["summary"]
            fig = go.Figure(go.Bar(x=s["cluster_name"], y=s["size"], marker_color=PALETTE[: len(s)]))
            fig.update_yaxes(title="Barangays", dtick=1)
            show(style_fig(fig, "Cluster sizes", 420), "p2_sizes")
    interpretation(ins.forecast_interpretation(res, target, scope_name), [ins.cluster_interpretation(cl)])


# ===========================================================================
# FIGURE 3 - INTERACTIVE VISUALIZATION
# ===========================================================================
def page_visual(ctx: dict) -> None:
    page_header(ctx, 3, "Interactive Visualization")
    if empty_guard(ctx):
        return
    fdf, sel = ctx["fdf"], ctx["sel_year"]
    ind = indicator_options(fdf)
    snap = fdf[fdf["year"] == sel]
    ind_labels = list(ind)
    st.subheader("Indicator")
    pick = st.selectbox("Indicator for comparison and drill-down", ind_labels, index=remembered(ind_labels, "s_ind"), key="p3_ind")
    st.session_state["s_ind"] = pick
    col = ind[pick]

    cards([("Barangays shown", str(snap["barangay"].nunique())), ("Selected year", str(sel)),
           (f"Total or average of {pick}", format_num(snap[col].sum() if col in ("seniors_60plus", "pension_recipients", "medical_requests",
                                                                               "burial_requests", "financial_requests", "assistance_amount_php",
                                                                               "health_consultations") else snap[col].mean()))])

    # ---- 1) Ranking -------------------------------------------------------
    st.subheader("Barangay ranking")
    rank_opts = [m for m in ["senior_share_pct", "growth_rate_pct"] if has_col(snap, m)]
    if not rank_opts:
        st.info("Ranking needs the population column (for senior share) or at least two years (for growth). Neither is available.")
    else:
        metric = st.radio("Rank barangays by", rank_opts, format_func=label, horizontal=True, key="p3_rank")
        d = snap.dropna(subset=[metric]).sort_values(metric)
        fig = go.Figure(go.Bar(x=d[metric], y=d["barangay"], orientation="h", marker_color=BLUE, text=d[metric].round(1), textposition="outside"))
        fig.update_xaxes(title=label(metric))
        show(style_fig(fig, f"{label(metric)} by barangay, {sel}", max(380, 28 * len(d) + 120)), "p3_rank_chart")
        interp_rank = ins.ranking_interpretation(snap, metric, sel)
    if not rank_opts:
        interp_rank = "Ranking is not available for this data."

    # ---- 2) Side-by-side comparison -------------------------------------
    st.subheader("Side-by-side comparison")
    b_opts = sorted(fdf["barangay"].unique())
    y_opts = sorted(int(y) for y in fdf["year"].unique())
    interp_cmp = ""
    if len(b_opts) < 2 or len(y_opts) < 2:
        st.info("Comparison needs at least 2 barangays and 2 years. Widen the filters above.")
    else:
        c1, c2, c3 = st.columns([2, 1, 1])
        with c1:
            cmp_b = st.multiselect("Barangays to compare (2 or more)", b_opts, default=b_opts[:2], key="p3_cmp_b")
        with c2:
            ya = st.selectbox("First year", y_opts, index=0, key="p3_ya")
        with c3:
            yb = st.selectbox("Second year", y_opts, index=len(y_opts) - 1, key="p3_yb")
        if len(cmp_b) < 2 or ya == yb:
            st.info("Choose at least 2 barangays and 2 different years.")
        else:
            d = fdf[fdf["year"].isin([ya, yb]) & fdf["barangay"].isin(cmp_b)]
            fig = px.bar(d, x="barangay", y=col, color=d["year"].astype(str), barmode="group", color_discrete_sequence=PALETTE,
                         labels={col: pick, "barangay": "Barangay", "year": "Year"})
            show(style_fig(fig, f"{pick}: {ya} compared with {yb}"), "p3_cmp_chart")
            interp_cmp = ins.comparison_interpretation(fdf, cmp_b, ya, yb, col)

    # ---- 3) Drill-down ---------------------------------------------------
    st.subheader("Drill-down: municipality, barangay, indicator")
    muni = municipality_totals(fdf)
    st.markdown("**Step 1. Municipality** (the selected barangays together)")
    fig = go.Figure(go.Scatter(x=muni["year"], y=muni[col], mode="lines+markers", line=dict(color=BLUE, width=3)))
    fig.update_xaxes(dtick=1, tickformat="d", title="Year")
    fig.update_yaxes(title=pick)
    show(style_fig(fig, f"{pick}: all selected barangays", 320), "p3_drill1")

    st.markdown("**Step 2. Barangay**")
    d2_year = st.selectbox("Year for the barangay view", y_opts, index=len(y_opts) - 1, key="p3_d2_year")
    one = st.selectbox("Barangay to drill into", b_opts, key="p3_drill_b")
    d2 = fdf[fdf["year"] == d2_year].dropna(subset=[col]).sort_values(col)
    fig = go.Figure(go.Bar(x=d2[col], y=d2["barangay"], orientation="h",
                           marker_color=[ORANGE if b == one else BLUE for b in d2["barangay"]]))
    fig.update_xaxes(title=pick)
    show(style_fig(fig, f"{pick} by barangay, {d2_year} (chosen barangay in orange)", max(360, 26 * len(d2) + 120)), "p3_drill2")

    st.markdown("**Step 3. Indicators of the chosen barangay**")
    chosen = st.multiselect("Indicators", ind_labels, default=ind_labels[: min(3, len(ind_labels))], key="p3_drill_ind")
    idx = st.checkbox("Show as index (first year = 100) so different units can be compared", value=True, key="p3_index")
    bdf = fdf[fdf["barangay"] == one].sort_values("year")
    if not chosen:
        st.info("Choose at least one indicator.")
    else:
        fig = go.Figure()
        for lab_, colr in zip(chosen, PALETTE * 3):
            s = bdf[ind[lab_]].astype(float)
            if idx:
                first = s.dropna().iloc[0] if s.notna().any() else np.nan
                s = s / first * 100 if pd.notna(first) and first != 0 else s * np.nan
            fig.add_trace(go.Scatter(x=bdf["year"], y=s, mode="lines+markers", name=lab_, line=dict(color=colr, width=3)))
        fig.update_xaxes(dtick=1, tickformat="d", title="Year")
        fig.update_yaxes(title="Index (first year = 100)" if idx else "Value")
        show(style_fig(fig, f"{one}: selected indicators", 380), "p3_drill3")
    interpretation(interp_rank, [interp_cmp] if interp_cmp else None)


# ===========================================================================
# FIGURE 4 - INTERPRETATION AND INSIGHTS
# ===========================================================================
def page_insights(ctx: dict) -> None:
    page_header(ctx, 4, "Interpretation and Insights")
    if empty_guard(ctx):
        return
    cl, df, sel, fdf = ctx["clusters"], ctx["df"], ctx["sel_year"], ctx["fdf"]
    st.subheader("Cluster profiles")
    if not cl.get("ok"):
        st.info(cl.get("msg", "Clustering is not available."))
    else:
        names = ["All clusters"] + list(cl["summary"]["cluster_name"])
        pick = st.selectbox("Cluster to show", names, index=remembered(names, "s_cl_pick"), key="p4_cluster")
        st.session_state["s_cl_pick"] = pick
        summ = cl["summary"]
        overall = {f: df.loc[df["year"] == sel, f].mean() for f in cl["features"] if f in df.columns}
        show_rows = summ if pick == "All clusters" else summ[summ["cluster_name"] == pick]
        cards([("Clusters", str(len(summ))), ("Barangays clustered", str(cl["n_barangays"])), ("Shown", str(len(show_rows)))])
        cols = st.columns(min(3, max(len(show_rows), 1)))
        for i, (_, r) in enumerate(show_rows.iterrows()):
            with cols[i % len(cols)]:
                with st.container(border=True):
                    st.markdown(f"#### Cluster {int(r['cluster'])}: {r['cluster_name']}")
                    st.write(f"**Size:** {int(r['size'])} barangay(s)")
                    st.write("**Members:** " + ", ".join(r["members"]))
                    for f in cl["features"]:
                        st.write(f"- {label(f)}: **{format_num(r[f])}**")
                    st.write(ins.cluster_meaning(r.to_dict(), overall))
        for n in cl.get("notes", []):
            st.caption(n)

    st.subheader("Top 5 fastest-growing barangays")
    base = df[df["barangay"].isin(ctx["barangays"])]
    top = ins.fastest_growing(base, sel, 5, 3)
    if top.empty:
        st.info("Growth rates need at least 2 years of data.")
    else:
        t = top.sort_values("avg_growth_pct")
        fig = go.Figure(go.Bar(x=t["avg_growth_pct"], y=t["barangay"], orientation="h", marker_color=ORANGE, text=t["avg_growth_pct"].round(1), textposition="outside"))
        fig.update_xaxes(title="Average yearly growth of seniors, last 3 years (%)")
        show(style_fig(fig, "Fastest-growing barangays", 340), "p4_top5")
        shown = top.rename(columns={"barangay": "Barangay", "avg_growth_pct": "Average yearly growth (%)", "seniors": f"Seniors in {sel}", "added": "Seniors added in 3 years"}).round(1)
        st.dataframe(shown, use_container_width=True, hide_index=True)

    st.subheader("Trend summary")
    yearly = fdf.groupby("year")["seniors_60plus"].sum()
    g = yearly.pct_change().dropna() * 100
    if len(g) >= 1:
        fig = go.Figure(go.Bar(x=g.index, y=g.values, marker_color=BLUE))
        fig.update_xaxes(dtick=1, tickformat="d", title="Year")
        fig.update_yaxes(title="Yearly change in seniors (%)")
        show(style_fig(fig, "Yearly growth of seniors (selected barangays)", 320), "p4_trend")
    trend_text = ins.trend_summary_text(fdf)
    st.write(trend_text)
    parts = [trend_text]
    if not top.empty:
        parts.append(f"The fastest-growing barangay over the last 3 years is {top.iloc[0]['barangay']} "
                     f"({format_num(top.iloc[0]['avg_growth_pct'])}% per year).")
    interpretation(" ".join(parts), [ins.cluster_interpretation(cl)] if cl.get("ok") else None)


# ===========================================================================
# FIGURE 5 - DECISION SUPPORT (with SSRI + What-If Planner)
# ===========================================================================
def _reset_planner(sig: str, defaults: dict) -> None:
    """Callback for the 'Reset to defaults' button."""
    st.session_state[f"wi_pension_{sig}"] = defaults["monthly_pension"]
    st.session_state[f"wi_cov_{sig}"] = defaults["coverage"]
    st.session_state[f"wi_cost_{sig}"] = defaults["cost_per_request"]
    st.session_state[f"wi_staff_{sig}"] = defaults["seniors_per_staff"]
    st.session_state[f"wi_adj_{sig}"] = defaults["growth_adj"]


def _recommendation_html(rec: pd.DataFrame) -> str:
    """Recommendation table with coloured priority badges (also has symbols and words)."""
    rows = ""
    for r in rec.itertuples(index=False):
        rows += (f"<tr><td><b>{escape(str(r.Barangay))}</b></td><td>{ins.badge_html(r.Priority)}</td>"
                 f"<td>{escape(str(r.Budget))}</td><td>{escape(str(r.Staffing))}</td><td>{escape(str(r.Service))}</td></tr>")
    return ('<div style="overflow-x:auto"><table class="rec"><thead><tr><th>Barangay</th><th>Priority</th><th>Budget</th>'
            f'<th>Staffing</th><th>Service</th></tr></thead><tbody>{rows}</tbody></table></div>')


def page_decision(ctx: dict) -> None:
    page_header(ctx, 5, "Decision Support")
    st.warning(ins.DISCLAIMER)
    if empty_guard(ctx):
        return
    hist, sel, sig = ctx["hist"], ctx["sel_year"], ctx["sig"]
    if hist["year"].nunique() < 2:
        st.info("Decision support needs at least 2 years of data to forecast. Please load more years.")
        return

    # ---- top filters ------------------------------------------------------
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        horizon = st.slider("Forecast years ahead", 1, 5, int(st.session_state.get("s_horizon", 3)), key="p5_horizon")
    st.session_state["s_horizon"] = horizon
    years_ahead = [sel + i for i in range(1, horizon + 1)]
    with f2:
        fyear = st.selectbox("Forecast year", years_ahead, index=len(years_ahead) - 1, key="p5_fyear")
    group_opts = ["All barangays", "High priority", "Medium priority", "Low priority"]
    with f3:
        group = st.selectbox("Barangay group", group_opts, key="p5_group")
    type_opts = ["All types"] + [t for t, c in ins.REQUEST_TYPES.items() if has_col(hist, c)]
    with f4:
        atype = st.selectbox("Assistance type", type_opts, key="p5_type")

    with st.spinner("Forecasting every barangay (this can take a moment the first time)..."):
        fcs = ins.decision_forecasts(hist, horizon, mdl.AUTO)
    if "seniors_60plus" not in fcs or fcs["seniors_60plus"].empty:
        st.error("Seniors could not be forecast for any barangay. Please check the data.")
        return
    failed = fcs["seniors_60plus"].attrs.get("failed", [])
    if failed:
        st.warning("These barangays could not be forecast, so their latest count is used: " + ", ".join(failed))

    req_cols = [c for t, c in ins.REQUEST_TYPES.items() if atype in ("All types", t) and has_col(hist, c)]
    base = ins.planner_base(hist, fcs, fyear, req_cols)
    inputs = ins.ssri_inputs(hist, fcs["seniors_60plus"], fyear)
    inputs["seniors_expected"], inputs["seniors_last"] = base["seniors_expected"], base["seniors_last"]

    cards_box = st.container()
    tabs = st.tabs(["1. Expected demand", "2. Priority and actions", "3. SSRI", "4. What-If Planner"])

    # ---- SSRI weights (inside tab 3, created first so values exist) --------
    with tabs[2]:
        st.markdown("**SSRI weights** (the app scales them to total 100)")
        w1, w2, w3, w4 = st.columns(4)
        raw_w = {
            "growth": w1.slider("Expected senior growth", 0, 100, ins.DEFAULT_WEIGHTS["growth"], key=f"w_growth_{sig}"),
            "unmet": w2.slider("Unmet pension need", 0, 100, ins.DEFAULT_WEIGHTS["unmet"], key=f"w_unmet_{sig}"),
            "gap": w3.slider("Pension coverage gap", 0, 100, ins.DEFAULT_WEIGHTS["gap"], key=f"w_gap_{sig}"),
            "vuln": w4.slider("Vulnerability", 0, 100, ins.DEFAULT_WEIGHTS["vuln"], key=f"w_vuln_{sig}"),
        }
    ssri_table, w, skipped = ins.compute_ssri(inputs, raw_w)

    # ---- What-If sliders (inside tab 4) ---------------------------------------
    defaults = ins.default_assumptions(hist)
    with tabs[3]:
        st.markdown("**Planning assumptions** (change them to see the effect at once)")
        p1, p2, p3 = st.columns(3)
        a = {
            "monthly_pension": p1.number_input("Monthly social pension (PHP)", 0, 20000, defaults["monthly_pension"], 100, key=f"wi_pension_{sig}"),
            "coverage": p2.slider("Target pension coverage (%)", 0, 100, defaults["coverage"], key=f"wi_cov_{sig}"),
            "cost_per_request": p3.number_input("Average assistance cost per request (PHP)", 0, 200000, defaults["cost_per_request"], 100, key=f"wi_cost_{sig}"),
        }
        p4, p5 = st.columns(2)
        a["seniors_per_staff"] = p4.number_input("Seniors per staff member", 50, 5000, defaults["seniors_per_staff"], 50, key=f"wi_staff_{sig}")
        a["growth_adj"] = p5.slider("Growth adjustment (%)", -20, 20, defaults["growth_adj"], key=f"wi_adj_{sig}")
        st.caption("Starting values come from the latest actual year in the data when possible; 'seniors per staff' is a planning assumption you should set.")

    # ---- Which barangays are shown? ------------------------------------------
    visible = [b for b in ctx["barangays"] if b in ssri_table.index]
    if group != "All barangays" and w:
        tier = group.split()[0]
        visible = [b for b in visible if ssri_table.loc[b, "tier"] == tier]
    if not visible:
        cards_box.info("No barangay matches the chosen group and filters.")
        for t in tabs:
            with t:
                st.info("No barangay matches the chosen group and filters.")
        return

    wi = ins.what_if(base.loc[visible], a)
    total = wi.loc["TOTAL"]

    # ---- Per-barangay expected values from the forecasts ----------------------
    fs = fcs["seniors_60plus"]
    fs_y = fs[(fs["year"] == fyear) & fs["barangay"].isin(visible)].set_index("barangay")
    exp_seniors = fs_y["forecast"].reindex(visible).fillna(base.loc[visible, "seniors_last"])
    last_total = base.loc[visible, "seniors_last"].sum()
    pen = fcs.get("pension_recipients", pd.DataFrame())
    pen_y = pen[(pen["year"] == fyear) & pen["barangay"].isin(visible)].set_index("barangay") if not pen.empty else pd.DataFrame()
    req_exp = base.loc[visible, "requests_expected"] if "requests_expected" in base.columns else None
    budget_assist = float(req_exp.sum() * a["cost_per_request"]) if req_exp is not None else np.nan

    # ---- Cards at the top ---------------------------------------------------
    with cards_box:
        cards([("Expected seniors", format_int(exp_seniors.sum())),
               ("Change vs latest year", f"{format_num(ins.pct_change(last_total, exp_seniors.sum()))}%"),
               ("Expected pension recipients", format_int(pen_y["forecast"].sum()) if not pen_y.empty else "n/a"),
               ("Expected assistance requests", format_int(req_exp.sum()) if req_exp is not None else "n/a"),
               ("Estimated assistance budget (PHP)", format_int(budget_assist) if pd.notna(budget_assist) else "n/a")])
        st.caption(f"Forecast year {fyear}; {len(visible)} barangay(s) shown. Budget = expected requests x average cost per request (editable in the What-If Planner).")

    # ---- TAB 1: expected demand ------------------------------------------------
    with tabs[0]:
        rows = pd.DataFrame({"Barangay": visible})
        rows["Seniors, latest actual"] = base.loc[visible, "seniors_last"].to_numpy()
        rows[f"Expected seniors {fyear}"] = exp_seniors.to_numpy()
        rows["95% range"] = [ins_range(fs_y, b) for b in visible]
        rows["MAPE (%)"] = fs_y["MAPE"].reindex(visible).round(1).to_numpy()
        if not pen_y.empty:
            rows[f"Expected pension recipients {fyear}"] = pen_y["forecast"].reindex(visible).to_numpy()
        if req_exp is not None:
            rows[f"Expected assistance requests {fyear}"] = req_exp.round(0).to_numpy()
            rows["Estimated assistance budget (PHP)"] = (req_exp * a["cost_per_request"]).round(0).to_numpy()
        st.dataframe(rows.round(1), use_container_width=True, hide_index=True)
        st.caption("Each barangay is forecast on its own with its best-tested model (quick ARIMA search). MAPE is the average test error; read forecasts with their range.")

        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure()
            fig.add_trace(go.Bar(name="Latest actual", x=visible, y=base.loc[visible, "seniors_last"], marker_color=BLUE))
            fig.add_trace(go.Bar(name=f"Expected {fyear}", x=visible, y=exp_seniors.to_numpy(), marker_color=ORANGE))
            fig.update_layout(barmode="group")
            show(style_fig(fig, "Seniors: latest actual and expected"), "p5_bar")
        with c2:
            mf = mdl.municipality_from_barangays(fs[fs["barangay"].isin(visible)])
            last_hist = hist[hist["barangay"].isin(visible)].groupby("year")["seniors_60plus"].sum()
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=last_hist.index, y=last_hist.values, mode="lines+markers", name="History", line=dict(color=BLUE, width=3)))
            if not mf.empty:
                fx = [int(last_hist.index[-1])] + mf["year"].astype(int).tolist()
                lv = float(last_hist.iloc[-1])
                fig.add_trace(go.Scatter(x=fx + fx[::-1], y=[lv] + mf["hi95"].tolist() + ([lv] + mf["lo95"].tolist())[::-1], fill="toself",
                                         fillcolor="rgba(0,114,178,0.16)", line=dict(width=0), hoverinfo="skip", name="95% range (approx.)"))
                fig.add_trace(go.Scatter(x=fx, y=[lv] + mf["forecast"].tolist(), mode="lines+markers", name="Forecast", line=dict(color=ORANGE, width=3, dash="dash")))
            fig.update_xaxes(dtick=1, tickformat="d", title="Year")
            fig.update_yaxes(rangemode="tozero")
            show(style_fig(fig, "Total seniors in the shown barangays"), "p5_total")
            st.caption("The total's range adds the barangay ranges in quadrature, so it is an approximation.")

    # ---- TAB 2: priority groups + recommended actions ------------------------
    with tabs[1]:
        if not w:
            st.info("Priority groups need the pension and vulnerability columns. They are missing in this data, so only the expected demand is shown.")
        else:
            cols = st.columns(3)
            for c, tier in zip(cols, ["High", "Medium", "Low"]):
                names = [b for b in visible if ssri_table.loc[b, "tier"] == tier]
                c.markdown(ins.badge_html(tier) + f" &nbsp; **{len(names)} barangay(s)**", unsafe_allow_html=True)
                c.write(", ".join(names) if names else "None")
            rec = ins.recommendations(ssri_table.loc[visible], w, a, fyear)
            st.markdown("#### Recommended budget, staffing and service actions")
            st.markdown(_recommendation_html(rec.sort_values("SSRI", ascending=False)), unsafe_allow_html=True)
            st.caption("Priority colours: red = High, amber = Medium, green = Low (each also has a shape and a word). " + ins.DISCLAIMER)

    # ---- TAB 3: SSRI --------------------------------------------------------------
    with tabs[2]:
        if not w:
            st.info("The SSRI needs at least one of: pension columns (indigent_identified, pension_recipients, indigent_awaiting_pension) or "
                    "vulnerability columns (living_alone, with_disability). None is available here.")
        else:
            if skipped:
                st.info("These SSRI parts are not available in this data and were left out: " + ", ".join(skipped) + ". The other weights were rescaled to 100.")
            st.caption("Weights used: " + ", ".join(f"{ins.SSRI_PARTS[p]} {v:.0f}" for p, v in w.items())
                       + ". Each part is scaled 0 to 100 across all barangays. Tiers: High 60 and above, Medium 40 to 59, Low below 40.")
            show_t = ssri_table.loc[visible].copy()
            table = pd.DataFrame({"Rank": show_t["rank"].astype(int), "Barangay": show_t.index, "SSRI": show_t["ssri"].round(1), "Priority": show_t["tier"]})
            for p in w:
                table[ins.SSRI_PARTS[p]] = show_t[f"score_{p}"].round(0).to_numpy()
            st.dataframe(table.sort_values("Rank"), use_container_width=True, hide_index=True)
            b = show_t.sort_values("ssri")
            fig = go.Figure(go.Bar(x=b["ssri"], y=b.index, orientation="h", marker_color=[TIER_COLOR_MAP[t] for t in b["tier"]],
                                   text=[f"{v:.0f} ({t})" for v, t in zip(b["ssri"], b["tier"])], textposition="outside"))
            fig.update_xaxes(title="SSRI (0 to 100)", range=[0, 115])
            show(style_fig(fig, f"Senior Service Readiness Index for {fyear}", max(380, 28 * len(b) + 120)), "p5_ssri_bar")

            chosen = st.selectbox("Barangay for the radar chart", visible, key="p5_radar_b")
            theta = [ins.SSRI_PARTS[p] for p in w]
            vals = [float(ssri_table.loc[chosen, f"score_{p}"]) for p in w]
            avg = [float(ssri_table[f"score_{p}"].mean()) for p in w]
            fig = go.Figure()
            fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=theta + theta[:1], fill="toself", name=chosen, line=dict(color=BLUE, width=3)))
            fig.add_trace(go.Scatterpolar(r=avg + avg[:1], theta=theta + theta[:1], name="Average of all barangays", line=dict(color=ORANGE, width=3, dash="dash")))
            fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100], visible=True)))
            show(style_fig(fig, f"SSRI parts for {chosen}", 440), "p5_radar")
            st.info("**Why is this barangay ranked here?** " + ins.why_ranked(chosen, ssri_table, w))

    # ---- TAB 4: What-If outputs -------------------------------------------------
    with tabs[3]:
        show_cols = [c for c in ["Expected seniors", "Expected pension recipients", "Annual pension budget (PHP)", "Expected assistance requests",
                                 "Assistance budget (PHP)", "Staff needed", "Change in seniors vs latest (%)", "Change in recipients vs latest (%)",
                                 "Change in assistance budget vs latest (%)", "Change in staff vs latest"] if c in wi.columns]
        out = wi[show_cols].round(1).reset_index().rename(columns={"index": "Barangay"})
        st.markdown(f"**Results for {fyear}** (the last row is the total of the shown barangays)")
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Expected seniors", format_int(total["Expected seniors"]), f"{format_num(total['Change in seniors vs latest (%)'])}% vs latest")
        if "Annual pension budget (PHP)" in wi.columns:
            t2.metric("Annual pension budget (PHP)", format_int(total["Annual pension budget (PHP)"]),
                      f"{format_num(total.get('Change in recipients vs latest (%)'))}% recipients vs latest")
        if "Assistance budget (PHP)" in wi.columns:
            t3.metric("Assistance budget (PHP)", format_int(total["Assistance budget (PHP)"]))
        t4.metric("Staff needed", format_int(total["Staff needed"]), f"{int(total['Change in staff vs latest']):+d} vs latest")
        if "Annual pension budget (PHP)" not in wi.columns:
            st.info("Pension outputs are hidden because indigent_identified or pension_recipients is not in this data.")
        st.dataframe(out, use_container_width=True, hide_index=True)

        b1, b2, b3 = st.columns([1, 1, 2])
        b1.button("Reset to defaults", key=f"wi_reset_{sig}", on_click=_reset_planner, args=(sig, defaults), use_container_width=True)
        if b2.button("Add this scenario to the report", key=f"wi_add_{sig}", use_container_width=True):
            scen = {"Scenario": f"Scenario {len(st.session_state.get('scenarios', [])) + 1}", "Forecast year": int(fyear),
                    "Monthly pension (PHP)": a["monthly_pension"], "Target coverage (%)": a["coverage"],
                    "Cost per request (PHP)": a["cost_per_request"], "Seniors per staff": a["seniors_per_staff"],
                    "Growth adjustment (%)": a["growth_adj"], "Barangays included": len(visible)}
            for k_ in ["Expected seniors", "Expected pension recipients", "Annual pension budget (PHP)", "Assistance budget (PHP)", "Staff needed"]:
                if k_ in wi.columns and pd.notna(total[k_]):
                    scen[k_] = round(float(total[k_]))
            st.session_state.setdefault("scenarios", []).append(scen)
        n_saved = len(st.session_state.get("scenarios", []))
        if n_saved:
            b3.success(f"{n_saved} scenario(s) saved for the report.")
            if b3.button("Clear saved scenarios", key=f"wi_clear_{sig}"):
                st.session_state["scenarios"] = []
                st.rerun()
            st.dataframe(pd.DataFrame(st.session_state["scenarios"]), use_container_width=True, hide_index=True)

    high = [b for b in visible if w and ssri_table.loc[b, "tier"] == "High"]
    interpretation(ins.decision_interpretation(exp_seniors.sum(), last_total, fyear, len(high), high,
                                               total.get("Annual pension budget (PHP)"), total.get("Assistance budget (PHP)")))


def ins_range(fs_y: pd.DataFrame, b: str) -> str:
    """'low to high' text for one barangay's 95% range."""
    if b in fs_y.index:
        return f"{format_int(fs_y.loc[b, 'lo95'])} to {format_int(fs_y.loc[b, 'hi95'])}"
    return "-"


# ===========================================================================
# FIGURE 6 - REPORTING
# ===========================================================================
def page_reporting(ctx: dict) -> None:
    page_header(ctx, 6, "Reporting")
    st.warning(ins.DISCLAIMER)
    df = ctx["df"]
    years = ctx["years"]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        rtype = st.selectbox("Report type", rpt.REPORT_TYPES, key="p6_type")
    with c2:
        if len(years) > 1:
            y0, y1 = st.slider("Period (history years)", years[0], years[-1], (ctx["y0"], ctx["y1"]), key="p6_period")
        else:
            y0 = y1 = years[0]
            st.caption(f"Only one year of data ({years[0]}).")
    with c3:
        horizon = st.slider("Forecast years ahead", 1, 5, int(st.session_state.get("s_horizon", 3)), key="p6_horizon")
    with c4:
        barangay = st.selectbox("Barangay", ctx["all_barangays"], key="p6_barangay", disabled=(rtype != "Barangay profile"))

    scenarios = st.session_state.get("scenarios", [])
    try:
        with st.spinner("Building the report..."):
            doc = rpt.build_report(df, rtype, int(y0), int(y1), barangay if rtype == "Barangay profile" else None, int(horizon),
                                   ctx["is_demo"], scenarios, None, st.session_state.get("k_choice") or None)
    except ValueError as exc:
        st.warning(f"The report cannot be built: {exc}")
        return

    n_tables = sum(1 for s in doc["sections"] if s.get("table") is not None and not s["table"].empty)
    cards([("Report", rtype), ("Period", doc["period"]), ("Sections", str(len(doc["sections"]))), ("Saved scenarios", str(len(scenarios)))])

    # Downloads (both files must be non-empty)
    d1, d2 = st.columns(2)
    try:
        pdf_bytes, xlsx_bytes = rpt.make_pdf(doc), rpt.make_excel(doc)
    except Exception as exc:  # shown to the user, not hidden
        st.error(f"The files could not be created: {type(exc).__name__}: {exc}")
        return
    stamp = doc["generated"].replace(" ", "_").replace(":", "")
    d1.download_button("Download PDF", pdf_bytes, f"senior_report_{stamp}.pdf", "application/pdf", key="dl_pdf", use_container_width=True)
    d2.download_button("Download Excel", xlsx_bytes, f"senior_report_{stamp}.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="dl_xlsx", use_container_width=True)

    st.subheader("Report preview")
    with st.container(border=True):
        if doc["demo"]:
            st.markdown(f'<div class="demo-banner">{escape(doc["demo_banner"])}</div>', unsafe_allow_html=True)
        st.markdown(f"### {doc['title']}")
        st.caption(f"Period: {doc['period']}  |  Generated: {doc['generated']}")
        st.write(doc["disclaimer"])
        st.caption(doc["privacy"])
        for sec in doc["sections"]:
            st.markdown(f"**{sec['heading']}**")
            for p in sec["paras"]:
                st.write(p)
            t = sec.get("table")
            if t is not None and not t.empty:
                st.dataframe(t, use_container_width=True, hide_index=True)
    interpretation(f"This {rtype.lower()} covers {doc['period']} and has {len(doc['sections'])} sections with {n_tables} table(s). "
                   f"It was built from the loaded data ({'demo data' if ctx['is_demo'] else ctx['data_name']}) and includes forecasts with prediction ranges "
                   f"and test errors, a cluster summary, recommendations and {len(scenarios)} saved What-If scenario(s).")
