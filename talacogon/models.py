"""
models.py
---------
The data-mining part:
  1) Time-series forecasting: Holt's exponential smoothing, ARIMA (small
     search chosen by AIC), and a linear regression trend.
  2) K-Means clustering of barangays (with PCA for a 2D picture).

Rules followed here
  * Forecasts always come with 80% and 95% prediction ranges and with errors
    (MAE, RMSE, MAPE) measured on a hold-out of the last years.
  * Forecasts are never negative, and counts are rounded.
  * If a model cannot be fitted, we say so and use the next model.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from data_utils import cache_data, has_col

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TARGETS = {
    "seniors_60plus": "Seniors (60 and over)",
    "pension_recipients": "Pension recipients",
    "medical_requests": "Medical requests",
    "burial_requests": "Burial requests",
    "financial_requests": "Financial requests",
    "health_consultations": "Health consultations",
    "assistance_amount_php": "Assistance amount (PHP)",
}
MODEL_NAMES = ["Holt", "ARIMA", "Linear trend"]
AUTO = "Recommended (lowest RMSE)"
Z80 = 1.2816   # normal multiplier for an 80% range
Z95 = 1.9600   # normal multiplier for a 95% range
SHORT_SERIES_YEARS = 6
KMEANS_SEED = 42

CLUSTER_FEATURES = ["senior_share_pct", "growth_rate_pct", "pension_coverage_pct", "living_alone_share_pct"]

# Errors we expect from model fitting. Anything else is a real bug and is NOT hidden.
FIT_ERRORS = (ValueError, ArithmeticError, np.linalg.LinAlgError, RuntimeError, ImportError)


def available_targets(df: pd.DataFrame) -> dict:
    """Only the targets that exist (and have data) in this dataset."""
    return {k: v for k, v in TARGETS.items() if has_col(df, k)}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def prep_series(years, values) -> pd.Series:
    """Make a clean yearly series: sorted, no gaps, no NaN/inf (gaps interpolated)."""
    s = pd.Series(list(values), index=list(years), dtype=float)
    s = s.replace([np.inf, -np.inf], np.nan)
    s = s[~s.index.duplicated(keep="first")].sort_index()
    s = s.dropna(how="all")
    if s.empty:
        return s
    first, last = s.dropna().index.min(), s.dropna().index.max()
    full = pd.RangeIndex(int(first), int(last) + 1)
    s = s.reindex(full).interpolate(limit_direction="both").dropna()
    s.index = s.index.astype(int)
    return s


def holdout_size(n: int) -> int:
    """How many final years to hold out for testing. 0 means 'too short to test'."""
    if n < 5:
        return 0
    if n <= 15:
        return 3 if n >= 9 else 2      # last 3 years, or 2 for shorter series
    return max(3, int(round(0.2 * n)))  # about 20% for long series


def compute_metrics(actual, predicted) -> dict:
    """MAE, RMSE and MAPE. MAPE skips zero actuals so we never divide by zero."""
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if a.size == 0 or p.size != a.size:
        return {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan}
    err = a - p
    nonzero = a != 0
    mape = float(np.mean(np.abs(err[nonzero] / a[nonzero])) * 100) if nonzero.any() else np.nan
    return {"MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err ** 2))), "MAPE": mape}


# ---------------------------------------------------------------------------
# The three models. Each returns (mean forecast, standard error, info dict).
# ---------------------------------------------------------------------------
def _fit_linear(y: np.ndarray, steps: int, **_):
    """Straight-line trend (ordinary least squares) with a proper prediction error."""
    n = len(y)
    if n < 2:
        raise ValueError("Linear trend needs at least 2 years.")
    x = np.arange(n, dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (intercept + slope * x)
    sigma = float(np.sqrt(np.sum(resid ** 2) / max(n - 2, 1)))
    xf = np.arange(n, n + steps, dtype=float)
    mean = intercept + slope * xf
    sxx = float(np.sum((x - x.mean()) ** 2))
    se = sigma * np.sqrt(1 + 1 / n + (xf - x.mean()) ** 2 / sxx)
    return mean, se, {}


def _fit_holt(y: np.ndarray, steps: int, **_):
    """Holt's exponential smoothing (level + trend)."""
    if len(y) < 4:
        raise ValueError("Holt needs at least 4 years.")
    from statsmodels.tsa.holtwinters import Holt  # imported here so a missing library gives a clear message

    with warnings.catch_warnings():
        # Convergence chatter is noise; real errors still raise exceptions.
        warnings.simplefilter("ignore", category=RuntimeWarning)
        warnings.simplefilter("ignore", category=FutureWarning)
        warnings.simplefilter("ignore", category=UserWarning)
        fit = Holt(np.asarray(y, dtype=float), initialization_method="estimated").fit()
    mean = np.asarray(fit.forecast(steps), dtype=float)
    resid = np.asarray(fit.resid, dtype=float)
    sigma = float(np.sqrt(np.sum(resid ** 2) / max(len(y) - 3, 1)))
    h = np.arange(1, steps + 1, dtype=float)
    se = sigma * np.sqrt(h)  # simple approximation: the range widens with the horizon
    if not np.all(np.isfinite(mean)):
        raise ValueError("Holt produced non-finite numbers.")
    return mean, se, {}


def _arima_orders(fast: bool):
    """Small search grid. Full: p, d, q each 0 to 2. Fast (used for many barangays): 0 to 1."""
    top = 2 if not fast else 1
    return [(p, d, q) for p in range(top + 1) for d in range(top + 1) for q in range(top + 1)]


def _fit_arima(y: np.ndarray, steps: int, order=None, fast: bool = False, **_):
    """ARIMA. If no order is given we try a small grid and keep the lowest AIC."""
    if len(y) < 5:
        raise ValueError("ARIMA needs at least 5 years.")
    from statsmodels.tsa.arima.model import ARIMA

    y = np.asarray(y, dtype=float)

    def fit_one(od):
        d = od[1]
        trend = "c" if d == 0 else ("t" if d == 1 else "n")  # constant, drift, or none
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # many harmless warnings on tiny series
            return ARIMA(y, order=od, trend=trend).fit()

    result, best_order, best_aic = None, order, np.inf
    if order is not None:
        result = fit_one(order)
    else:
        for od in _arima_orders(fast):
            try:
                res = fit_one(od)
            except FIT_ERRORS:
                continue  # this one order failed; try the next
            aic = float(res.aic)
            if np.isfinite(aic) and aic < best_aic:
                result, best_order, best_aic = res, od, aic
    if result is None:
        raise ValueError("no ARIMA order could be fitted to this series.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pred = result.get_forecast(steps)
        mean = np.asarray(pred.predicted_mean, dtype=float)
        se = np.asarray(pred.se_mean, dtype=float)
    if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(se))):
        raise ValueError("ARIMA produced non-finite numbers.")
    return mean, se, {"order": best_order}


_FITTERS = {"Holt": _fit_holt, "ARIMA": _fit_arima, "Linear trend": _fit_linear}
_MIN_YEARS = {"Holt": 4, "ARIMA": SHORT_SERIES_YEARS, "Linear trend": 2}  # total years needed to fit


def _to_frame(last_year: int, mean, se) -> pd.DataFrame:
    """Turn mean and standard error into rounded, non-negative forecast + ranges."""
    steps = len(mean)
    out = pd.DataFrame({"year": np.arange(last_year + 1, last_year + 1 + steps)})
    mean = np.maximum(np.asarray(mean, dtype=float), 0)
    se = np.nan_to_num(np.asarray(se, dtype=float), nan=0.0, posinf=0.0)
    out["forecast"] = np.round(mean)
    for name, z in (("80", Z80), ("95", Z95)):
        out[f"lo{name}"] = np.round(np.maximum(mean - z * se, 0))
        out[f"hi{name}"] = np.round(np.maximum(mean + z * se, 0))
    # Keep the order lo95 <= lo80 <= forecast <= hi80 <= hi95 after rounding
    out["lo80"] = np.minimum(out["lo80"], out["forecast"])
    out["hi80"] = np.maximum(out["hi80"], out["forecast"])
    out["lo95"] = np.minimum(out["lo95"], out["lo80"])
    out["hi95"] = np.maximum(out["hi95"], out["hi80"])
    return out


def _run_one_model(name: str, s: pd.Series, horizon: int, fast: bool) -> dict:
    """Fit one model: test it on the hold-out, then refit on all years and forecast."""
    y = s.to_numpy(dtype=float)
    n = len(y)
    fit = _FITTERS[name]
    result = {"ok": False, "msg": "", "forecast": None, "metrics": {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan}, "info": {}}

    h = holdout_size(n)
    info_train: dict = {}
    if h > 0 and n - h >= _MIN_YEARS_TRAIN[name]:
        mean_t, _, info_train = fit(y[:-h], h, fast=fast)
        result["metrics"] = compute_metrics(y[-h:], np.maximum(mean_t, 0))
        result["holdout_years"] = [int(v) for v in s.index[-h:]]
        result["holdout_pred"] = [float(v) for v in np.maximum(mean_t, 0)]
    else:
        result["msg"] = "Too few years to test this model on a hold-out; errors are not available."
    # Final fit on all years (ARIMA re-uses the order that the training fit chose)
    kwargs = {"order": info_train.get("order")} if name == "ARIMA" and info_train.get("order") else {}
    mean, se, info = fit(y, horizon, fast=fast, **kwargs)
    result["forecast"] = _to_frame(int(s.index[-1]), mean, se)
    result["info"] = info
    result["ok"] = True
    return result


# Years needed in the TRAINING part, per model (so the hold-out test can run)
_MIN_YEARS_TRAIN = {"Holt": 4, "ARIMA": 5, "Linear trend": 3}


@cache_data
def forecast_series(years: tuple, values: tuple, horizon: int = 3, model_choice: str = AUTO, fast: bool = False) -> dict:
    """
    Forecast one yearly series with all models and pick one.

    Returns a dict with:
      ok, used (model name), forecast (DataFrame), table (model comparison),
      recommended, messages (list of friendly text), short (bool), n_years, hist (DataFrame)
    """
    horizon = int(min(max(horizon, 1), 5))
    s = prep_series(years, values)
    out = {"ok": False, "used": None, "forecast": None, "table": pd.DataFrame(), "recommended": None,
           "messages": [], "short": False, "n_years": int(len(s)), "hist": pd.DataFrame(), "models": {}}
    if len(s) < 2:
        out["messages"].append("Not enough data: at least 2 years with numbers are needed to forecast.")
        return out
    out["hist"] = pd.DataFrame({"year": s.index.to_numpy(), "value": s.to_numpy()})
    n = len(s)
    out["short"] = n < SHORT_SERIES_YEARS
    if out["short"]:
        out["messages"].append(
            f"Short series ({n} years): use with caution. Only the linear trend and Holt are used; ARIMA needs a longer history."
        )

    # Fit every model that is long enough; remember failures
    for name in MODEL_NAMES:
        minimum = _MIN_YEARS[name]
        if n < minimum:
            out["models"][name] = {"ok": False, "msg": f"Needs at least {minimum} years (this series has {n}).",
                                   "metrics": {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan}}
            continue
        try:
            out["models"][name] = _run_one_model(name, s, horizon, fast)
        except FIT_ERRORS as exc:
            out["models"][name] = {"ok": False, "msg": f"{name} could not be fitted: {exc}",
                                   "metrics": {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan}}

    # Comparison table
    rows = []
    for name in MODEL_NAMES:
        m = out["models"][name]
        rows.append({"Model": name, "MAE": m["metrics"]["MAE"], "RMSE": m["metrics"]["RMSE"], "MAPE (%)": m["metrics"]["MAPE"],
                     "Status": "OK" if m["ok"] else "Not used", "Note": m.get("msg", "")})
    table = pd.DataFrame(rows)
    ok_models = [nm for nm in MODEL_NAMES if out["models"][nm]["ok"]]
    scored = table[(table["Status"] == "OK") & table["RMSE"].notna()]
    if not scored.empty:
        recommended = str(scored.sort_values("RMSE").iloc[0]["Model"])
    else:  # no test errors available: prefer the simple, stable models
        recommended = next((nm for nm in ["Linear trend", "Holt", "ARIMA"] if nm in ok_models), None)
    table["Recommended"] = np.where(table["Model"] == recommended, "Recommended", "")
    out["table"], out["recommended"] = table, recommended

    # Choose the model to show: the user's choice, else the next best one
    wanted = recommended if model_choice in (AUTO, None) else model_choice
    order = [wanted] + [m for m in [recommended, "Holt", "Linear trend", "ARIMA"] if m != wanted]
    used = None
    for cand in order:
        if cand and cand in out["models"] and out["models"][cand]["ok"]:
            used = cand
            break
    if used is None:
        out["messages"].append("No model could be fitted to this series. Please check the data.")
        return out
    if wanted and wanted != used:
        why = out["models"].get(wanted, {}).get("msg", "it could not be used")
        out["messages"].append(f"{wanted} was not available ({why}) so {used} is shown instead.")
    out["used"], out["ok"] = used, True
    out["forecast"] = out["models"][used]["forecast"]
    if np.isnan(out["models"][used]["metrics"]["RMSE"]):
        out["messages"].append("Errors (MAE, RMSE, MAPE) could not be measured for this model because the series is too short.")
    return out


def series_for(df: pd.DataFrame, target: str, barangay: str | None) -> tuple[tuple, tuple]:
    """Get (years, values) for one barangay, or for the municipality (barangay=None)."""
    if barangay is None:
        g = df.groupby("year")[target].sum(min_count=1).dropna()
    else:
        g = df[df["barangay"] == barangay].groupby("year")[target].sum(min_count=1).dropna()
    return tuple(int(i) for i in g.index), tuple(float(v) for v in g.to_numpy())


def forecast_for(df: pd.DataFrame, target: str, barangay: str | None, horizon: int, model_choice: str = AUTO, fast: bool = False) -> dict:
    """Convenience: forecast the municipality or one barangay."""
    years, values = series_for(df, target, barangay)
    return forecast_series(years, values, int(horizon), model_choice, fast)


@cache_data
def forecast_all_barangays(df_small: pd.DataFrame, target: str, horizon: int, model_choice: str = AUTO) -> pd.DataFrame:
    """
    Forecast one target for EVERY barangay (uses the quick ARIMA search to stay fast).
    Returns a long table: barangay, year, forecast, lo80, hi80, lo95, hi95, model, short,
    MAE, RMSE, MAPE. Barangays that cannot be forecast are listed in the 'failed' attribute.
    """
    frames, failed = [], []
    for b in sorted(df_small["barangay"].unique()):
        res = forecast_for(df_small, target, b, horizon, model_choice, fast=True)
        if not res["ok"]:
            failed.append(b)
            continue
        f = res["forecast"].copy()
        f.insert(0, "barangay", b)
        met = res["models"][res["used"]]["metrics"]
        f["model"], f["short"] = res["used"], res["short"]
        f["MAE"], f["RMSE"], f["MAPE"] = met["MAE"], met["RMSE"], met["MAPE"]
        frames.append(f)
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["barangay", "year", "forecast", "lo80", "hi80", "lo95", "hi95", "model", "short", "MAE", "RMSE", "MAPE"])
    out.attrs["failed"] = failed
    return out


def municipality_from_barangays(fc: pd.DataFrame) -> pd.DataFrame:
    """Add up barangay forecasts. The range is combined in quadrature (an approximation)."""
    if fc.empty:
        return pd.DataFrame(columns=["year", "forecast", "lo80", "hi80", "lo95", "hi95"])
    g = fc.groupby("year")
    out = g["forecast"].sum().to_frame("forecast")
    for lvl in ("80", "95"):
        lo_w = (fc["forecast"] - fc[f"lo{lvl}"]) ** 2
        hi_w = (fc[f"hi{lvl}"] - fc["forecast"]) ** 2
        out[f"lo{lvl}"] = (out["forecast"] - np.sqrt(lo_w.groupby(fc["year"]).sum())).clip(lower=0).round()
        out[f"hi{lvl}"] = (out["forecast"] + np.sqrt(hi_w.groupby(fc["year"]).sum())).round()
    return out.reset_index()


# ---------------------------------------------------------------------------
# K-MEANS clustering of barangays
# ---------------------------------------------------------------------------
def describe_centroid(z: dict) -> str:
    """Plain-language name from standardized centroid values (z-scores)."""
    threshold = 0.5
    phrases = []  # (strength, text)

    def add(key, high_text, low_text):
        v = z.get(key)
        if v is None or not np.isfinite(v):
            return
        if v > threshold:
            phrases.append((abs(v), high_text))
        elif v < -threshold:
            phrases.append((abs(v), low_text))

    add("growth_rate_pct", "high growth", "low growth")
    add("pension_coverage_pct", "high pension coverage", "low pension coverage")
    add("senior_share_pct", "high senior share", "low senior share")
    add("living_alone_share_pct", "many living alone", "few living alone")
    if not phrases:
        return "Average profile"
    phrases.sort(key=lambda t: -t[0])
    text = ", ".join(p for _, p in phrases[:2])
    return text[0].upper() + text[1:]


@cache_data
def run_kmeans(snap: pd.DataFrame, k: int | None = None) -> dict:
    """
    Cluster barangays of ONE year. `snap` has columns: barangay + the feature columns.
    Steps: fill small gaps with the median, StandardScaler, K-Means for k = 2..6,
    pick the best silhouette (or the user's k), PCA to 2D for the scatter plot.
    """
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.metrics import davies_bouldin_score, silhouette_score
    from sklearn.preprocessing import StandardScaler

    res = {"ok": False, "msg": "", "notes": []}
    feats = [f for f in CLUSTER_FEATURES if f in snap.columns and snap[f].notna().any()]
    if len(feats) < 2:
        res["msg"] = ("Clustering needs at least 2 profile measures (senior share, growth, pension coverage, living alone). "
                      "This data has too few of them for the chosen year.")
        return res
    data = snap[["barangay"] + feats].drop_duplicates(subset="barangay").reset_index(drop=True)
    n = len(data)
    if n < 3:
        res["msg"] = f"Clustering needs at least 3 barangays; this view has {n}."
        return res
    X = data[feats].replace([np.inf, -np.inf], np.nan)
    n_filled = int(X.isna().sum().sum())
    if n_filled:
        res["notes"].append(f"{n_filled} missing value(s) were replaced by the median of the barangays before clustering.")
    X = X.fillna(X.median()).fillna(0.0)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X.to_numpy(dtype=float))

    ks = list(range(2, min(6, n - 1) + 1))
    fits, rows = {}, []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)  # repeated points: harmless
        for kk in ks:
            km = KMeans(n_clusters=kk, random_state=KMEANS_SEED, n_init=10).fit(Xs)
            labels = km.labels_
            ok_labels = 2 <= len(set(labels)) <= n - 1
            sil = float(silhouette_score(Xs, labels)) if ok_labels else np.nan
            dbi = float(davies_bouldin_score(Xs, labels)) if ok_labels else np.nan
            fits[kk] = km
            rows.append({"k": kk, "inertia": float(km.inertia_), "silhouette": sil, "davies_bouldin": dbi})
    ktable = pd.DataFrame(rows)
    sil_ok = ktable["silhouette"].notna()
    best_k = int(ktable.loc[ktable["silhouette"].idxmax(), "k"]) if sil_ok.any() else ks[0]
    chosen = best_k
    if k is not None and k != 0:
        if k in fits:
            chosen = int(k)
        else:
            chosen = min(max(int(k), ks[0]), ks[-1])
            res["notes"].append(f"With {n} barangays the number of clusters can be {ks[0]} to {ks[-1]}; using {chosen}.")
    km = fits[chosen]
    labels = km.labels_

    # PCA to 2D for the scatter plot
    n_comp = min(2, len(feats), n)
    coords = PCA(n_components=n_comp, random_state=KMEANS_SEED).fit_transform(Xs)
    if coords.shape[1] == 1:
        coords = np.hstack([coords, np.zeros((n, 1))])

    # Names from the standardized centroids; make names unique
    z_centers = pd.DataFrame(km.cluster_centers_, columns=feats)
    raw_centers = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=feats)
    names = [describe_centroid(z_centers.iloc[i].to_dict()) for i in range(chosen)]
    seen: dict = {}
    for i, nm in enumerate(names):
        seen[nm] = seen.get(nm, 0) + 1
        if names.count(nm) > 1:
            names[i] = f"{nm} ({chr(64 + seen[nm])})"

    members = data[["barangay"]].copy()
    members["cluster"] = labels + 1
    members["cluster_name"] = [names[l] for l in labels]
    members["pc1"], members["pc2"] = coords[:, 0], coords[:, 1]
    members = pd.concat([members, data[feats]], axis=1)

    summary = []
    for c in range(chosen):
        mem = members[members["cluster"] == c + 1]
        row = {"cluster": c + 1, "cluster_name": names[c], "size": int(len(mem)), "members": list(mem["barangay"])}
        for f in feats:
            row[f] = float(raw_centers.iloc[c][f])
        summary.append(row)
    res.update({"ok": True, "features": feats, "k_table": ktable, "best_k": best_k, "chosen_k": chosen,
                "members": members, "summary": pd.DataFrame(summary), "n_barangays": n})
    return res


def compute_clusters(df: pd.DataFrame, year: int, k: int | None = None) -> dict:
    """Cluster the barangays for one year (k=None or 0 means 'best silhouette')."""
    cols = ["barangay"] + [c for c in CLUSTER_FEATURES if c in df.columns]
    snap = df.loc[df["year"] == year, cols]
    if snap.empty:
        return {"ok": False, "msg": f"No data for {year}.", "notes": []}
    return run_kmeans(snap, None if not k else int(k))
