"""
Ferry Demand Forecasting Dashboard
==================================
Run with:  streamlit run app.py

Features
--------
* Future demand forecast charts with confidence-interval bands
* Model selection & side-by-side model comparison
* Forecast horizon selector (15 min - 2 h)
* Select any date & time as the forecast origin
* Predicted vs. actual comparison (forecast window + trailing backtest)

Data
----xx
The app looks for CSV files in a ``ferry_artifacts/`` folder next to this file
(or the working directory). You can also upload a CSV from the sidebar. If no
data is found it falls back to a realistic synthetic demo dataset, so the app
always starts without errors.

Dependencies: streamlit, pandas, numpy, altair (altair ships with streamlit).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------------------------------- #
# Page configuration (must be the first Streamlit call)
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Ferry Demand Forecasting",
    page_icon="⛴️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
STEP_MIN = 15                    # data granularity in minutes
SPD = 24 * 60 // STEP_MIN        # steps per day  (96)
SPW = 7 * SPD                    # steps per week (672)
MAX_H = 8                        # max horizon in steps (2 h)
TRAIN_WINDOW = 28 * SPD          # ridge training window (4 weeks)
MIN_TRAIN = SPW                  # earliest origin usable for training rows
MIN_BT = SPW + 2 * SPD           # earliest origin of the backtest window
MIN_ORIGIN = SPW + 4 * SPD       # earliest selectable forecast origin
MIN_POINTS = MIN_ORIGIN + SPD    # minimum history required (~12 days)

HORIZONS = {
    "15 min": 1,
    "30 min": 2,
    "45 min": 3,
    "1 h": 4,
    "1 h 15 min": 5,
    "1 h 30 min": 6,
    "1 h 45 min": 7,
    "2 h": 8,
}

M_RIDGE = "Ridge Regression"
M_MOM = "Profile + Momentum"
M_PROF = "Weekly Profile Average"
M_NAIVE = "Seasonal Naive"
M_ENS = "Ensemble"
BASE_MODELS = [M_RIDGE, M_MOM, M_PROF, M_NAIVE]
ALL_MODELS = BASE_MODELS + [M_ENS]

MODEL_INFO = {
    M_RIDGE: "Direct multi-horizon ridge regression on recent lags, same-time "
             "yesterday / last week, weekly profile and calendar features.",
    M_MOM: "Weekly profile scaled by recent over/under-performance, with the "
           "adjustment fading out over the horizon.",
    M_PROF: "Average of the same time slot over the previous 4 weeks.",
    M_NAIVE: "Repeats the value from exactly one week earlier.",
    M_ENS: "Simple average of the four base models.",
}

MODEL_COLORS = {
    M_RIDGE: "#2563eb",
    M_MOM: "#f59e0b",
    M_PROF: "#8b5cf6",
    M_NAIVE: "#ef4444",
    M_ENS: "#14b8a6",
}
ACTUAL_COLOR = "#10b981"
FORECAST_COLOR = "#2563eb"
Y_LABEL = "Demand (per 15 min)"


# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
def inject_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
        [data-testid="stMetric"] {
            border: 1px solid rgba(128,128,128,0.25);
            border-radius: 12px;
            padding: 14px 18px;
            background: rgba(128,128,128,0.06);
        }
        [data-testid="stMetricLabel"] {opacity: 0.75;}
        .app-title {font-size: 2rem; font-weight: 700; margin-bottom: 0;}
        .app-sub {opacity: 0.7; margin-top: 0.1rem; margin-bottom: 1.2rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def find_artifact_dir() -> Path | None:
    for base in (Path(__file__).resolve().parent, Path.cwd()):
        d = base / "ferry_artifacts"
        if d.is_dir():
            return d
    return None


def list_files(folder: Path | None, patterns: tuple[str, ...]) -> list[Path]:
    if folder is None:
        return []
    out: list[Path] = []
    for pat in patterns:
        out.extend(sorted(folder.rglob(pat)))
    return out


@st.cache_data(show_spinner=False)
def make_demo_data(end_str: str) -> pd.Series:
    """Synthetic 15-minute ferry passenger demand (~45 days)."""
    rng = np.random.default_rng(42)
    end = pd.Timestamp(end_str).floor("15min")
    idx = pd.date_range(end=end, periods=45 * SPD, freq="15min")
    n = len(idx)
    hr = idx.hour.to_numpy() + idx.minute.to_numpy() / 60.0
    dow = idx.dayofweek.to_numpy()

    def bump(c: float, w: float) -> np.ndarray:
        return np.exp(-0.5 * ((hr - c) / w) ** 2)

    weekday = bump(8, 1.3) + 0.9 * bump(17.5, 1.6) + 0.25 * bump(13, 3)
    weekend = 0.55 * bump(11.5, 2.8) + 0.45 * bump(16, 2.5)
    shape = np.where(dow < 5, weekday, weekend)
    trend = 1 + 0.10 * np.linspace(0, 1, n)

    day_id = (idx.normalize() - idx.normalize()[0]).days.to_numpy()
    n_days = int(day_id.max()) + 1
    day_factor = np.clip(rng.normal(1.0, 0.07, n_days), 0.6, 1.3)
    day_factor[rng.choice(n_days, size=2, replace=False)] *= 0.65  # disruptions
    level = (60 * shape * trend + 2) * day_factor[day_id]

    noise = pd.Series(rng.normal(0, 1, n)).ewm(alpha=0.5).mean().to_numpy()
    y = np.maximum(level + noise * (0.07 * level + 1.5), 0).round()
    return pd.Series(y, index=idx, name="demand")


def _guess_time_col(df: pd.DataFrame) -> str:
    hints = [c for c in df.columns if any(k in str(c).lower() for k in ("time", "date", "stamp", "ds"))]
    others = [c for c in df.columns if c not in hints]
    for c in hints + others:
        if c in others and pd.api.types.is_numeric_dtype(df[c]):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(df[c].head(300), errors="coerce")
        if parsed.notna().mean() > 0.9:
            return c
    return df.columns[0]


def _guess_value_col(df: pd.DataFrame, tcol: str) -> str | None:
    nums = [c for c in df.columns if c != tcol and pd.api.types.is_numeric_dtype(df[c])]
    if not nums:
        return None
    for key in ("demand", "passenger", "pax", "count", "ticket", "volume", "load", "y"):
        for c in nums:
            if key in str(c).lower():
                return c
    return nums[0]


def to_grid(df: pd.DataFrame, tcol: str, vcol: str, agg: str) -> pd.Series:
    """Convert a raw table to a regular, gap-free 15-minute series."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = pd.to_datetime(df[tcol], errors="coerce")
    s = pd.Series(pd.to_numeric(df[vcol], errors="coerce").to_numpy(), index=t).dropna()
    s = s[s.index.notna()].sort_index()
    if getattr(s.index, "tz", None) is not None:
        s.index = s.index.tz_localize(None)
    s = s.resample("15min").agg("sum" if agg == "sum" else "mean")
    s = s.interpolate(limit_direction="both").clip(lower=0)
    s.name = "demand"
    return s


@st.cache_data(show_spinner=False)
def read_csv_cached(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


def load_series() -> tuple[pd.Series, str]:
    """Sidebar-driven data selection. Always returns a usable series."""
    demo = make_demo_data(pd.Timestamp.now().strftime("%Y-%m-%d"))
    folder = find_artifact_dir()
    csvs = list_files(folder, ("*.csv",))
    options = ["Demo data (synthetic)", "CSV from ferry_artifacts/", "Upload CSV"]
    default_idx = 1 if csvs else 0

    st.sidebar.markdown("### 1 · Data")
    source = st.sidebar.radio("Data source", options, index=default_idx, label_visibility="collapsed")

    raw: pd.DataFrame | None = None
    label = options[0]
    try:
        if source == options[1]:
            if not csvs:
                st.sidebar.info("No CSV files found in a `ferry_artifacts/` folder. Using demo data.")
            else:
                rel = [str(p.relative_to(folder)) for p in csvs]
                choice = st.sidebar.selectbox("File", rel)
                p = folder / choice
                raw = read_csv_cached(str(p), p.stat().st_mtime)
                label = f"ferry_artifacts/{choice}"
        elif source == options[2]:
            up = st.sidebar.file_uploader("Upload a CSV", type=["csv"])
            if up is not None:
                raw = pd.read_csv(up)
                label = up.name
    except Exception as exc:  # noqa: BLE001
        st.sidebar.error(f"Could not read file: {exc}")
        raw = None

    if raw is None or raw.empty:
        return demo, options[0]

    try:
        tdef = _guess_time_col(raw)
        cols = list(raw.columns)
        tcol = st.sidebar.selectbox("Timestamp column", cols, index=cols.index(tdef))
        vdef = _guess_value_col(raw, tcol)
        num_cols = [c for c in cols if c != tcol and pd.api.types.is_numeric_dtype(raw[c])]
        if not num_cols:
            st.sidebar.error("No numeric column found. Using demo data.")
            return demo, options[0]
        vcol = st.sidebar.selectbox("Demand column", num_cols, index=num_cols.index(vdef) if vdef in num_cols else 0)
        agg = st.sidebar.radio("Aggregate to 15 min by", ["sum", "mean"], horizontal=True)
        series = to_grid(raw, tcol, vcol, agg)
        if len(series) < MIN_POINTS:
            st.sidebar.error(
                f"Need at least {MIN_POINTS} 15-min intervals (~{MIN_POINTS // SPD} days) "
                f"but found {len(series)}. Using demo data."
            )
            return demo, options[0]
        return series, label
    except Exception as exc:  # noqa: BLE001
        st.sidebar.error(f"Could not parse data ({exc}). Using demo data.")
        return demo, options[0]


# --------------------------------------------------------------------------- #
# Forecasting engine (vectorised numpy; no heavy dependencies)
# --------------------------------------------------------------------------- #
def build_context(series: pd.Series):
    """Extend the series by MAX_H future steps so indexing past the end is safe."""
    ts = series.index
    ext = ts.append(
        pd.date_range(ts[-1] + pd.Timedelta(minutes=STEP_MIN), periods=MAX_H, freq=f"{STEP_MIN}min")
    )
    y = np.concatenate([series.to_numpy(float), np.full(MAX_H, np.nan)])
    slot = (ext.hour * 60 + ext.minute).to_numpy() // STEP_MIN
    dow = ext.dayofweek.to_numpy()
    return ext, y, slot, dow, len(series)


def _lagged(y: np.ndarray, idx: np.ndarray, lag: int) -> np.ndarray:
    j = idx - lag
    out = np.full(len(idx), np.nan)
    ok = j >= 0
    out[ok] = y[j[ok]]
    return out


def _profile(y: np.ndarray, idx: np.ndarray, weeks: int = 4) -> np.ndarray:
    stack = np.vstack([_lagged(y, idx, SPW * k) for k in range(1, weeks + 1)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmean(stack, axis=0)


def pred_naive(y, o, h):
    out = _lagged(y, o + h, SPW)
    return np.where(np.isnan(out), y[o], out)


def pred_profile(y, o, h):
    out = _profile(y, o + h)
    return np.where(np.isnan(out), y[o], out)


def pred_momentum(y, o, h):
    base = pred_profile(y, o, h)
    recent = np.mean([y[o - j] for j in range(4)], axis=0)
    prof_recent = np.mean([np.nan_to_num(_profile(y, o - j), nan=0.0) for j in range(4)], axis=0)
    ratio = np.clip((recent + 1.0) / (prof_recent + 1.0), 0.5, 2.0)
    weight = 0.85 ** h
    return np.maximum(base * (1.0 + (ratio - 1.0) * weight), 0.0)


def _ridge_features(y, slot, dow, o, h):
    tgt = o + h
    cols = [y[o - j] for j in range(8)]
    cols += [_lagged(y, tgt, SPD), _lagged(y, tgt, SPW), _profile(y, tgt)]
    ang = 2 * np.pi * slot[tgt] / SPD
    cols += [np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)]
    cols += [(dow[tgt] == d).astype(float) for d in range(7)]
    X = np.column_stack(cols)
    return np.where(np.isnan(X), y[o][:, None], X)


def ridge_fit(y, slot, dow, train_o, h, alpha: float = 5.0):
    """Fit a direct h-step-ahead ridge model; returns a predict(origins) function."""
    X = _ridge_features(y, slot, dow, train_o, h)
    tgt = y[train_o + h]
    ok = np.isfinite(tgt) & np.isfinite(X).all(axis=1)
    X, tgt = X[ok], tgt[ok]
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    pen = alpha * np.eye(Z.shape[1])
    pen[0, 0] = 0.0
    A = Z.T @ Z + pen
    b = Z.T @ tgt
    try:
        w = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(A, b, rcond=None)[0]

    def predict(o: np.ndarray) -> np.ndarray:
        Xo = _ridge_features(y, slot, dow, o, h)
        Zo = np.column_stack([np.ones(len(Xo)), (Xo - mu) / sd])
        return np.maximum(Zo @ w, 0.0)

    return predict


def run_models(ctx, t: int, H: int) -> dict:
    """
    Produce, for every model:
      pred   - forecast for steps 1..H after origin index t
      resid  - list (per horizon step) of out-of-sample backtest errors
               (actual - predicted) over the trailing 7 days
      bt_*   - backtest predictions/actuals/indices for the selected horizon
    """
    _, y, slot, dow, _ = ctx
    bt_start = max(MIN_BT, t - SPW)
    res = {m: {"pred": np.zeros(H), "resid": []} for m in ALL_MODELS}
    fo = np.array([t])

    for h in range(1, H + 1):
        bo = np.arange(bt_start, t - h + 1)
        act = y[bo + h]
        tr_fc = np.arange(max(MIN_TRAIN, t - TRAIN_WINDOW), t - h + 1)
        tr_bt = np.arange(max(MIN_TRAIN, bt_start - TRAIN_WINDOW), bt_start - h)
        r_fc = ridge_fit(y, slot, dow, tr_fc, h)
        r_bt = ridge_fit(y, slot, dow, tr_bt, h)

        fc = {
            M_RIDGE: float(r_fc(fo)[0]),
            M_MOM: float(pred_momentum(y, fo, h)[0]),
            M_PROF: float(pred_profile(y, fo, h)[0]),
            M_NAIVE: float(pred_naive(y, fo, h)[0]),
        }
        bt = {
            M_RIDGE: r_bt(bo),
            M_MOM: pred_momentum(y, bo, h),
            M_PROF: pred_profile(y, bo, h),
            M_NAIVE: pred_naive(y, bo, h),
        }
        fc[M_ENS] = float(np.mean([fc[m] for m in BASE_MODELS]))
        bt[M_ENS] = np.mean([bt[m] for m in BASE_MODELS], axis=0)

        for m in ALL_MODELS:
            res[m]["pred"][h - 1] = fc[m]
            res[m]["resid"].append(act - bt[m])
            if h == H:
                res[m]["bt_idx"] = bo + h
                res[m]["bt_pred"] = bt[m]
                res[m]["bt_act"] = act
    return res


@st.cache_data(show_spinner="Running forecast models…", max_entries=64)
def cached_run(_ctx, data_id: str, t: int, H: int) -> dict:
    return run_models(_ctx, t, H)


def interval_frame(ctx, res_m: dict, t: int, H: int, conf: float) -> pd.DataFrame:
    """Forecast table with empirical prediction interval and actuals (if known)."""
    ext, y, _, _, _ = ctx
    steps = np.arange(1, H + 1)
    pred = res_m["pred"]
    q_lo = np.array([np.quantile(r, (1 - conf) / 2) for r in res_m["resid"]])
    q_hi = np.array([np.quantile(r, 1 - (1 - conf) / 2) for r in res_m["resid"]])
    lo = np.maximum(np.minimum(pred + q_lo, pred), 0.0)
    hi = np.maximum(pred + q_hi, pred)
    return pd.DataFrame(
        {
            "time": ext[t + steps],
            "forecast": pred,
            "lower": lo,
            "upper": hi,
            "actual": y[t + steps],
        }
    )


def error_metrics(act: np.ndarray, pred: np.ndarray) -> dict:
    ok = np.isfinite(act) & np.isfinite(pred)
    if ok.sum() == 0:
        return {"MAE": np.nan, "RMSE": np.nan, "WAPE %": np.nan, "Bias": np.nan}
    e = act[ok] - pred[ok]
    denom = np.abs(act[ok]).sum()
    return {
        "MAE": float(np.mean(np.abs(e))),
        "RMSE": float(np.sqrt(np.mean(e ** 2))),
        "WAPE %": float(100 * np.abs(e).sum() / denom) if denom > 0 else np.nan,
        "Bias": float(np.mean(-e)),  # positive = over-forecast
    }


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
def _origin_rule(origin: pd.Timestamp):
    return (
        alt.Chart(pd.DataFrame({"time": [origin]}))
        .mark_rule(color="#94a3b8", strokeDash=[5, 4], strokeWidth=1.5)
        .encode(x="time:T")
    )


def _tt_time():
    return alt.Tooltip("time:T", title="Time", format="%a %d %b, %H:%M")


def forecast_chart(ctx, t: int, H: int, fdf: pd.DataFrame, ctx_hours: int) -> alt.Chart:
    ext, y, _, _, n = ctx
    start = max(0, t - ctx_hours * 4)
    end = min(n - 1, t + H)
    hist = pd.DataFrame({"time": ext[start:end + 1], "value": y[start:end + 1], "series": "Actual"})

    origin_row = pd.DataFrame({"time": [ext[t]], "value": [y[t]], "series": "Forecast"})
    fline = pd.concat(
        [origin_row, fdf[["time", "forecast"]].rename(columns={"forecast": "value"}).assign(series="Forecast")],
        ignore_index=True,
    )
    band = pd.concat(
        [
            pd.DataFrame({"time": [ext[t]], "lower": [y[t]], "upper": [y[t]]}),
            fdf[["time", "lower", "upper"]],
        ],
        ignore_index=True,
    )
    lines = pd.concat([hist, fline], ignore_index=True)

    color = alt.Color(
        "series:N",
        scale=alt.Scale(domain=["Actual", "Forecast"], range=[ACTUAL_COLOR, FORECAST_COLOR]),
        legend=alt.Legend(title=None, orient="top"),
    )
    band_l = (
        alt.Chart(band)
        .mark_area(opacity=0.2, color=FORECAST_COLOR)
        .encode(x=alt.X("time:T", title=None), y=alt.Y("lower:Q", title=Y_LABEL), y2="upper:Q")
    )
    line_l = (
        alt.Chart(lines)
        .mark_line(strokeWidth=2.4)
        .encode(
            x=alt.X("time:T", title=None),
            y=alt.Y("value:Q", title=Y_LABEL),
            color=color,
            tooltip=[_tt_time(), alt.Tooltip("series:N", title="Series"), alt.Tooltip("value:Q", title="Demand", format=".1f")],
        )
    )
    pts = (
        alt.Chart(fline.iloc[1:])
        .mark_point(filled=True, size=55, color=FORECAST_COLOR)
        .encode(x="time:T", y="value:Q")
    )
    return alt.layer(band_l, line_l, pts, _origin_rule(ext[t])).properties(height=420)


def comparison_chart(ctx, t: int, H: int, res: dict, models: list[str], ctx_hours: int) -> alt.Chart:
    ext, y, _, _, n = ctx
    start = max(0, t - ctx_hours * 4)
    end = min(n - 1, t + H)
    frames = [pd.DataFrame({"time": ext[start:end + 1], "value": y[start:end + 1], "series": "Actual"})]
    for m in models:
        steps = np.arange(0, H + 1)
        vals = np.concatenate([[y[t]], res[m]["pred"]])
        frames.append(pd.DataFrame({"time": ext[t + steps], "value": vals, "series": m}))
    df = pd.concat(frames, ignore_index=True)
    domain = ["Actual"] + models
    rng = [ACTUAL_COLOR] + [MODEL_COLORS[m] for m in models]
    line = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.2, point=False)
        .encode(
            x=alt.X("time:T", title=None),
            y=alt.Y("value:Q", title=Y_LABEL),
            color=alt.Color("series:N", scale=alt.Scale(domain=domain, range=rng), legend=alt.Legend(title=None, orient="top")),
            tooltip=[_tt_time(), alt.Tooltip("series:N", title="Series"), alt.Tooltip("value:Q", title="Demand", format=".1f")],
        )
    )
    return alt.layer(line, _origin_rule(ext[t])).properties(height=400)


def backtest_series_chart(ctx, res_m: dict, bt_lo: float, bt_hi: float, last_n: int) -> alt.Chart:
    ext = ctx[0]
    idx = res_m["bt_idx"][-last_n:]
    pred = res_m["bt_pred"][-last_n:]
    act = res_m["bt_act"][-last_n:]
    times = ext[idx]
    band = pd.DataFrame({"time": times, "lower": np.maximum(pred + bt_lo, 0), "upper": pred + bt_hi})
    lines = pd.concat(
        [
            pd.DataFrame({"time": times, "value": act, "series": "Actual"}),
            pd.DataFrame({"time": times, "value": pred, "series": "Predicted"}),
        ],
        ignore_index=True,
    )
    b = (
        alt.Chart(band)
        .mark_area(opacity=0.18, color=FORECAST_COLOR)
        .encode(x=alt.X("time:T", title=None), y=alt.Y("lower:Q", title=Y_LABEL), y2="upper:Q")
    )
    l = (
        alt.Chart(lines)
        .mark_line(strokeWidth=1.8)
        .encode(
            x=alt.X("time:T", title=None),
            y=alt.Y("value:Q", title=Y_LABEL),
            color=alt.Color("series:N", scale=alt.Scale(domain=["Actual", "Predicted"], range=[ACTUAL_COLOR, FORECAST_COLOR]), legend=alt.Legend(title=None, orient="top")),
            tooltip=[_tt_time(), alt.Tooltip("series:N", title="Series"), alt.Tooltip("value:Q", title="Demand", format=".1f")],
        )
    )
    return alt.layer(b, l).properties(height=340)


def scatter_chart(act: np.ndarray, pred: np.ndarray) -> alt.Chart:
    df = pd.DataFrame({"Actual": act, "Predicted": pred})
    top = float(max(np.nanmax(act), np.nanmax(pred), 1.0))
    diag = pd.DataFrame({"Actual": [0.0, top], "Predicted": [0.0, top]})
    pts = (
        alt.Chart(df)
        .mark_circle(size=28, opacity=0.45, color=FORECAST_COLOR)
        .encode(
            x=alt.X("Actual:Q", title="Actual"),
            y=alt.Y("Predicted:Q", title="Predicted"),
            tooltip=[alt.Tooltip("Actual:Q", format=".1f"), alt.Tooltip("Predicted:Q", format=".1f")],
        )
    )
    line = alt.Chart(diag).mark_line(color="#94a3b8", strokeDash=[5, 4]).encode(x="Actual:Q", y="Predicted:Q")
    return alt.layer(pts, line).properties(height=300)


def residual_hist(err: np.ndarray) -> alt.Chart:
    df = pd.DataFrame({"error": err})
    return (
        alt.Chart(df)
        .mark_bar(color=FORECAST_COLOR, opacity=0.8)
        .encode(
            x=alt.X("error:Q", bin=alt.Bin(maxbins=30), title="Error (actual − predicted)"),
            y=alt.Y("count()", title="Count"),
        )
        .properties(height=300)
    )


def horizon_error_chart(res: dict, models: list[str], H: int) -> alt.Chart:
    rows = []
    for m in models:
        for h in range(1, H + 1):
            rows.append({"Model": m, "Horizon (min)": h * STEP_MIN, "MAE": float(np.mean(np.abs(res[m]["resid"][h - 1])))})
    df = pd.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_line(point=True, strokeWidth=2)
        .encode(
            x=alt.X("Horizon (min):Q", title="Horizon (minutes)"),
            y=alt.Y("MAE:Q", title="Backtest MAE"),
            color=alt.Color("Model:N", scale=alt.Scale(domain=models, range=[MODEL_COLORS[m] for m in models]), legend=alt.Legend(title=None, orient="top")),
            tooltip=["Model:N", "Horizon (min):Q", alt.Tooltip("MAE:Q", format=".2f")],
        )
        .properties(height=300)
    )


def metric_bar_chart(df: pd.DataFrame, col: str) -> alt.Chart:
    d = df[["Model", col]].dropna()
    return (
        alt.Chart(d)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            y=alt.Y("Model:N", sort="x", title=None),
            x=alt.X(f"{col}:Q", title=col),
            color=alt.Color("Model:N", scale=alt.Scale(domain=list(MODEL_COLORS), range=list(MODEL_COLORS.values())), legend=None),
            tooltip=["Model:N", alt.Tooltip(f"{col}:Q", format=".2f")],
        )
        .properties(height=300)
    )


# --------------------------------------------------------------------------- #
# Main app
# --------------------------------------------------------------------------- #
def fmt_ts(ts: pd.Timestamp) -> str:
    return ts.strftime("%a %d %b %Y, %H:%M")


def main() -> None:
    inject_css()
    st.markdown('<p class="app-title">⛴️ Ferry Demand Forecasting</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="app-sub">Short-term passenger demand forecasts with prediction intervals, '
        "model comparison and predicted-vs-actual analysis.</p>",
        unsafe_allow_html=True,
    )

    # ---- Data -------------------------------------------------------------
    series, source_label = load_series()
    ctx = build_context(series)
    ext, y, _, _, n = ctx
    data_id = f"{source_label}|{n}|{series.index[0]}|{float(series.sum()):.2f}"

    # ---- Forecast origin --------------------------------------------------
    st.sidebar.markdown("### 2 · Forecast origin")
    min_ts, max_ts = ext[MIN_ORIGIN], ext[n - 1]
    default_date = max(min_ts.date(), (max_ts - pd.Timedelta(days=1)).date())
    sel_date = st.sidebar.date_input(
        "Date", value=default_date, min_value=min_ts.date(), max_value=max_ts.date()
    )
    time_opts = [f"{h:02d}:{m:02d}" for h in range(24) for m in range(0, 60, STEP_MIN)]
    sel_time = st.sidebar.selectbox("Time", time_opts, index=time_opts.index("08:00"))

    origin_req = pd.Timestamp(f"{sel_date} {sel_time}")
    t = int(round((origin_req - ext[0]) / pd.Timedelta(minutes=STEP_MIN)))
    t_clamped = int(np.clip(t, MIN_ORIGIN, n - 1))
    if t_clamped != t:
        st.sidebar.warning(
            f"Selected time is outside the available range; using {fmt_ts(ext[t_clamped])}."
        )
    t = t_clamped

    # ---- Horizon / model / interval --------------------------------------
    st.sidebar.markdown("### 3 · Forecast settings")
    hz_label = st.sidebar.select_slider("Forecast horizon", options=list(HORIZONS.keys()), value="1 h")
    H = HORIZONS[hz_label]
    model = st.sidebar.selectbox("Model", ALL_MODELS, index=0)
    st.sidebar.caption(MODEL_INFO[model])
    conf_pct = st.sidebar.radio("Confidence interval", [80, 90, 95], index=1, horizontal=True, format_func=lambda v: f"{v}%")
    conf = conf_pct / 100.0
    ctx_hours = st.sidebar.slider("History shown (hours)", 3, 48, 12, step=1)

    compare_models = st.sidebar.multiselect("Models to compare", ALL_MODELS, default=ALL_MODELS)

    with st.sidebar.expander("About the data"):
        st.write(f"**Source:** {source_label}")
        st.write(f"**Range:** {fmt_ts(series.index[0])} → {fmt_ts(series.index[-1])}")
        st.write(f"**Observations:** {n:,} × 15 min")
        folder = find_artifact_dir()
        model_files = list_files(folder, ("*.pkl", "*.joblib", "*.pt", "*.h5", "*.keras", "*.onnx", "*.json"))
        if model_files:
            st.write(f"**Model artifacts detected:** {len(model_files)}")
            for p in model_files[:10]:
                st.caption(p.name)

    # ---- Compute ----------------------------------------------------------
    res = cached_run(ctx, data_id, t, H)
    fdf = interval_frame(ctx, res[model], t, H, conf)
    origin_ts = ext[t]
    window_end = ext[t + H]
    has_actual = bool(np.isfinite(fdf["actual"]).all())

    st.markdown(
        f"**Forecast origin:** {fmt_ts(origin_ts)} &nbsp;·&nbsp; **Horizon:** {hz_label} "
        f"(→ {window_end.strftime('%H:%M')}) &nbsp;·&nbsp; **Model:** {model}"
    )

    tab_fc, tab_cmp, tab_pva = st.tabs(["📈 Demand Forecast", "🧪 Model Comparison", "🎯 Predicted vs Actual"])

    # ======================= TAB 1 : FORECAST ==============================
    with tab_fc:
        k1, k2, k3, k4 = st.columns(4)
        nxt = float(fdf["forecast"].iloc[0])
        k1.metric("Next 15 min", f"{nxt:,.0f}", delta=f"{nxt - float(y[t]):+,.0f} vs last obs.")
        pk = int(fdf["forecast"].idxmax())
        k2.metric("Peak in horizon", f"{fdf['forecast'].iloc[pk]:,.0f}", delta=fdf["time"].iloc[pk].strftime("at %H:%M"), delta_color="off")
        k3.metric("Total expected demand", f"{fdf['forecast'].sum():,.0f}")
        k4.metric(f"{conf_pct}% interval (final step)", f"{fdf['lower'].iloc[-1]:,.0f} – {fdf['upper'].iloc[-1]:,.0f}")

        st.altair_chart(forecast_chart(ctx, t, H, fdf, ctx_hours).interactive())
        st.caption(
            f"Shaded band = {conf_pct}% prediction interval from the model's out-of-sample errors over "
            "the previous 7 days. Dashed vertical line = forecast origin."
        )

        with st.expander("Forecast table", expanded=True):
            tbl = fdf.copy()
            tbl["error"] = tbl["actual"] - tbl["forecast"]
            tbl["time"] = tbl["time"].dt.strftime("%a %d %b %H:%M")
            tbl = tbl.rename(
                columns={"time": "Time", "forecast": "Forecast", "lower": f"Lower {conf_pct}%", "upper": f"Upper {conf_pct}%", "actual": "Actual", "error": "Error"}
            ).round(1)
            st.dataframe(tbl, hide_index=True)
            st.download_button(
                "⬇ Download forecast (CSV)",
                data=tbl.to_csv(index=False).encode("utf-8"),
                file_name=f"forecast_{origin_ts.strftime('%Y%m%d_%H%M')}_{hz_label.replace(' ', '')}.csv",
                mime="text/csv",
            )

    # ======================= TAB 2 : COMPARISON ============================
    with tab_cmp:
        if not compare_models:
            st.info("Select at least one model under **Models to compare** in the sidebar.")
        else:
            st.altair_chart(comparison_chart(ctx, t, H, res, compare_models, ctx_hours).interactive())

            rows = []
            for m in compare_models:
                bt = error_metrics(res[m]["bt_act"], res[m]["bt_pred"])
                row = {"Model": m, **bt}
                win = error_metrics(fdf["actual"].to_numpy(), res[m]["pred"]) if has_actual else {"MAE": np.nan}
                row["Window MAE"] = win["MAE"]
                rows.append(row)
            mdf = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
            mdf.insert(0, "Rank", np.arange(1, len(mdf) + 1))

            st.markdown(f"#### Backtest accuracy — trailing 7 days, {hz_label} ahead")
            best = mdf.iloc[0]
            st.success(f"Best model by RMSE: **{best['Model']}** (RMSE {best['RMSE']:.2f}, MAE {best['MAE']:.2f}).")
            show = mdf.round(2)
            if not has_actual:
                show = show.drop(columns=["Window MAE"])
            st.dataframe(show, hide_index=True)
            st.caption("Bias > 0 means over-forecasting. WAPE = Σ|error| / Σ actual. 'Window MAE' uses the actual values inside the current forecast window (if already observed).")

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**RMSE by model**")
                st.altair_chart(metric_bar_chart(mdf, "RMSE"))
            with c2:
                st.markdown("**Error growth with horizon**")
                st.altair_chart(horizon_error_chart(res, compare_models, H))

    # ======================= TAB 3 : PREDICTED VS ACTUAL ===================
    with tab_pva:
        rm = res[model]
        st.markdown(f"#### {model} — predicted vs actual")

        a1, a2, a3, a4 = st.columns(4)
        if has_actual:
            win = error_metrics(fdf["actual"].to_numpy(), fdf["forecast"].to_numpy())
            inside = int(((fdf["actual"] >= fdf["lower"]) & (fdf["actual"] <= fdf["upper"])).sum())
            a1.metric("Window MAE", f"{win['MAE']:.2f}")
            a2.metric("Window RMSE", f"{win['RMSE']:.2f}")
            a3.metric("Window WAPE", f"{win['WAPE %']:.1f}%")
            a4.metric(f"Inside {conf_pct}% band", f"{inside} / {H}")
        else:
            st.info("Actual values for this forecast window are not available yet (origin is at the end of the data). Showing the trailing backtest only.")

        if has_actual:
            wdf = fdf.copy()
            wlong = pd.concat(
                [
                    wdf[["time", "actual"]].rename(columns={"actual": "value"}).assign(series="Actual"),
                    wdf[["time", "forecast"]].rename(columns={"forecast": "value"}).assign(series="Predicted"),
                ],
                ignore_index=True,
            )
            band = wdf[["time", "lower", "upper"]]
            b = alt.Chart(band).mark_area(opacity=0.18, color=FORECAST_COLOR).encode(
                x=alt.X("time:T", title=None), y=alt.Y("lower:Q", title=Y_LABEL), y2="upper:Q"
            )
            l = alt.Chart(wlong).mark_line(point=True, strokeWidth=2.2).encode(
                x=alt.X("time:T", title=None),
                y=alt.Y("value:Q", title=Y_LABEL),
                color=alt.Color("series:N", scale=alt.Scale(domain=["Actual", "Predicted"], range=[ACTUAL_COLOR, FORECAST_COLOR]), legend=alt.Legend(title=None, orient="top")),
                tooltip=[_tt_time(), alt.Tooltip("series:N", title="Series"), alt.Tooltip("value:Q", title="Demand", format=".1f")],
            )
            st.markdown("**Selected forecast window**")
            st.altair_chart(alt.layer(b, l).properties(height=300))

        q_lo = float(np.quantile(rm["resid"][H - 1], (1 - conf) / 2))
        q_hi = float(np.quantile(rm["resid"][H - 1], 1 - (1 - conf) / 2))
        st.markdown(f"**Trailing backtest — {hz_label}-ahead predictions vs actuals (last 72 h before origin)**")
        st.altair_chart(backtest_series_chart(ctx, rm, q_lo, q_hi, last_n=72 * 4).interactive())

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Predicted vs actual (7-day backtest)**")
            st.altair_chart(scatter_chart(rm["bt_act"], rm["bt_pred"]))
        with c2:
            st.markdown("**Error distribution**")
            st.altair_chart(residual_hist(rm["bt_act"] - rm["bt_pred"]))

        bt = error_metrics(rm["bt_act"], rm["bt_pred"])
        st.caption(
            f"Backtest ({len(rm['bt_act'])} forecasts): MAE {bt['MAE']:.2f} · RMSE {bt['RMSE']:.2f} · "
            f"WAPE {bt['WAPE %']:.1f}% · Bias {bt['Bias']:+.2f}. Models are refit without using the backtest "
            "period, so these are genuine out-of-sample errors."
        )


main()
