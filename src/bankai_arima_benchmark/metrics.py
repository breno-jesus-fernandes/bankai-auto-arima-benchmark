"""Forecasting accuracy, tail-error, and stability diagnostics."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

PRIMARY_METRIC = "mase"

# Official metric of each competition, reported next to the universal MASE.
# sMAPE (and OWA, which embeds it) is only defined where y_t > 0; on the
# intermittent M5 and VN1 panels it is degenerate (0/0 and saturation at 200%).
NATIVE_METRICS: dict[str, tuple[str, ...]] = {
    "m1": ("smape", "owa"),
    "m3": ("smape", "owa"),
    "m4": ("smape", "owa"),
    "hierarchical": ("smape", "owa"),
    "m5": ("wape", "rmsse"),
    "vn1": ("vn1_score",),
}
SMAPE_SOURCES = frozenset({"m1", "m3", "m4", "hierarchical"})
# Per-series losses on which a paired equivalence test (TOST) may be run.
_EQUIVALENCE_BY_SOURCE: dict[str, tuple[str, ...]] = {
    "m5": ("mase", "rmsse"),
    "vn1": ("mase",),
}


def native_metrics(source: str) -> tuple[str, ...]:
    return NATIVE_METRICS.get(source, ())


def equivalence_metrics(source: str) -> tuple[str, ...]:
    """Per-series metrics allowed in equivalence tests for a dataset source."""
    if source in SMAPE_SOURCES:
        return ("mase", "smape")
    return _EQUIVALENCE_BY_SOURCE.get(source, ("mase",))


def assert_equivalence_metric_allowed(metric: str, source: str) -> None:
    """Reject equivalence tests on a metric that is pathological for the source."""
    if metric not in equivalence_metrics(source):
        raise ValueError(
            f"Equivalence testing on {metric!r} is not allowed for source {source!r}; "
            f"allowed: {', '.join(equivalence_metrics(source))}"
        )


def interval_score(y: np.ndarray, lower: np.ndarray, upper: np.ndarray, level: float) -> np.ndarray:
    """Winkler / interval score of a central ``level``% prediction interval (lower is better).

    ``IS_alpha = (U - L) + (2/alpha)(L - y)1{y < L} + (2/alpha)(y - U)1{y > U}`` with
    ``alpha = 1 - level/100``; a strictly proper scoring rule (Gneiting & Raftery, 2007).
    """
    alpha = 1.0 - float(level) / 100.0
    if not 0.0 < alpha < 1.0:
        raise ValueError("level must be in (0, 100)")
    y, lower, upper = (np.asarray(a, dtype=np.float64) for a in (y, lower, upper))
    return (upper - lower) + (2.0 / alpha) * np.maximum(lower - y, 0.0) + (2.0 / alpha) * np.maximum(y - upper, 0.0)


def msis(y: np.ndarray, lower: np.ndarray, upper: np.ndarray, level: float, scale: float) -> float:
    """Mean Scaled Interval Score: interval score over the in-sample seasonal-naive MAE."""
    if not scale > 0.0:
        return float("nan")
    return float(np.mean(interval_score(y, lower, upper, level)) / scale)


def _acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    xc = x - x.mean()
    denom = float(np.dot(xc, xc))
    if denom <= 0.0:
        return np.zeros(max_lag)
    return np.array([float(np.dot(xc[:-k], xc[k:])) / denom for k in range(1, max_lag + 1)])


def is_seasonal_m4(y: np.ndarray, m: int) -> bool:
    """M4 seasonality test: 90% autocorrelation test at lag ``m``."""
    n = len(y)
    if m <= 1 or n < 3 * m:
        return False
    r = _acf(np.asarray(y, dtype=np.float64), m)
    limit = 1.645 / np.sqrt(n) * np.sqrt(1.0 + 2.0 * float(np.sum(r[: m - 1] ** 2)))
    return bool(abs(r[m - 1]) > limit)


def _multiplicative_seasonal_indices(y: np.ndarray, m: int) -> np.ndarray:
    """Seasonal figure of a classical multiplicative decomposition (as R ``decompose``)."""
    n = len(y)
    if m % 2 == 0:
        weights = np.r_[0.5, np.ones(m - 1), 0.5] / m
    else:
        weights = np.ones(m) / m
    half = len(weights) // 2
    trend = np.full(n, np.nan)
    trend[half : n - half] = np.convolve(y, weights, mode="valid")
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = y / trend
    figure = np.array([np.nanmean(ratio[k::m]) for k in range(m)])
    return figure / np.mean(figure)


def naive2_forecast(y: np.ndarray, m: int, horizon: int) -> np.ndarray:
    """Naive2 benchmark of the M competitions (seasonally adjusted naive)."""
    y = np.asarray(y, dtype=np.float64)
    if is_seasonal_m4(y, m):
        figure = _multiplicative_seasonal_indices(y, m)
        if np.all(np.isfinite(figure)) and np.all(figure > 0.0):
            n = len(y)
            seasonal_last = figure[(n - 1) % m]
            future = figure[(n + np.arange(horizon)) % m]
            return (y[-1] / seasonal_last) * future
    return np.full(horizon, y[-1])


def _smape(yt: np.ndarray, yp: np.ndarray) -> float:
    denom = np.abs(yt) + np.abs(yp)
    denom = np.where(denom == 0.0, 1.0, denom)
    return float(200.0 * np.mean(np.abs(yt - yp) / denom))


def _rmsse_scale(train: np.ndarray) -> float:
    """M5 scale: mean squared one-step difference after the first non-zero observation."""
    nz = np.flatnonzero(train != 0.0)
    active = train[nz[0] :] if len(nz) else train
    if len(active) < 2:
        return 0.0
    return float(np.mean(np.diff(active) ** 2))


def compute_metrics(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    season_length: int,
    pred_col: str = "AutoARIMA",
    levels: tuple[float, ...] | list[float] = (),
    source: str | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compute global and per-series accuracy metrics plus anomaly diagnostics.

    ``MASE`` is the universal primary metric. With ``levels`` the empirical
    coverage, the scaled mean width and the ``MSIS`` of each interval are added.
    ``source`` selects the competition-native metrics (sMAPE/OWA only where
    ``y_t > 0``; WAPE/RMSSE for M5; VN1 Score for VN1).
    """
    from .engines import interval_columns, level_tag

    levels = tuple(float(lv) for lv in levels)
    want_owa = source in SMAPE_SOURCES
    want_rmsse = source == "m5"
    test_sorted = test_df[["unique_id", "ds", "y"]].sort_values(["unique_id", "ds"], kind="mergesort").reset_index(drop=True)
    pred_work = pred_df.reset_index() if "unique_id" not in pred_df.columns else pred_df
    bound_cols = [c for lv in levels for c in interval_columns(lv, pred_col)]
    missing = [c for c in bound_cols if c not in pred_work.columns]
    if missing:
        raise ValueError(f"Forecast frame lacks interval columns: {missing}")
    pred_sorted = (
        pred_work[["unique_id", "ds", pred_col, *bound_cols]]
        .sort_values(["unique_id", "ds"], kind="mergesort")
        .reset_index(drop=True)
    )

    if len(test_sorted) != len(pred_sorted):
        raise ValueError(f"Forecast row count {len(pred_sorted)} != test row count {len(test_sorted)}")
    if not (test_sorted["unique_id"].to_numpy() == pred_sorted["unique_id"].to_numpy()).all():
        raise ValueError("Forecast unique_id alignment mismatch against test set")

    y_true = test_sorted["y"].to_numpy(dtype=np.float64)
    y_pred = pred_sorted[pred_col].to_numpy(dtype=np.float64)

    # Precompute in-sample seasonal naive MAE and scale per series for MASE + blowup detection.
    train_sorted = train_df[["unique_id", "ds", "y"]].sort_values(["unique_id", "ds"], kind="mergesort")
    m = max(1, int(season_length))
    insample_scale: dict[Any, float] = {}
    max_abs_train: dict[Any, float] = {}
    naive2: dict[Any, np.ndarray] = {}
    rmsse_scale: dict[Any, float] = {}
    volume: dict[Any, float] = {}
    horizon_by_uid = test_sorted.groupby("unique_id", sort=False).size().to_dict()
    for uid, grp in train_sorted.groupby("unique_id", sort=False):
        vals = grp["y"].to_numpy(dtype=np.float64)
        if want_owa:
            naive2[uid] = naive2_forecast(vals, m, int(horizon_by_uid.get(uid, 0)))
        if want_rmsse:
            rmsse_scale[uid] = _rmsse_scale(vals)
            volume[uid] = float(np.sum(np.abs(vals[-28:])))
        max_abs_train[uid] = float(np.max(np.abs(vals))) if len(vals) else 1.0
        if len(vals) > m:
            scale = float(np.mean(np.abs(vals[m:] - vals[:-m])))
        elif len(vals) > 1:
            scale = float(np.mean(np.abs(vals[1:] - vals[:-1])))
        else:
            scale = 0.0
        insample_scale[uid] = scale

    # Per-series metrics
    joined = pd.DataFrame(
        {
            "unique_id": test_sorted["unique_id"].to_numpy(),
            "y_true": y_true,
            "y_pred": y_pred,
            **{c: pred_sorted[c].to_numpy(dtype=np.float64) for c in bound_cols},
        }
    )

    rows = []
    for uid, grp in joined.groupby("unique_id", sort=False):
        yt = grp["y_true"].to_numpy(dtype=np.float64)
        yp = grp["y_pred"].to_numpy(dtype=np.float64)
        has_nan = bool(np.isnan(yp).any())
        has_inf = bool(np.isinf(yp).any())
        finite = np.isfinite(yp)
        scale_max = max(max_abs_train.get(uid, 1.0), 1.0)
        is_extreme = bool((~finite).any() or np.max(np.abs(yp)) > 10.0 * scale_max)

        if finite.all():
            abs_err = np.abs(yt - yp)
            mae = float(np.mean(abs_err))
            rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
            denom = np.abs(yt) + np.abs(yp)
            denom = np.where(denom == 0.0, 1.0, denom)
            smape = float(200.0 * np.mean(abs_err / denom))
            sc = insample_scale.get(uid, 0.0)
            mase = float(mae / sc) if sc > 0.0 else float("nan")
        else:
            mae = rmse = smape = mase = float("nan")
        sc = insample_scale.get(uid, 0.0)

        row: dict[str, Any] = {
            "unique_id": uid,
            "smape": smape,
            "mase": mase,
            "mae": mae,
            "rmse": rmse,
            "has_nan": has_nan,
            "has_inf": has_inf,
            "is_extreme": is_extreme,
        }
        for lv in levels:
            tag = level_tag(lv)
            lo_col, hi_col = interval_columns(lv, pred_col)
            lo = grp[lo_col].to_numpy(dtype=np.float64)
            hi = grp[hi_col].to_numpy(dtype=np.float64)
            if np.isfinite(lo).all() and np.isfinite(hi).all():
                row[f"coverage_{tag}"] = float(np.mean((yt >= lo) & (yt <= hi)))
                row[f"width_{tag}"] = float(np.mean(hi - lo) / sc) if sc > 0.0 else float("nan")
                row[f"msis_{tag}"] = msis(yt, lo, hi, lv, sc)
            else:
                row[f"coverage_{tag}"] = row[f"width_{tag}"] = row[f"msis_{tag}"] = float("nan")
        if want_owa:
            n2 = naive2.get(uid)
            if n2 is not None and len(n2) == len(yt):
                row["naive2_smape"] = _smape(yt, n2)
                row["naive2_mase"] = float(np.mean(np.abs(yt - n2)) / sc) if sc > 0.0 else float("nan")
            else:
                row["naive2_smape"] = row["naive2_mase"] = float("nan")
        if want_rmsse:
            rs = rmsse_scale.get(uid, 0.0)
            row["rmsse"] = float(np.sqrt(np.mean((yt - yp) ** 2) / rs)) if rs > 0.0 and finite.all() else float("nan")
            row["volume_weight"] = volume.get(uid, 0.0)
        rows.append(row)

    per_series = pd.DataFrame(rows)
    finite_mask = np.isfinite(y_pred)
    finite_smape = per_series["smape"].dropna().to_numpy(dtype=np.float64)
    finite_mase = per_series["mase"].dropna().to_numpy(dtype=np.float64)

    if finite_mask.all():
        abs_err_all = np.abs(y_true - y_pred)
        denom_all = np.abs(y_true) + np.abs(y_pred)
        denom_all = np.where(denom_all == 0.0, 1.0, denom_all)
        global_smape = float(200.0 * np.mean(abs_err_all / denom_all))
        global_mae = float(np.mean(abs_err_all))
        global_rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        sum_true = float(np.sum(np.abs(y_true)))
        global_wape = float(100.0 * np.sum(abs_err_all) / sum_true) if sum_true > 0 else float("nan")
        global_bias_pct = float(100.0 * np.sum(y_pred - y_true) / sum_true) if sum_true > 0 else float("nan")
        global_vn1_score = float(global_wape + abs(global_bias_pct)) if np.isfinite(global_wape) else float("nan")
    else:
        global_smape = global_mae = global_rmse = global_wape = global_bias_pct = global_vn1_score = float("nan")

    def _quantiles(arr: np.ndarray) -> dict[str, float | None]:
        if len(arr) == 0:
            return {k: None for k in ("mean", "p50", "p90", "p95", "p99", "max")}
        return {
            "mean": float(np.mean(arr)),
            "p50": float(np.quantile(arr, 0.50)),
            "p90": float(np.quantile(arr, 0.90)),
            "p95": float(np.quantile(arr, 0.95)),
            "p99": float(np.quantile(arr, 0.99)),
            "max": float(np.max(arr)),
        }

    summary: dict[str, Any] = {
        "n_series": int(len(per_series)),
        "n_nan_series": int(per_series["has_nan"].sum()),
        "n_inf_series": int(per_series["has_inf"].sum()),
        "n_extreme_series": int(per_series["is_extreme"].sum()),
        "global_smape": global_smape if np.isfinite(global_smape) else None,
        "global_mae": global_mae if np.isfinite(global_mae) else None,
        "global_rmse": global_rmse if np.isfinite(global_rmse) else None,
        "global_wape": global_wape if np.isfinite(global_wape) else None,
        "global_bias_pct": global_bias_pct if np.isfinite(global_bias_pct) else None,
        "global_vn1_score": global_vn1_score if np.isfinite(global_vn1_score) else None,
        "series_smape": _quantiles(finite_smape),
        "series_mase": _quantiles(finite_mase),
        "primary_metric": PRIMARY_METRIC,
        # sMAPE fields are kept as diagnostics; on intermittent panels they are not interpretable.
        "smape_defined": (source in SMAPE_SOURCES) if source else None,
        "mean_mase": float(np.mean(finite_mase)) if len(finite_mase) else None,
        "median_mase": float(np.median(finite_mase)) if len(finite_mase) else None,
        "native_metrics": list(native_metrics(source)) if source else [],
        "equivalence_metrics": list(equivalence_metrics(source)) if source else [PRIMARY_METRIC],
    }

    def _nanmean(col: str) -> float | None:
        vals = per_series[col].to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        return float(np.mean(vals)) if len(vals) else None

    for lv in levels:
        tag = level_tag(lv)
        summary[f"msis_{tag}"] = _nanmean(f"msis_{tag}")
        summary[f"coverage_{tag}"] = _nanmean(f"coverage_{tag}")
        summary[f"scaled_width_{tag}"] = _nanmean(f"width_{tag}")
        summary[f"coverage_error_{tag}"] = (
            summary[f"coverage_{tag}"] - lv / 100.0 if summary[f"coverage_{tag}"] is not None else None
        )

    if want_owa:
        n2_smape, n2_mase = _nanmean("naive2_smape"), _nanmean("naive2_mase")
        mean_smape = float(np.mean(finite_smape)) if len(finite_smape) else None
        ok = None not in (n2_smape, n2_mase, mean_smape, summary["mean_mase"]) and n2_smape > 0 and n2_mase > 0
        summary["naive2_smape"] = n2_smape
        summary["naive2_mase"] = n2_mase
        summary["owa"] = 0.5 * (mean_smape / n2_smape + summary["mean_mase"] / n2_mase) if ok else None
    if want_rmsse:
        rm = per_series["rmsse"].to_numpy(dtype=np.float64)
        w = per_series["volume_weight"].to_numpy(dtype=np.float64)
        keep = np.isfinite(rm)
        summary["mean_rmsse"] = float(np.mean(rm[keep])) if keep.any() else None
        # Bottom-level RMSSE weighted by unit volume of the last 28 training days. The
        # official 12-level, dollar-weighted WRMSSE needs prices and the hierarchy
        # and belongs to the hierarchical study (PLAN.md, Etapa 4).
        summary["volume_weighted_rmsse"] = (
            float(np.sum(rm[keep] * w[keep]) / np.sum(w[keep])) if keep.any() and np.sum(w[keep]) > 0 else None
        )
    if source in SMAPE_SOURCES:
        summary["native_value"] = {"smape": summary["series_smape"]["mean"], "owa": summary.get("owa")}
    elif source == "m5":
        summary["native_value"] = {"wape": summary["global_wape"], "rmsse": summary.get("volume_weighted_rmsse")}
    elif source == "vn1":
        summary["native_value"] = {"vn1_score": summary["global_vn1_score"]}
    return summary, per_series
