"""Forecasting accuracy, tail-error, and stability diagnostics."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_metrics(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    season_length: int,
    pred_col: str = "AutoARIMA",
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compute global and per-series accuracy metrics plus anomaly diagnostics."""
    test_sorted = test_df[["unique_id", "ds", "y"]].sort_values(["unique_id", "ds"], kind="mergesort").reset_index(drop=True)
    pred_work = pred_df.reset_index() if "unique_id" not in pred_df.columns else pred_df
    pred_sorted = pred_work[["unique_id", "ds", pred_col]].sort_values(["unique_id", "ds"], kind="mergesort").reset_index(drop=True)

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
    for uid, grp in train_sorted.groupby("unique_id", sort=False):
        vals = grp["y"].to_numpy(dtype=np.float64)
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

        rows.append(
            {
                "unique_id": uid,
                "smape": smape,
                "mase": mase,
                "mae": mae,
                "rmse": rmse,
                "has_nan": has_nan,
                "has_inf": has_inf,
                "is_extreme": is_extreme,
            }
        )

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
    }
    return summary, per_series
