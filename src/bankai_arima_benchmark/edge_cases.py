"""Dedicated edge-case robustness battery comparing bankai, statsforecast, and R forecast.

Covers Etapa 6.2 of PLAN.md:
- short series (n in [1, 10] non-seasonal + short seasonal n in {6, 12, 18, 24, 25})
- constant & near-constant series
- abrupt step changes
- extreme intermittent zeros (90-99% zeros)
- extreme outliers (+/- 1e6, 1e9)
- leading, trailing, and interior NaNs
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .config import atomic_json
from .engines import PRED_COL, get_engine_profile, interval_columns, run_engine
from .rengine import rscript_path


@dataclass(frozen=True)
class EdgeCase:
    case_id: str
    category: str
    description: str
    y: np.ndarray
    season_length: int
    horizon: int


def build_edge_case_suite() -> list[EdgeCase]:
    """Deterministic 35-series stress suite covering 6 failure-prone regimes."""
    rng = np.random.default_rng(20261222)
    cases: list[EdgeCase] = []

    # 1. Short series n in [1, 10] (m=1) + short seasonal (m=12)
    for n in range(1, 11):
        y = np.linspace(10.0, 10.0 + n, n, dtype=np.float64) + rng.normal(0.0, 0.2, n)
        cases.append(EdgeCase(f"short_n{n}", "short_n_1_to_10", f"Non-seasonal length n={n}", y, 1, 6))
    for n in (6, 12, 18, 24, 25):
        t = np.arange(n, dtype=np.float64)
        y = 50.0 + 10.0 * np.sin(2 * np.pi * t / 12.0) + rng.normal(0.0, 0.5, n)
        cases.append(EdgeCase(f"short_seas_n{n}", "short_n_1_to_10", f"Seasonal m=12 length n={n}", y, 12, 12))

    # 2. Constant and near-constant series
    cases.append(EdgeCase("const_zeros", "constant", "All zeros (n=48)", np.zeros(48), 12, 12))
    cases.append(EdgeCase("const_pos", "constant", "Constant 42.0 (n=48)", np.full(48, 42.0), 12, 12))
    cases.append(EdgeCase("const_neg", "constant", "Constant -7.5 (n=36)", np.full(36, -7.5), 4, 8))
    cases.append(
        EdgeCase(
            "const_tiny_noise",
            "constant",
            "Constant 100.0 + 1e-12 noise (n=48)",
            100.0 + rng.normal(0.0, 1e-12, 48),
            12,
            12,
        )
    )

    # 3. Step changes
    step1 = np.concatenate([np.zeros(24), np.full(24, 100.0)])
    cases.append(EdgeCase("step_0_to_100", "step_change", "Step 0 -> 100 at midpoint", step1, 12, 12))
    step2 = np.concatenate([np.full(30, 10.0), np.full(18, 1000.0)]) + rng.normal(0.0, 0.5, 48)
    cases.append(EdgeCase("step_10_to_1000", "step_change", "100x upward shift", step2, 12, 12))
    step3 = np.concatenate([np.full(45, 50.0), np.full(3, 500.0)])
    cases.append(EdgeCase("step_end", "step_change", "Abrupt jump in last 3 obs", step3, 12, 12))
    step4 = np.concatenate([np.full(16, 10.0), np.full(16, 80.0), np.full(16, 5.0)])
    cases.append(EdgeCase("step_multi", "step_change", "Two opposite regime shifts", step4, 4, 8))

    # 4. Extreme intermittent zeros
    for idx, zero_prob in enumerate((0.90, 0.95, 0.98), start=1):
        y = np.zeros(100, dtype=np.float64)
        active = rng.random(100) >= zero_prob
        if not active.any():
            active[-5] = True
        y[active] = rng.integers(1, 20, size=int(active.sum())).astype(np.float64)
        cases.append(
            EdgeCase(
                f"intermittent_{int(zero_prob * 100)}pct",
                "intermittent_zeros",
                f"{int(zero_prob * 100)}% zeros (n=100, m=7)",
                y,
                7,
                14,
            )
        )
    single_spike = np.zeros(60, dtype=np.float64)
    single_spike[30] = 15.0
    cases.append(EdgeCase("intermittent_single_spike", "intermittent_zeros", "Single nonzero obs in 60", single_spike, 7, 14))

    # 5. Extreme outliers
    base = 100.0 + rng.normal(0.0, 2.0, 60)
    o1 = base.copy()
    o1[30] = 1e6
    cases.append(EdgeCase("outlier_1e6_mid", "extreme_outliers", "Single +1e6 spike at midpoint", o1, 12, 12))
    o2 = base.copy()
    o2[-1] = -1e6
    cases.append(EdgeCase("outlier_neg1e6_end", "extreme_outliers", "Single -1e6 spike at end", o2, 12, 12))
    o3 = base.copy()
    o3[20] = 1e9
    cases.append(EdgeCase("outlier_1e9", "extreme_outliers", "Single +1e9 extreme spike", o3, 1, 6))
    o4 = base.copy()
    o4[15] = 1e6
    o4[16] = -1e6
    cases.append(EdgeCase("outlier_bipolar", "extreme_outliers", "Consecutive +1e6 / -1e6 spikes", o4, 1, 6))

    # 6. Missing NaNs (leading, trailing, interior single, interior block, 30% missing)
    nan_base = 50.0 + 5.0 * np.sin(2 * np.pi * np.arange(48) / 12.0) + rng.normal(0.0, 0.5, 48)
    n1 = nan_base.copy()
    n1[:6] = np.nan
    cases.append(EdgeCase("nan_leading_6", "missing_nans", "6 leading NaNs", n1, 12, 12))
    n2 = nan_base.copy()
    n2[-4:] = np.nan
    cases.append(EdgeCase("nan_trailing_4", "missing_nans", "4 trailing NaNs", n2, 12, 12))
    n3 = nan_base.copy()
    n3[24] = np.nan
    cases.append(EdgeCase("nan_interior_1", "missing_nans", "1 interior NaN", n3, 12, 12))
    n4 = nan_base.copy()
    n4[20:25] = np.nan
    cases.append(EdgeCase("nan_interior_block5", "missing_nans", "Block of 5 interior NaNs", n4, 12, 12))
    n5 = nan_base.copy()
    n5[rng.choice(48, size=14, replace=False)] = np.nan
    cases.append(EdgeCase("nan_random_30pct", "missing_nans", "30% random missing NaNs", n5, 12, 12))

    return cases


def classify_forecast(y: np.ndarray, yhat: np.ndarray, *, lo: np.ndarray | None = None, hi: np.ndarray | None = None) -> str:
    """Classify a forecast vector into ok / nan_or_inf / explosion."""
    if yhat.size == 0 or not np.isfinite(yhat).all():
        return "nan_or_inf"
    if lo is not None and not np.isfinite(lo).all():
        return "nan_or_inf"
    if hi is not None and not np.isfinite(hi).all():
        return "nan_or_inf"
    finite_y = y[np.isfinite(y)]
    scale = float(np.max(np.abs(finite_y))) if finite_y.size > 0 else 1.0
    bound = max(1e6, 100.0 * scale)
    if float(np.max(np.abs(yhat))) > bound:
        return "explosion"
    return "ok"


def _evaluate_one_case(case: EdgeCase, method: str, work_dir: Path) -> dict[str, Any]:
    profile = get_engine_profile(method)
    df = pd.DataFrame(
        {
            "unique_id": [case.case_id] * len(case.y),
            "ds": np.arange(1, len(case.y) + 1, dtype=np.int64),
            "y": case.y.astype(np.float64),
        }
    )
    t0 = time.perf_counter()
    try:
        pred, _, _ = run_engine(
            profile,
            df,
            season_length=case.season_length,
            freq=1,
            horizon=case.horizon,
            threads=1,
            levels=(80.0, 95.0),
            work_dir=work_dir,
            r_warmup=False,
        )
        elapsed = time.perf_counter() - t0
        yhat = pred[PRED_COL].to_numpy(dtype=np.float64)
        lo_col, hi_col = interval_columns(95.0, PRED_COL)
        lo95 = pred[lo_col].to_numpy(dtype=np.float64) if lo_col in pred.columns else None
        hi95 = pred[hi_col].to_numpy(dtype=np.float64) if hi_col in pred.columns else None
        status = classify_forecast(case.y, yhat, lo=lo95, hi=hi95)
        max_abs = float(np.nanmax(np.abs(yhat))) if np.isfinite(yhat).any() else float("nan")
        return {
            "case_id": case.case_id,
            "category": case.category,
            "description": case.description,
            "n": int(len(case.y)),
            "season_length": int(case.season_length),
            "horizon": int(case.horizon),
            "method": method,
            "status": status,
            "elapsed_sec": round(elapsed, 4),
            "max_abs_yhat": max_abs,
            "error": "",
        }
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        return {
            "case_id": case.case_id,
            "category": case.category,
            "description": case.description,
            "n": int(len(case.y)),
            "season_length": int(case.season_length),
            "horizon": int(case.horizon),
            "method": method,
            "status": "exception",
            "elapsed_sec": round(elapsed, 4),
            "max_abs_yhat": float("nan"),
            "error": f"{type(exc).__name__}: {str(exc)[:180]}",
        }


def summarize_edge_cases(raw: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (category, method), grp in raw.groupby(["category", "method"], sort=True):
        n = len(grp)
        rows.append(
            {
                "category": category,
                "method": method,
                "n_cases": int(n),
                "ok": int((grp["status"] == "ok").sum()),
                "exception": int((grp["status"] == "exception").sum()),
                "nan_or_inf": int((grp["status"] == "nan_or_inf").sum()),
                "explosion": int((grp["status"] == "explosion").sum()),
                "ok_rate": round(float((grp["status"] == "ok").mean()), 4),
            }
        )
    # Overall per method
    for method, grp in raw.groupby("method", sort=True):
        n = len(grp)
        rows.append(
            {
                "category": "OVERALL",
                "method": method,
                "n_cases": int(n),
                "ok": int((grp["status"] == "ok").sum()),
                "exception": int((grp["status"] == "exception").sum()),
                "nan_or_inf": int((grp["status"] == "nan_or_inf").sum()),
                "explosion": int((grp["status"] == "explosion").sum()),
                "ok_rate": round(float((grp["status"] == "ok").mean()), 4),
            }
        )
    return pd.DataFrame(rows)


def _format_markdown(summary_df: pd.DataFrame, raw_df: pd.DataFrame) -> str:
    lines = [
        "# Edge-Case Robustness Battery (Etapa 6.2)",
        "",
        "| Category | Method | Cases | OK | Exception | NaN/Inf | Explosion | OK Rate |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in summary_df.iterrows():
        lines.append(
            f"| `{r['category']}` | `{r['method']}` | {int(r['n_cases'])} | {int(r['ok'])} | "
            f"{int(r['exception'])} | {int(r['nan_or_inf'])} | {int(r['explosion'])} | {100.0 * r['ok_rate']:.1f}% |"
        )
    failures = raw_df[raw_df["status"] != "ok"]
    if not failures.empty:
        lines.extend(["", "## Non-OK Cases", "", "| Case | Category | Method | Status | Detail |", "| :--- | :--- | :--- | :--- | :--- |"])
        for _, r in failures.iterrows():
            detail = r["error"] if r["error"] else f"max|yhat|={r['max_abs_yhat']}"
            lines.append(f"| `{r['case_id']}` | `{r['category']}` | `{r['method']}` | `{r['status']}` | {detail} |")
    lines.append("")
    return "\n".join(lines)


def run_edge_case_battery(
    *,
    methods: Sequence[str] = ("bankai_exact", "sf_exact", "r_exact"),
    cases: Sequence[EdgeCase] | None = None,
    output_dir: str | Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    suite = list(cases) if cases is not None else build_edge_case_suite()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="bankai-edge-") as tmp:
        tmp_path = Path(tmp)
        for case in suite:
            for method in methods:
                if method.startswith("r_") and rscript_path() is None:
                    continue
                rows.append(_evaluate_one_case(case, method, tmp_path / f"{case.case_id}_{method}"))
    raw_df = pd.DataFrame(rows)
    summary_df = summarize_edge_cases(raw_df)
    raw_df.to_csv(out / "edge_cases_raw.csv", index=False)
    summary_df.to_csv(out / "edge_cases_summary.csv", index=False)
    payload = {
        "n_cases": len(suite),
        "methods": list(methods),
        "overall": summary_df[summary_df["category"] == "OVERALL"].to_dict(orient="records"),
        "by_category": summary_df[summary_df["category"] != "OVERALL"].to_dict(orient="records"),
    }
    atomic_json(out / "edge_cases_summary.json", payload)
    (out / "edge_cases_summary.md").write_text(_format_markdown(summary_df, raw_df), encoding="utf-8")
    return raw_df, payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Etapa 6.2 edge-case robustness battery.")
    parser.add_argument("--methods", nargs="+", default=["bankai_exact", "sf_exact", "r_exact"])
    parser.add_argument("--output-dir", default="verification/campaign-v100/edge_cases")
    args = parser.parse_args(argv)
    _, payload = run_edge_case_battery(methods=args.methods, output_dir=args.output_dir)
    for row in payload["overall"]:
        print(
            f"{row['method']:14s}: ok={row['ok']}/{row['n_cases']} ({100.0 * row['ok_rate']:.1f}%) "
            f"exc={row['exception']} nan={row['nan_or_inf']} exp={row['explosion']}"
        )


if __name__ == "__main__":
    main()
