"""Tests for the Etapa 6 edge-case robustness battery."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from bankai_arima_benchmark.edge_cases import (
    build_edge_case_suite,
    classify_forecast,
    run_edge_case_battery,
    summarize_edge_cases,
)


def test_suite_covers_all_required_categories() -> None:
    suite = build_edge_case_suite()
    categories = {case.category for case in suite}
    assert categories == {
        "short_n_1_to_10",
        "constant",
        "step_change",
        "intermittent_zeros",
        "extreme_outliers",
        "missing_nans",
    }
    short_lengths = {len(case.y) for case in suite if case.category == "short_n_1_to_10" and case.season_length == 1}
    assert set(range(1, 11)).issubset(short_lengths)


def test_classify_forecast_distinguishes_ok_nan_and_explosion() -> None:
    y = np.array([10.0, 12.0, 11.0, 13.0])
    assert classify_forecast(y, np.array([12.5, 13.0])) == "ok"
    assert classify_forecast(y, np.array([12.5, math.nan])) == "nan_or_inf"
    assert classify_forecast(y, np.array([12.5, math.inf])) == "nan_or_inf"
    assert classify_forecast(y, np.array([1e12, 1e12])) == "explosion"


def test_run_edge_case_battery_bankai_and_sf(tmp_path: Path) -> None:
    suite = build_edge_case_suite()[:6]
    df, summary = run_edge_case_battery(
        methods=("bankai_exact", "sf_exact"),
        cases=suite,
        output_dir=tmp_path,
    )
    assert len(df) == len(suite) * 2
    assert set(df["status"]).issubset({"ok", "exception", "nan_or_inf", "explosion"})
    assert (tmp_path / "edge_cases_raw.csv").exists()
    assert (tmp_path / "edge_cases_summary.csv").exists()
    assert (tmp_path / "edge_cases_summary.json").exists()
    assert (tmp_path / "edge_cases_summary.md").exists()
    agg = summarize_edge_cases(df)
    assert "ok_rate" in agg.columns
    assert int((df["status"] == "ok").sum()) >= 4
    assert summary["n_cases"] == len(suite)
