"""Unit tests for config, topology, dataset splitting, metrics, and reporting."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bankai_arima_benchmark.config import PROFILES, get_profile
from bankai_arima_benchmark.datasets import split_train_test
from bankai_arima_benchmark.metrics import compute_metrics
from bankai_arima_benchmark.reporting import aggregate
from bankai_arima_benchmark.topology import select_physical_cpus


def test_profiles_include_m4_15k_and_m3() -> None:
    assert "m4_monthly_15k" in PROFILES
    assert get_profile("m4_monthly_15k").max_series == 15000
    assert get_profile("m3_monthly").season_length == 12
    assert get_profile("m1_monthly").season_length == 12
    assert get_profile("m1_quarterly").season_length == 4
    assert get_profile("m1_yearly").season_length == 1
    assert get_profile("m5_1k").max_series == 1000
    assert get_profile("m5").season_length == 7
    assert get_profile("m5").horizon == 28
    with pytest.raises(ValueError):
        get_profile("nonexistent_dataset")


def test_select_physical_cpus_deduplicates_smt_siblings() -> None:
    allowed = [0, 1, 2, 3]
    topo = {0: (0, 0), 1: (0, 1), 2: (0, 0), 3: (0, 1)}
    assert select_physical_cpus(allowed, topo, 2) == [0, 1]
    with pytest.raises(RuntimeError):
        select_physical_cpus(allowed, topo, 3)


def test_split_train_test_is_deterministic_and_respects_horizon() -> None:
    rows = []
    for uid in ("S1", "S2", "S3", "SHORT"):
        length = 10 if uid == "SHORT" else 40
        for t in range(length):
            rows.append({"unique_id": uid, "ds": t, "y": float(t + 1)})
    df = pd.DataFrame(rows)

    tr1, te1 = split_train_test(df, horizon=6, min_train_len=12, max_series=2, seed=42)
    tr2, te2 = split_train_test(df, horizon=6, min_train_len=12, max_series=2, seed=42)

    assert tr1["unique_id"].nunique() == 2
    assert "SHORT" not in set(tr1["unique_id"])
    assert len(te1) == 12
    pd.testing.assert_frame_equal(tr1, tr2)
    pd.testing.assert_frame_equal(te1, te2)


def test_compute_metrics_detects_extreme_and_nan() -> None:
    train = pd.DataFrame(
        {
            "unique_id": ["A"] * 24 + ["B"] * 24,
            "ds": list(range(24)) * 2,
            "y": [10.0 + i for i in range(24)] + [20.0 + i for i in range(24)],
        }
    )
    test = pd.DataFrame(
        {
            "unique_id": ["A"] * 4 + ["B"] * 4,
            "ds": list(range(24, 28)) * 2,
            "y": [34.0, 35.0, 36.0, 37.0, 44.0, 45.0, 46.0, 47.0],
        }
    )
    pred = pd.DataFrame(
        {
            "unique_id": ["A"] * 4 + ["B"] * 4,
            "ds": list(range(24, 28)) * 2,
            "AutoARIMA": [34.0, 35.0, 36.0, 37.0, 1e6, 45.0, 46.0, 47.0],
        }
    )
    summary, per_series = compute_metrics(train, test, pred, season_length=12)
    assert summary["n_series"] == 2
    assert summary["n_nan_series"] == 0
    assert summary["n_extreme_series"] == 1
    assert np.isclose(per_series.loc[per_series["unique_id"] == "A", "smape"].iloc[0], 0.0)


def test_reporting_aggregates_and_computes_speedup(tmp_path: Path) -> None:
    for method, secs, smape in (("statsforecast", 10.0, 12.0), ("bankai", 2.0, 12.5)):
        payload = {
            "status": "success",
            "dataset": "m3_monthly",
            "threads": 4,
            "method": method,
            "profile": {"horizon": 18},
            "dataset_meta": {"n_series": 50},
            "execution": {
                "forecast_seconds": secs,
                "throughput_series_per_sec": 50.0 / secs,
                "peak_tree_rss_mib": 200.0,
                "delta_peak_tree_rss_mib": 50.0,
            },
            "accuracy": {
                "global_smape": smape,
                "n_nan_series": 0,
                "n_extreme_series": 0,
                "series_smape": {"mean": smape, "p50": smape, "p95": smape + 5, "p99": smape + 10},
                "series_mase": {"mean": 0.9, "p50": 0.85},
            },
        }
        (tmp_path / f"m3_monthly-t4-r1-{method}.json").write_text(json.dumps(payload), encoding="utf-8")

    out_dir = tmp_path / "report"
    df = aggregate(tmp_path, out_dir)
    assert (out_dir / "summary.md").exists()
    assert (out_dir / "summary.csv").exists()
    bk_row = df[df["method"] == "bankai"].iloc[0]
    assert np.isclose(bk_row["speedup_vs_sf"], 5.0)


def test_plot_scaling_writes_png_for_multi_repeat_runs(tmp_path: Path) -> None:
    from bankai_arima_benchmark.plotting import plot_scaling

    assert get_profile("m4_quarterly_5k").max_series == 5000
    for threads in (2, 4, 8):
        for rep in (1, 2):
            for method, base_s, rss in (("statsforecast", 100.0, 1024.0 * threads), ("bankai", 10.0, 200.0)):
                secs = base_s / threads * (1.0 + 0.02 * rep)
                payload = {
                    "status": "success",
                    "dataset": "m4_quarterly_5k",
                    "threads": threads,
                    "repeat": rep,
                    "method": method,
                    "dataset_meta": {"n_series": 5000},
                    "execution": {
                        "forecast_seconds": secs,
                        "throughput_series_per_sec": 5000.0 / secs,
                        "peak_tree_rss_mib": rss,
                    },
                    "accuracy": {"global_smape": 10.4},
                }
                (tmp_path / f"m4_quarterly_5k-t{threads}-r{rep}-{method}.json").write_text(
                    json.dumps(payload), encoding="utf-8"
                )

    out_png = tmp_path / "charts" / "scaling.png"
    res = plot_scaling(tmp_path, out_png, dataset="m4_quarterly_5k")
    assert res == out_png
    assert out_png.exists()
    assert out_png.stat().st_size > 10_000


def test_m4_csv_fallback_reads_train_and_test_in_order(tmp_path: Path) -> None:
    from bankai_arima_benchmark.datasets import _load_m4_csv

    path = tmp_path / "m4" / "datasets"
    path.mkdir(parents=True)
    pd.DataFrame({"V1": ["Q1", "Q2"], "V2": [1.0, 10.0], "V3": [2.0, 20.0], "V4": [3.0, None]}).to_csv(
        path / "Quarterly-train.csv", index=False
    )
    pd.DataFrame({"V1": ["Q1", "Q2"], "V2": [4.0, 30.0], "V3": [5.0, 40.0]}).to_csv(
        path / "Quarterly-test.csv", index=False
    )
    df = _load_m4_csv(tmp_path, "Quarterly")
    q1, q2 = df[df["unique_id"] == "Q1"], df[df["unique_id"] == "Q2"]
    assert q1["y"].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0] and q1["ds"].tolist() == [1, 2, 3, 4, 5]
    assert q2["y"].tolist() == [10.0, 20.0, 30.0, 40.0] and q2["ds"].tolist() == [1, 2, 3, 4]
    with pytest.raises(FileNotFoundError):
        _load_m4_csv(tmp_path, "Monthly")
