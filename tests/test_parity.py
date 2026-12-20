"""Tests for the fixed-order estimator parity harness (Etapa 3.1)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bankai_arima_benchmark import parity, rengine
from bankai_arima_benchmark.parity import FixedSpec


def _seasonal_series(n: int = 144, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return 200.0 + 0.8 * t + 25.0 * np.sin(2 * np.pi * t / 12) + np.cumsum(rng.normal(0.0, 2.0, n))


def test_spec_validation_and_labels() -> None:
    assert FixedSpec((0, 1, 1), (0, 1, 1)).label(12) == "(0,1,1)(0,1,1)[12]"
    assert FixedSpec((1, 0, 1), include_mean=True).label(12) == "(1,0,1)+mean"
    assert FixedSpec((1, 0, 0), (0, 1, 1), include_drift=True).label(4) == "(1,0,0)(0,1,1)[4]+drift"
    with pytest.raises(ValueError):
        FixedSpec((1, 1, 1), include_mean=True)  # mean needs d + D == 0
    with pytest.raises(ValueError):
        FixedSpec((0, 1, 1), (0, 1, 1), include_drift=True)  # drift needs d + D == 1
    with pytest.raises(ValueError):
        FixedSpec((1, 0, 1), include_drift=True)
    assert parity._total_diffs("(0,1,1)(0,1,1)[12]") == 2
    assert parity._total_diffs("(1,0,1)+mean") == 0
    assert parity._total_diffs("(2,1,0)+drift") == 1


def test_grid_covers_constants_and_seasonality() -> None:
    yearly, monthly = parity.default_grid(1), parity.default_grid(12)
    assert not any(s.is_seasonal for s in yearly)
    assert sum(s.is_seasonal for s in monthly) == len(parity.SEASONAL_GRID) >= 4
    for grid in (yearly, monthly):
        assert any(s.include_mean for s in grid) and any(s.include_drift for s in grid)
        assert any(not s.include_mean and not s.include_drift for s in grid)
    assert parity.METHODS == ("CSS-ML", "ML")
    # Seasonal orders need far more data than a 24-point series offers.
    assert FixedSpec((0, 1, 1), (0, 1, 1)).min_length(12) > 24
    assert FixedSpec((1, 1, 1)).min_length(12) <= 24


def test_naive_scale_and_pair_deltas() -> None:
    y = np.arange(1.0, 37.0)
    assert parity.naive_scale(y, 12) == pytest.approx(12.0)
    assert parity.naive_scale(np.arange(1.0, 6.0), 12) == pytest.approx(1.0)
    assert parity.naive_scale(np.zeros(10), 4) == 1.0

    def fit(ll, shift):
        base = np.array([10.0, 11.0])
        return {"ok": True, "loglik": ll, "aicc": -2 * ll + 4, "mean": base + shift, "lo": base - 2 + shift, "hi": base + 2 + 2 * shift}

    d = parity.pair_deltas(fit(-100.0, 0.0), fit(-100.5, 1.0), scale=2.0)
    assert d["both_ok"] and d["d_loglik"] == pytest.approx(0.5) and d["d_aicc"] == pytest.approx(1.0)
    assert d["d_mean"] == pytest.approx(0.5) and d["d_ci95"] == pytest.approx(1.0)
    assert d["loglik_gap"] == pytest.approx(0.5)
    failed = parity.pair_deltas(fit(-100.0, 0.0), parity._empty(2, "boom"), scale=2.0)
    assert not failed["both_ok"] and np.isnan(failed["d_loglik"])


def test_summarize_reports_quantiles_and_likelihood_wins() -> None:
    pairs = pd.DataFrame(
        {
            "pair": ["a_vs_b"] * 5,
            "method": ["ML"] * 5,
            "both_ok": [True, True, True, True, False],
            "d_loglik": [0.0, 1e-4, 0.5, 2.0, np.nan],
            "d_aicc": [0.0, 2e-4, 1.0, 4.0, np.nan],
            "d_mean": [0.0, 0.0, 0.1, 0.3, np.nan],
            "d_ci95": [0.0, 0.0, 0.2, 0.6, np.nan],
            "loglik_gap": [0.0, 1e-4, 0.5, -2.0, np.nan],
        }
    )
    row = parity.summarize(pairs).iloc[0]
    assert row["n_tasks"] == 5 and row["n_both_ok"] == 4
    assert row["d_loglik_max"] == pytest.approx(2.0)
    assert row["share_d_loglik_le_1e-3"] == pytest.approx(0.5)
    assert row["share_d_loglik_le_1e-1"] == pytest.approx(0.5)
    assert row["first_higher_loglik"] == 1 and row["second_higher_loglik"] == 1


def test_sample_series_is_deterministic() -> None:
    df = pd.DataFrame({"unique_id": np.repeat([f"S{i}" for i in range(20)], 5), "y": np.arange(100.0)})
    a = [uid for uid, _ in parity.sample_series(df, 6, seed=3)]
    b = [uid for uid, _ in parity.sample_series(df, 6, seed=3)]
    assert a == b and len(a) == 6
    assert len(parity.sample_series(df, 50, seed=3)) == 20


@pytest.mark.parametrize("method", ["CSS-ML", "ML"])
def test_bankai_and_statsforecast_agree_on_a_stationary_arma(method: str) -> None:
    rng = np.random.default_rng(1)
    e = rng.normal(0.0, 1.0, 400)
    y = np.empty(400)
    y[0] = e[0]
    for t in range(1, 400):
        y[t] = 0.6 * y[t - 1] + e[t] + 0.3 * e[t - 1]
    y += 50.0
    spec = FixedSpec((1, 0, 1), include_mean=True)
    a = parity.fit_bankai(y, spec, 1, method, 6)
    b = parity.fit_statsforecast(y, spec, 1, method, 6)
    assert a["ok"] and b["ok"]
    d = parity.pair_deltas(a, b, parity.naive_scale(y, 1))
    assert d["d_loglik"] < 1e-3 and d["d_mean"] < 1e-2 and d["d_ci95"] < 1e-2


def test_engine_errors_are_recorded_not_raised() -> None:
    out = parity.fit_bankai(np.array([1.0, 2.0]), FixedSpec((2, 1, 2)), 1, "ML", 3)
    assert out["ok"] is False or np.isfinite(out["loglik"])
    assert len(out["mean"]) == 3


@pytest.mark.skipif(rengine.rscript_path() is None, reason="Rscript not installed")
def test_bankai_matches_r_forecast_arima_on_fixed_orders(tmp_path: Path) -> None:
    series = [_seasonal_series(seed=s) for s in (0, 1)]
    specs = [
        FixedSpec((0, 1, 1), (0, 1, 1)),
        FixedSpec((1, 0, 0), (0, 1, 1), include_drift=True),
        FixedSpec((1, 1, 1)),
        FixedSpec((0, 1, 1), include_drift=True),
    ]
    rows, objs = [], []
    for s_idx in range(len(series)):
        for spec in specs:
            for method in parity.METHODS:
                p, d, q = spec.order
                sp, sd, sq = spec.seasonal
                rows.append({"task": len(rows), "series": s_idx, "p": p, "d": d, "q": q, "P": sp, "D": sd, "Q": sq,
                             "mean": int(spec.include_mean), "drift": int(spec.include_drift), "method": method})
                objs.append(spec)
    tasks = pd.DataFrame(rows)
    r_out, meta = parity.run_r_fixed(series, tasks, season_length=12, horizon=6, threads=2, work_dir=tmp_path)
    assert meta["forecast_version"] and len(r_out) == len(tasks)
    r_out = r_out.set_index("task")
    for row, spec in zip(tasks.itertuples(index=False), objs):
        y = series[row.series]
        r_fit = parity._r_row_to_fit(r_out.loc[row.task], 6)
        b_fit = parity.fit_bankai(y, spec, 12, row.method, 6)
        assert r_fit["ok"] and b_fit["ok"]
        d = parity.pair_deltas(b_fit, r_fit, parity.naive_scale(y, 12))
        # Both optimizers stop inside a flat band of the likelihood: when the seasonal MA
        # root sits at the unit circle (sma ~ -0.997 for seed 0) the two optima differ by
        # ~5e-3 log-units while the forecasts agree to ~2e-5 naive-MAE units.
        assert d["d_loglik"] < 2e-2, (spec.label(12), row.method, d)
        assert d["d_mean"] < 2e-2 and d["d_ci95"] < 5e-2, (spec.label(12), row.method, d)
