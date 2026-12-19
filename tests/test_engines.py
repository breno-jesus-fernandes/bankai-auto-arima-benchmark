"""Tests for engine profiles, paired approximation modes and staged timings (Etapa 2.2)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bankai_arima_benchmark import engines, rengine
from bankai_arima_benchmark.runner import main as runner_main  # noqa: F401  (import must not fail)


def _panel(n_series: int = 3, n: int = 72, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(n_series):
        t = np.arange(n)
        y = 100.0 + 0.5 * t + 8.0 * np.sin(2 * np.pi * t / 12) + rng.normal(0.0, 2.0, n)
        frames.append(pd.DataFrame({"unique_id": f"S{i}", "ds": pd.date_range("2015-01-01", periods=n, freq="MS"), "y": y}))
    return pd.concat(frames, ignore_index=True)


def test_nine_paired_profiles_plus_legacy_defaults() -> None:
    expected = {f"{p}_{m}" for p in ("bankai", "sf", "r") for m in ("exact", "approx", "auto")}
    assert expected <= set(engines.ENGINE_PROFILES)
    assert set(engines.ENGINE_PROFILES) - expected == {"bankai", "statsforecast"}
    for prefix, engine in (("bankai", "bankai"), ("sf", "statsforecast"), ("r", "r")):
        assert engines.get_engine_profile(f"{prefix}_exact").approximation is False
        assert engines.get_engine_profile(f"{prefix}_approx").approximation is True
        assert engines.get_engine_profile(f"{prefix}_auto").approximation is None
        assert engines.get_engine_profile(f"{prefix}_exact").engine == engine
    # Legacy names reproduce each library's own default (the asymmetric pair).
    assert engines.get_engine_profile("bankai").approximation is None
    assert engines.get_engine_profile("statsforecast").approximation is False
    with pytest.raises(ValueError):
        engines.get_engine_profile("prophet")


def test_matched_profile_pairs_equal_approximation_modes() -> None:
    assert engines.matched_profile("bankai_exact", "statsforecast") == "sf_exact"
    assert engines.matched_profile("bankai_approx", "r") == "r_approx"
    assert engines.matched_profile("r_auto", "bankai") == "bankai_auto"
    assert engines.matched_profile("bankai", "statsforecast") == "statsforecast"
    assert engines.matched_profile("bankai", "r") is None


def test_levels_and_interval_column_names() -> None:
    assert engines.normalize_levels([95, 80, 80]) == (80.0, 95.0)
    assert engines.normalize_levels(None) == ()
    assert engines.interval_columns(80) == ("AutoARIMA-lo-80", "AutoARIMA-hi-80")
    assert engines.interval_columns(97.5) == ("AutoARIMA-lo-97.5", "AutoARIMA-hi-97.5")
    with pytest.raises(ValueError):
        engines.normalize_levels([100])


def _check_output(pred: pd.DataFrame, timing: dict, n_series: int, horizon: int) -> None:
    assert len(pred) == n_series * horizon
    for col in ("unique_id", "ds", "AutoARIMA", "AutoARIMA-lo-80", "AutoARIMA-hi-80", "AutoARIMA-lo-95", "AutoARIMA-hi-95"):
        assert col in pred.columns
    assert np.isfinite(pred["AutoARIMA"]).all()
    assert (pred["AutoARIMA-lo-95"] <= pred["AutoARIMA-lo-80"]).all()
    assert (pred["AutoARIMA-hi-80"] <= pred["AutoARIMA-hi-95"]).all()
    for key in ("prep_seconds", "engine_seconds", "post_seconds", "end_to_end_seconds"):
        assert timing[key] >= 0.0
    assert timing["end_to_end_seconds"] == pytest.approx(
        timing["prep_seconds"] + timing["engine_seconds"] + timing["post_seconds"]
    )


@pytest.mark.parametrize("name", ["bankai_exact", "bankai_approx", "bankai_auto"])
def test_bankai_profiles_return_intervals_and_staged_timing(name: str) -> None:
    df = _panel()
    pred, timing, _ = engines.run_engine(
        engines.get_engine_profile(name), df, season_length=12, freq="MS", horizon=6, threads=1, nmodels=20
    )
    _check_output(pred, timing, 3, 6)


def test_bankai_staged_path_matches_public_api() -> None:
    from bankai_auto_arima import AutoARIMA, StatsForecast

    df = _panel()
    pred, _, _ = engines.run_engine(
        engines.get_engine_profile("bankai_exact"), df, season_length=12, freq="MS", horizon=6, threads=1
    )
    ref = StatsForecast(models=[AutoARIMA(season_length=12, approximation=False)], freq="MS", n_jobs=1).forecast(
        df=df, h=6, level=[80, 95]
    )
    for col in ("AutoARIMA", "AutoARIMA-lo-80", "AutoARIMA-hi-95"):
        np.testing.assert_array_equal(pred[col].to_numpy(), ref[col].to_numpy())


def test_statsforecast_staged_path_matches_public_api() -> None:
    from statsforecast import StatsForecast
    from statsforecast.models import AutoARIMA

    df = _panel(n_series=2)
    pred, timing, _ = engines.run_engine(
        engines.get_engine_profile("sf_approx"), df, season_length=12, freq="MS", horizon=6, threads=1, nmodels=10
    )
    _check_output(pred, timing, 2, 6)
    ref = StatsForecast(
        models=[AutoARIMA(season_length=12, approximation=True, nmodels=10)], freq="MS", n_jobs=1
    ).forecast(df=df, h=6, level=[80, 95])
    np.testing.assert_allclose(pred["AutoARIMA"].to_numpy(), ref["AutoARIMA"].to_numpy(), rtol=0, atol=0)
    np.testing.assert_allclose(pred["AutoARIMA-hi-95"].to_numpy(), ref["AutoARIMA-hi-95"].to_numpy(), rtol=0, atol=0)


@pytest.mark.skipif(rengine.rscript_path() is None, reason="Rscript not installed")
def test_r_profile_returns_intervals_and_separates_io_from_fit(tmp_path: Path) -> None:
    df = _panel()
    pred, timing, meta = engines.run_engine(
        engines.get_engine_profile("r_exact"),
        df,
        season_length=12,
        freq="MS",
        horizon=6,
        threads=2,
        nmodels=20,
        work_dir=tmp_path,
    )
    _check_output(pred, timing, 3, 6)
    assert meta["stepwise"] is True and meta["approximation"] == "exact"
    assert timing["engine_seconds"] == pytest.approx(meta["fit_forecast_seconds"])
    # Interpreter startup, package load and warmup are reported but excluded from end-to-end.
    assert timing["r_process_wall_seconds"] > timing["end_to_end_seconds"]
    assert list(pred["unique_id"].unique()) == ["S0", "S1", "S2"]
    assert pred["ds"].iloc[0] == pd.Timestamp("2021-01-01")


def test_r_engine_requires_work_dir() -> None:
    with pytest.raises(ValueError):
        engines.run_engine(
            engines.get_engine_profile("r_exact"), _panel(), season_length=12, freq="MS", horizon=6, threads=1
        )
