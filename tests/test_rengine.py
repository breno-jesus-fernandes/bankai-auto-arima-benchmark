"""Tests for the canonical R reference engine bridge (Etapa 2.1)."""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pytest

from bankai_arima_benchmark import rengine


def _command(**overrides):
    kwargs = dict(
        rscript="Rscript",
        input_prefix="/tmp/in",
        output_prefix="/tmp/out",
        season_length=12,
        horizon=18,
        threads=4,
        approximation=False,
        nmodels=40,
        levels=(80, 95),
    )
    kwargs.update(overrides)
    return rengine.build_r_command(**kwargs)


def test_r_script_fixes_stepwise_and_never_enables_inner_parallel() -> None:
    source = rengine.R_SCRIPT.read_text(encoding="utf-8")
    code = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith("#"))
    assert re.search(r"STEPWISE\s*<-\s*TRUE", code)
    assert re.search(r"INNER_PARALLEL\s*<-\s*FALSE", code)
    assert not re.search(r"parallel\s*=\s*TRUE", code)
    assert not re.search(r"stepwise\s*=\s*FALSE", code)
    assert "mclapply" in code and "mc.cores = threads" in code
    assert len(re.findall(r"auto\.arima\(", code)) == len(re.findall(r"stepwise = STEPWISE", code))


def test_build_r_command_maps_approximation_modes_and_budget() -> None:
    assert rengine.approximation_mode(False) == "exact"
    assert rengine.approximation_mode(True) == "approx"
    assert rengine.approximation_mode(None) == "auto"
    cmd = _command()
    assert cmd[cmd.index("--approximation") + 1] == "exact"
    assert cmd[cmd.index("--threads") + 1] == "4"
    assert cmd[cmd.index("--nmodels") + 1] == "40"
    assert cmd[cmd.index("--levels") + 1] == "80,95"
    assert "--levels" not in _command(levels=())
    with pytest.raises(ValueError):
        _command(threads=0)


def test_r_environment_pins_blas_and_openmp_to_one_thread() -> None:
    env = rengine.r_environment({"OMP_NUM_THREADS": "32", "PATH": "/usr/bin"})
    assert env["OMP_NUM_THREADS"] == "1"
    assert env["OPENBLAS_NUM_THREADS"] == "1"
    assert env["PATH"] == "/usr/bin"


def test_parse_meta_types() -> None:
    meta = rengine.parse_meta(
        "r_version=4.3.3\nforecast_version=8.21.1\nstepwise=TRUE\ninner_parallel=FALSE\n"
        "mc_cores=4\nn_failed=0\nfit_forecast_seconds=1.250000\nread_seconds=0.010000\n"
    )
    assert meta["stepwise"] is True
    assert meta["inner_parallel"] is False
    assert meta["mc_cores"] == 4
    assert meta["fit_forecast_seconds"] == pytest.approx(1.25)
    assert meta["forecast_version"] == "8.21.1"


def test_export_panel_roundtrip_and_validation(tmp_path: Path) -> None:
    y = np.arange(10, dtype=np.float64)
    indptr = np.array([0, 4, 10])
    prefix = tmp_path / "panel"
    rengine.export_panel(y, indptr, prefix)
    np.testing.assert_array_equal(np.fromfile(f"{prefix}.y", dtype="<f8"), y)
    np.testing.assert_array_equal(np.fromfile(f"{prefix}.indptr", dtype="<i4"), indptr)
    with pytest.raises(ValueError):
        rengine.export_panel(y, np.array([0, 4, 9]), prefix)
    with pytest.raises(ValueError):
        rengine.export_panel(y, np.array([0, 4, 4, 10]), prefix)


def test_read_forecasts_rejects_wrong_size(tmp_path: Path) -> None:
    prefix = tmp_path / "out"
    np.zeros(7, dtype="<f8").tofile(f"{prefix}.fc")
    with pytest.raises(rengine.REngineError):
        rengine.read_forecasts(prefix, n_series=2, horizon=2, n_levels=1)


@pytest.mark.skipif(rengine.rscript_path() is None, reason="Rscript not installed")
@pytest.mark.parametrize("approximation", [False, True, None])
def test_r_worker_end_to_end_keeps_stepwise_and_splits_timings(tmp_path: Path, approximation) -> None:
    rng = np.random.default_rng(7)
    lengths = [72, 96, 60]
    series = []
    for i, n in enumerate(lengths):
        t = np.arange(n)
        series.append(50.0 + 0.3 * t + 5.0 * np.sin(2 * np.pi * t / 12) + rng.normal(0.0, 1.0 + i, n))
    y = np.concatenate(series)
    indptr = np.concatenate([[0], np.cumsum(lengths)])

    res = rengine.run_r_auto_arima(
        y,
        indptr,
        season_length=12,
        horizon=6,
        threads=2,
        approximation=approximation,
        work_dir=tmp_path,
        nmodels=20,
        levels=(80, 95),
    )
    assert res.values.shape == (3, 6, 5)
    assert np.isfinite(res.values).all()
    mean, lo80, hi80, lo95, hi95 = (res.values[:, :, k] for k in range(5))
    assert (lo95 <= lo80).all() and (lo80 <= mean).all()
    assert (mean <= hi80).all() and (hi80 <= hi95).all()

    meta = res.meta
    assert meta["stepwise"] is True
    assert meta["inner_parallel"] is False
    assert meta["parallel_backend"] == "parallel::mclapply"
    assert meta["mc_cores"] == 2
    assert meta["approximation"] == rengine.approximation_mode(approximation)
    assert meta["omp_num_threads"] == "1" and meta["openblas_num_threads"] == "1"
    assert meta["n_failed"] == 0
    for key in ("load_seconds", "read_seconds", "warmup_seconds", "fit_forecast_seconds", "write_seconds"):
        assert meta[key] >= 0.0
    assert meta["fit_forecast_seconds"] > 0.0
    assert res.export_seconds >= 0.0 and res.import_seconds >= 0.0
    assert res.process_seconds >= meta["fit_forecast_seconds"]
