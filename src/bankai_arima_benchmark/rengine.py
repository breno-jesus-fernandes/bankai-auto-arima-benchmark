"""Bridge to the canonical R reference engine (``forecast::auto.arima``).

The R side keeps ``stepwise = TRUE`` and parallelises ACROSS series with
``parallel::mclapply``. ``auto.arima(parallel = TRUE)`` is never used because it
disables the stepwise search. Data crosses the process boundary as raw
little-endian binaries so that the conversion cost is small and is timed
separately from the pure fit + forecast phase.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

import numpy as np

R_SCRIPT = Path(__file__).resolve().parent / "r" / "auto_arima_worker.R"
APPROXIMATION_MODES = ("exact", "approx", "auto")
SINGLE_THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


class REngineError(RuntimeError):
    """Raised when the R worker is unavailable or exits with an error."""


@dataclass(frozen=True)
class RRunResult:
    values: np.ndarray  # shape (n_series, horizon, 1 + 2 * n_levels)
    meta: dict[str, Any]
    export_seconds: float
    process_seconds: float
    import_seconds: float


def rscript_path() -> str | None:
    return os.environ.get("BANKAI_BENCH_RSCRIPT") or shutil.which("Rscript")


def approximation_mode(approximation: bool | None) -> str:
    """Map the tri-state Python flag to the R worker mode."""
    if approximation is None:
        return "auto"
    return "approx" if approximation else "exact"


def export_panel(y_flat: np.ndarray, indptr: np.ndarray, prefix: str | Path) -> None:
    """Write the training panel as raw little-endian binaries for the R worker."""
    y = np.ascontiguousarray(y_flat, dtype="<f8")
    ptr = np.asarray(indptr, dtype=np.int64)
    if ptr.ndim != 1 or len(ptr) < 2 or ptr[0] != 0 or ptr[-1] != len(y):
        raise ValueError("indptr must start at 0 and end at len(y_flat)")
    if np.any(np.diff(ptr) <= 0):
        raise ValueError("every series must have at least one observation")
    if ptr[-1] > np.iinfo(np.int32).max:
        raise ValueError("panel too large for int32 offsets")
    y.tofile(f"{prefix}.y")
    ptr.astype("<i4").tofile(f"{prefix}.indptr")


def build_r_command(
    *,
    rscript: str,
    input_prefix: str | Path,
    output_prefix: str | Path,
    season_length: int,
    horizon: int,
    threads: int,
    approximation: bool | None,
    nmodels: int = 94,
    levels: tuple[float, ...] | list[float] = (),
    warmup: bool = True,
) -> list[str]:
    if threads < 1:
        raise ValueError("threads must be positive")
    cmd = [
        rscript,
        "--vanilla",
        str(R_SCRIPT),
        "--input",
        str(input_prefix),
        "--output",
        str(output_prefix),
        "--season-length",
        str(int(season_length)),
        "--horizon",
        str(int(horizon)),
        "--threads",
        str(int(threads)),
        "--approximation",
        approximation_mode(approximation),
        "--nmodels",
        str(int(nmodels)),
        "--no-warmup",
        "0" if warmup else "1",
    ]
    if levels:
        cmd += ["--levels", ",".join(f"{float(lv):g}" for lv in levels)]
    return cmd


def r_environment(base: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for the R worker: BLAS/OpenMP pinned to one thread per fork."""
    env = dict(os.environ if base is None else base)
    for var in SINGLE_THREAD_ENV:
        env[var] = "1"
    return env


def parse_meta(text: str) -> dict[str, Any]:
    """Parse the ``key=value`` meta file written by the R worker."""
    meta: dict[str, Any] = {}
    for line in text.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if value in ("TRUE", "FALSE"):
            meta[key] = value == "TRUE"
        elif key.endswith("_seconds"):
            meta[key] = float(value)
        elif key in ("mc_cores", "nmodels", "n_series", "n_failed", "n_cols"):
            meta[key] = int(value)
        else:
            meta[key] = value
    return meta


def read_forecasts(prefix: str | Path, n_series: int, horizon: int, n_levels: int) -> np.ndarray:
    n_cols = 1 + 2 * n_levels
    arr = np.fromfile(f"{prefix}.fc", dtype="<f8")
    expected = n_series * horizon * n_cols
    if arr.size != expected:
        raise REngineError(f"R output has {arr.size} values; expected {expected}")
    return arr.reshape(n_series, horizon, n_cols)


def run_r_auto_arima(
    y_flat: np.ndarray,
    indptr: np.ndarray,
    *,
    season_length: int,
    horizon: int,
    threads: int,
    approximation: bool | None,
    work_dir: str | Path,
    nmodels: int = 94,
    levels: tuple[float, ...] | list[float] = (),
    warmup: bool = True,
    timeout_seconds: float | None = None,
) -> RRunResult:
    """Run ``forecast::auto.arima`` over a panel and return forecasts plus timings."""
    rscript = rscript_path()
    if rscript is None:
        raise REngineError("Rscript not found; install R and the 'forecast' package")
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    in_prefix = work / "r_input"
    out_prefix = work / "r_output"
    n_series = len(indptr) - 1

    t0 = time.perf_counter()
    export_panel(y_flat, indptr, in_prefix)
    export_seconds = time.perf_counter() - t0

    cmd = build_r_command(
        rscript=rscript,
        input_prefix=in_prefix,
        output_prefix=out_prefix,
        season_length=season_length,
        horizon=horizon,
        threads=threads,
        approximation=approximation,
        nmodels=nmodels,
        levels=levels,
        warmup=warmup,
    )
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=r_environment(), capture_output=True, text=True, timeout=timeout_seconds)
    process_seconds = time.perf_counter() - t0
    if proc.returncode != 0:
        raise REngineError(f"R worker failed (exit {proc.returncode}): {proc.stderr[-2000:]}")

    t0 = time.perf_counter()
    meta = parse_meta(Path(f"{out_prefix}.meta").read_text(encoding="utf-8"))
    values = read_forecasts(out_prefix, n_series, horizon, len(levels))
    import_seconds = time.perf_counter() - t0

    if meta.get("stepwise") is not True or meta.get("inner_parallel") is not False:
        raise REngineError("R worker violated the stepwise=TRUE / parallel=FALSE protocol")
    return RRunResult(
        values=values,
        meta=meta,
        export_seconds=export_seconds,
        process_seconds=process_seconds,
        import_seconds=import_seconds,
    )
