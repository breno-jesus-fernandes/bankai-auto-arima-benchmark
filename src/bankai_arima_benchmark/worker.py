"""Process-isolated single-trial worker.

Configures thread env vars and physical CPU affinity BEFORE importing heavy
numerical libraries, loads the cached dataset, signals readiness to the parent
process, runs a single forecast call, and writes a structured JSON artifact.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import time
import traceback
from typing import Any

from .config import PROTOCOL, SCHEMA_VERSION, atomic_json, source_hash
from .topology import configure_threads, cpu_model, vmhwm_bytes


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _warmup_statsforecast(season_length: int) -> float:
    import numpy as np
    import pandas as pd
    from statsforecast import StatsForecast as NixtlaSF
    from statsforecast.models import AutoARIMA as NixtlaAutoARIMA

    t0 = time.perf_counter()
    n = max(36, 3 * season_length)
    tiny = pd.DataFrame(
        {
            "unique_id": ["warmup"] * n,
            "ds": np.arange(1, n + 1),
            "y": np.linspace(10.0, 30.0, n) + np.sin(np.arange(n)),
        }
    )
    NixtlaSF(models=[NixtlaAutoARIMA(season_length=season_length)], freq=1, n_jobs=1).forecast(df=tiny, h=4)
    return time.perf_counter() - t0


def _run_forecast(method: str, train_df: Any, season_length: int, freq: str | int, horizon: int, threads: int) -> Any:
    if method == "bankai":
        from bankai_auto_arima import AutoARIMA as BankaiAutoARIMA
        from bankai_auto_arima import StatsForecast as BankaiSF

        sf = BankaiSF(models=[BankaiAutoARIMA(season_length=season_length)], freq=freq, n_jobs=threads)
        return sf.forecast(df=train_df, h=horizon)
    if method == "statsforecast":
        from statsforecast import StatsForecast as NixtlaSF
        from statsforecast.models import AutoARIMA as NixtlaAutoARIMA

        sf = NixtlaSF(models=[NixtlaAutoARIMA(season_length=season_length)], freq=freq, n_jobs=threads)
        return sf.forecast(df=train_df, h=horizon)
    raise ValueError(f"Unsupported method: {method!r}")


def run_worker(args: argparse.Namespace) -> None:
    output_path = Path(args.output)
    ready_file = output_path.with_suffix(".ready")
    go_file = output_path.with_suffix(".go")
    done_file = output_path.with_suffix(".done")

    result: dict[str, Any] = {
        "protocol": PROTOCOL,
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": args.dataset,
        "method": args.method,
        "threads": args.threads,
        "repeat": args.repeat,
        "status": "execution_failure",
        "error": None,
    }

    try:
        topology_info = configure_threads(
            threads=args.threads,
            method=args.method,
            strict_topology=not args.no_strict_topology,
        )

        import psutil
        from .datasets import load_prepared
        from .metrics import compute_metrics

        bundle = load_prepared(args.bundle)
        profile = bundle.profile

        warmup_s = 0.0
        if args.method == "statsforecast" and not args.no_warmup:
            warmup_s = _warmup_statsforecast(profile.season_length)

        gc.collect()
        proc = psutil.Process()
        baseline_rss = int(proc.memory_info().rss)
        hwm_reset = False
        if platform.system() == "Linux":
            try:
                Path("/proc/self/clear_refs").write_text("5\n", encoding="utf-8")
                hwm_reset = True
            except OSError:
                pass

        # Handshake with parent process for external RSS tree polling
        if args.handshake:
            ready_file.touch()
            while not go_file.exists():
                time.sleep(0.001)

        t0 = time.perf_counter()
        pred_df = _run_forecast(
            method=args.method,
            train_df=bundle.train_df,
            season_length=profile.season_length,
            freq=profile.freq,
            horizon=profile.horizon,
            threads=args.threads,
        )
        elapsed_s = time.perf_counter() - t0
        end_rss = int(proc.memory_info().rss)
        highwater = vmhwm_bytes()

        if args.handshake:
            done_file.touch()

        accuracy, per_series = compute_metrics(
            train_df=bundle.train_df,
            test_df=bundle.test_df,
            pred_df=pred_df,
            season_length=profile.season_length,
        )

        series_metrics_path = None
        if args.save_series_metrics:
            series_metrics_path = str(output_path.with_suffix(".series.csv"))
            per_series.to_csv(series_metrics_path, index=False)

        result.update(
            status="success",
            profile=profile.to_dict(),
            dataset_meta={
                "n_series": bundle.n_series,
                "n_train_rows": bundle.n_train_rows,
                "n_test_rows": bundle.n_test_rows,
                "train_hash": bundle.train_hash,
                "test_hash": bundle.test_hash,
                "max_series_applied": bundle.max_series_applied,
                "seed": bundle.seed,
            },
            execution={
                "forecast_seconds": elapsed_s,
                "warmup_seconds": warmup_s,
                "throughput_series_per_sec": bundle.n_series / elapsed_s if elapsed_s > 0 else None,
                "baseline_rss_bytes": baseline_rss,
                "end_rss_bytes": end_rss,
                "vmhwm_bytes": highwater,
                "vmhwm_reset": hwm_reset,
            },
            accuracy=accuracy,
            series_metrics_file=series_metrics_path,
            provenance={
                "pid": os.getpid(),
                "python": platform.python_version(),
                "platform": platform.platform(),
                "cpu_model": cpu_model(),
                "logical_cpus": psutil.cpu_count(logical=True),
                "physical_cpus": psutil.cpu_count(logical=False),
                "topology": topology_info,
                "source_hash": source_hash(),
                "packages": {
                    "bankai-auto-arima": _pkg_version("bankai-auto-arima"),
                    "statsforecast": _pkg_version("statsforecast"),
                    "datasetsforecast": _pkg_version("datasetsforecast"),
                    "numpy": _pkg_version("numpy"),
                    "pandas": _pkg_version("pandas"),
                },
            },
        )
    except Exception as exc:
        if args.handshake and not done_file.exists():
            done_file.touch()
        result["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
    finally:
        atomic_json(output_path, result)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Single-trial AutoARIMA benchmark worker.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--method", required=True, choices=("bankai", "statsforecast"))
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--output", required=True)
    parser.add_argument("--handshake", action="store_true")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--no-strict-topology", action="store_true")
    parser.add_argument("--save-series-metrics", action="store_true")
    args = parser.parse_args(argv)
    run_worker(args)


if __name__ == "__main__":
    main()
