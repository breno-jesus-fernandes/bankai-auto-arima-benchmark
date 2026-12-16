"""Process-isolated single-trial worker with optional stage-by-stage profiling."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import importlib.metadata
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


def _run_bankai_profiled(
    train_df: Any,
    season_length: int,
    freq: str | int,
    horizon: int,
    threads: int,
) -> tuple[Any, dict[str, Any]]:
    import numpy as np
    import pandas as pd
    from bankai_auto_arima._native import auto_arima_panel_fit
    from bankai_auto_arima.core import _generate_future_ds, _prepare_panel
    from bankai_auto_arima.models import AutoARIMA as BankaiAutoARIMA

    model = BankaiAutoARIMA(season_length=season_length)
    t_total_0 = time.perf_counter()

    t0 = time.perf_counter()
    y_flat, indptr, uids, last_ds = _prepare_panel(train_df, "unique_id", "ds", "y")
    t_prepare = time.perf_counter() - t0

    t0 = time.perf_counter()
    uid_rep = np.repeat(uids, horizon)
    ds_future = _generate_future_ds(last_ds, horizon, freq)
    t_future_ds = time.perf_counter() - t0

    t0 = time.perf_counter()
    panel = auto_arima_panel_fit(y_flat, indptr, n_jobs=threads, **model._rust_kwargs())
    t_rust_fit = time.perf_counter() - t0

    t0 = time.perf_counter()
    means, _ = panel.predict(horizon, [])
    t_rust_predict = time.perf_counter() - t0

    t0 = time.perf_counter()
    pred_df = pd.DataFrame({"unique_id": uid_rep, "ds": ds_future, model.alias: means})
    t_df_build = time.perf_counter() - t0

    t_total = time.perf_counter() - t_total_0
    stages = {
        "prepare_panel_s": t_prepare,
        "generate_future_ds_s": t_future_ds,
        "rust_fit_s": t_rust_fit,
        "rust_predict_s": t_rust_predict,
        "dataframe_build_s": t_df_build,
        "total_profiled_s": t_total,
        "prepare_panel_pct": 100.0 * t_prepare / t_total if t_total > 0 else 0.0,
        "rust_fit_pct": 100.0 * t_rust_fit / t_total if t_total > 0 else 0.0,
        "rust_predict_pct": 100.0 * t_rust_predict / t_total if t_total > 0 else 0.0,
    }
    return pred_df, stages


def _diagnose_bankai_sub_stages(train_df: Any, season_length: int, sample_size: int = 100) -> dict[str, Any]:
    """Post-timing single-thread diagnostic breakdown (ndiffs, nsdiffs, per-series fit tail latency)."""
    import numpy as np
    from bankai_auto_arima import AutoARIMA as BankaiAutoARIMA
    from bankai_auto_arima import ndiffs, nsdiffs
    from bankai_auto_arima.core import _prepare_panel

    y_flat, indptr, uids, _ = _prepare_panel(train_df, "unique_id", "ds", "y")
    n_total = len(uids)
    take = min(sample_size, n_total)
    step = max(1, n_total // take)
    indices = list(range(0, n_total, step))[:take]

    ndiffs_ms = []
    nsdiffs_ms = []
    fit_ms = []
    slowest: list[tuple[float, str, int]] = []
    model = BankaiAutoARIMA(season_length=season_length)

    for idx in indices:
        s, e = int(indptr[idx]), int(indptr[idx + 1])
        y = y_flat[s:e]
        uid = str(uids[idx])

        t0 = time.perf_counter()
        if season_length > 1:
            _ = nsdiffs(y, m=season_length)
        t_ns = (time.perf_counter() - t0) * 1000.0
        nsdiffs_ms.append(t_ns)

        t0 = time.perf_counter()
        _ = ndiffs(y)
        t_nd = (time.perf_counter() - t0) * 1000.0
        ndiffs_ms.append(t_nd)

        t0 = time.perf_counter()
        model.fit(y)
        t_fit = (time.perf_counter() - t0) * 1000.0
        fit_ms.append(t_fit)
        slowest.append((t_fit, uid, len(y)))

    fit_arr = np.array(fit_ms, dtype=np.float64)
    nd_arr = np.array(ndiffs_ms, dtype=np.float64)
    ns_arr = np.array(nsdiffs_ms, dtype=np.float64)
    slowest.sort(key=lambda x: x[0], reverse=True)

    return {
        "sample_series": len(indices),
        "ndiffs_mean_ms": float(np.mean(nd_arr)),
        "nsdiffs_mean_ms": float(np.mean(ns_arr)),
        "fit_mean_ms": float(np.mean(fit_arr)),
        "fit_p50_ms": float(np.quantile(fit_arr, 0.50)),
        "fit_p90_ms": float(np.quantile(fit_arr, 0.90)),
        "fit_p95_ms": float(np.quantile(fit_arr, 0.95)),
        "fit_p99_ms": float(np.quantile(fit_arr, 0.99)),
        "fit_max_ms": float(np.max(fit_arr)),
        "stationarity_pct_of_fit": float(100.0 * (np.mean(nd_arr) + np.mean(ns_arr)) / np.mean(fit_arr))
        if np.mean(fit_arr) > 0
        else 0.0,
        "top_10_slowest_series": [
            {"unique_id": uid, "length": length, "fit_ms": round(ms, 2)}
            for ms, uid, length in slowest[:10]
        ],
    }


def _run_forecast(
    method: str,
    train_df: Any,
    season_length: int,
    freq: str | int,
    horizon: int,
    threads: int,
    profile_stages: bool,
) -> tuple[Any, dict[str, Any] | None]:
    if method == "bankai":
        if profile_stages:
            return _run_bankai_profiled(train_df, season_length, freq, horizon, threads)
        from bankai_auto_arima import AutoARIMA as BankaiAutoARIMA
        from bankai_auto_arima import StatsForecast as BankaiSF

        sf = BankaiSF(models=[BankaiAutoARIMA(season_length=season_length)], freq=freq, n_jobs=threads)
        return sf.forecast(df=train_df, h=horizon), None
    if method == "statsforecast":
        from statsforecast import StatsForecast as NixtlaSF
        from statsforecast.models import AutoARIMA as NixtlaAutoARIMA

        sf = NixtlaSF(models=[NixtlaAutoARIMA(season_length=season_length)], freq=freq, n_jobs=threads)
        return sf.forecast(df=train_df, h=horizon), None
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

        if args.handshake:
            ready_file.touch()
            while not go_file.exists():
                time.sleep(0.001)

        t0 = time.perf_counter()
        pred_df, stage_profile = _run_forecast(
            method=args.method,
            train_df=bundle.train_df,
            season_length=profile.season_length,
            freq=profile.freq,
            horizon=profile.horizon,
            threads=args.threads,
            profile_stages=args.profile_stages,
        )
        elapsed_s = time.perf_counter() - t0
        end_rss = int(proc.memory_info().rss)
        highwater = vmhwm_bytes()

        if args.handshake:
            done_file.touch()

        sub_stage_diag = None
        if args.profile_stages and args.method == "bankai":
            sub_stage_diag = _diagnose_bankai_sub_stages(bundle.train_df, profile.season_length)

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
                "stage_profile": stage_profile,
                "sub_stage_diagnostic": sub_stage_diag,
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
    parser.add_argument("--profile-stages", action="store_true")
    args = parser.parse_args(argv)
    run_worker(args)


if __name__ == "__main__":
    main()
