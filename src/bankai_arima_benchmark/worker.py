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
from .engines import ENGINE_PROFILES, DEFAULT_LEVELS, DEFAULT_NMODELS, get_engine_profile, normalize_levels, run_engine, warmup
from .topology import configure_threads, cpu_model, vmhwm_bytes


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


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
        engine_profile = get_engine_profile(args.method)
        levels = normalize_levels(args.levels)
        topology_info = configure_threads(
            threads=args.threads,
            engine=engine_profile.engine,
            strict_topology=not args.no_strict_topology,
        )

        import psutil
        from .datasets import load_prepared
        from .metrics import compute_metrics

        bundle = load_prepared(args.bundle)
        profile = bundle.profile

        # Explicit warmup of every engine, always outside the timed region.
        # bankai/statsforecast warm up here; R warms up inside its own process
        # and reports it as timing.r_warmup_seconds.
        warmup_s = 0.0
        if not args.no_warmup:
            warmup_s = warmup(engine_profile, profile.season_length, levels)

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
        pred_df, timing, engine_meta = run_engine(
            engine_profile,
            bundle.train_df,
            season_length=profile.season_length,
            freq=profile.freq,
            horizon=profile.horizon,
            threads=args.threads,
            levels=levels,
            nmodels=args.nmodels,
            work_dir=output_path.parent / f"{output_path.stem}-engine",
            r_warmup=not args.no_warmup,
        )
        wall_s = time.perf_counter() - t0
        # Comparable end-to-end time: data conversion + pure fit/forecast + result
        # assembly. For R it excludes interpreter startup, package load and warmup
        # (the Python engines import and warm up before the clock starts).
        elapsed_s = timing["end_to_end_seconds"]
        if engine_profile.engine == "r":
            warmup_s = timing["r_warmup_seconds"]
        end_rss = int(proc.memory_info().rss)
        highwater = vmhwm_bytes()

        if args.handshake:
            done_file.touch()

        sub_stage_diag = None
        if args.profile_stages and engine_profile.engine == "bankai":
            sub_stage_diag = _diagnose_bankai_sub_stages(bundle.train_df, profile.season_length)

        accuracy, per_series = compute_metrics(
            train_df=bundle.train_df,
            test_df=bundle.test_df,
            pred_df=pred_df,
            season_length=profile.season_length,
            levels=levels,
            source=profile.source,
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
                "fit_predict_seconds": timing["engine_seconds"],
                "timed_region_wall_seconds": wall_s,
                "warmup_seconds": warmup_s,
                "warmup_declared": not args.no_warmup,
                "timing": timing,
                "throughput_series_per_sec": bundle.n_series / elapsed_s if elapsed_s > 0 else None,
                "baseline_rss_bytes": baseline_rss,
                "end_rss_bytes": end_rss,
                "vmhwm_bytes": highwater,
                "vmhwm_reset": hwm_reset,
                "sub_stage_diagnostic": sub_stage_diag,
            },
            engine={
                **engine_profile.to_dict(),
                "nmodels": args.nmodels,
                "levels": list(levels),
                "stepwise": True,
                "meta": engine_meta,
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
                "r_engine": {
                    "r_version": engine_meta.get("r_version"),
                    "forecast_version": engine_meta.get("forecast_version"),
                }
                if engine_profile.engine == "r"
                else None,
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
    parser.add_argument("--method", required=True, choices=sorted(ENGINE_PROFILES))
    parser.add_argument("--levels", nargs="*", type=float, default=list(DEFAULT_LEVELS))
    parser.add_argument("--nmodels", type=int, default=DEFAULT_NMODELS)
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
