"""Process-isolated benchmark runner with RSS polling, stage profiling, fail-fast, and S3 upload."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import psutil

from .config import METHODS, PROFILES, PROTOCOL, atomic_json
from .datasets import prepare_dataset
from .memory import CgroupPeak, PeakTracker, sample_tree
from .engines import DEFAULT_LEVELS, DEFAULT_NMODELS, ENGINE_PROFILES, get_engine_profile


def _process_tree_rss_bytes(proc: psutil.Process) -> int:
    total = 0
    try:
        total += int(proc.memory_info().rss)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return 0
    try:
        children = proc.children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        children = []
    for child in children:
        try:
            total += int(child.memory_info().rss)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total


def _run_isolated_trial(
    *,
    dataset: str,
    bundle_dir: Path,
    method: str,
    threads: int,
    repeat: int,
    work_dir: Path,
    timeout_seconds: int,
    no_warmup: bool,
    no_strict_topology: bool,
    save_series_metrics: bool,
    profile_stages: bool,
    final_output: Path,
    levels: list[float] | None = None,
    nmodels: int = DEFAULT_NMODELS,
    pss_interval_seconds: float = 0.05,
) -> dict[str, Any]:
    worker_out = work_dir / f"{dataset}-{method}-t{threads}-r{repeat}.json"
    ready_file = worker_out.with_suffix(".ready")
    go_file = worker_out.with_suffix(".go")
    done_file = worker_out.with_suffix(".done")
    for p in (worker_out, ready_file, go_file, done_file):
        if p.exists():
            p.unlink()

    cmd = [
        sys.executable,
        "-m",
        "bankai_arima_benchmark.worker",
        "--dataset",
        dataset,
        "--bundle",
        str(bundle_dir),
        "--method",
        method,
        "--threads",
        str(threads),
        "--repeat",
        str(repeat),
        "--output",
        str(worker_out),
        "--handshake",
        "--nmodels",
        str(nmodels),
        "--levels",
        *[f"{lv:g}" for lv in (DEFAULT_LEVELS if levels is None else levels)],
    ]
    if no_warmup:
        cmd.append("--no-warmup")
    if no_strict_topology:
        cmd.append("--no-strict-topology")
    if save_series_metrics:
        cmd.append("--save-series-metrics")
    if profile_stages:
        cmd.append("--profile-stages")

    child = subprocess.Popen(cmd)
    ps_proc = psutil.Process(child.pid)
    deadline = time.monotonic() + timeout_seconds

    try:
        while not ready_file.exists():
            if child.poll() is not None:
                break
            if time.monotonic() > deadline:
                child.kill()
                raise TimeoutError(f"Worker timed out before ready: {dataset}/{method}")
            time.sleep(0.01)

        baseline_tree_rss = _process_tree_rss_bytes(ps_proc) if child.poll() is None else 0
        peak_tree_rss = baseline_tree_rss
        # Physical memory: PSS over the tree (shared pages weighted 1/k) plus the
        # kernel high-water mark of the cgroup, reset right before the timed region.
        pss_tracker = PeakTracker()
        pss_tracker.update(sample_tree(child.pid))
        cgroup = CgroupPeak()
        cgroup.reset()
        cgroup_baseline = cgroup.current_bytes()
        next_pss = time.monotonic()
        go_file.touch()

        while not done_file.exists() and child.poll() is None:
            peak_tree_rss = max(peak_tree_rss, _process_tree_rss_bytes(ps_proc))
            if time.monotonic() >= next_pss:
                pss_tracker.update(sample_tree(child.pid))
                next_pss = time.monotonic() + pss_interval_seconds
            if time.monotonic() > deadline:
                for sub in ps_proc.children(recursive=True):
                    sub.kill()
                child.kill()
                raise TimeoutError(f"Worker timed out during forecast: {dataset}/{method}")
            time.sleep(0.005)

        pss_tracker.update(sample_tree(child.pid))
        cgroup_block = cgroup.to_dict(baseline_current_bytes=cgroup_baseline)
        cgroup.close()
        remaining = max(5.0, deadline - time.monotonic())
        child.wait(timeout=remaining)
    except Exception:
        try:
            for sub in ps_proc.children(recursive=True):
                sub.kill()
            child.kill()
        except Exception:
            pass
        raise

    if not worker_out.exists():
        raise RuntimeError(f"Worker exited with code {child.returncode} without writing output JSON")

    payload = json.loads(worker_out.read_text(encoding="utf-8"))
    if payload.get("status") == "success":
        exec_block = payload.setdefault("execution", {})
        exec_block["baseline_tree_rss_bytes"] = baseline_tree_rss
        exec_block["peak_tree_rss_bytes"] = peak_tree_rss
        exec_block["delta_peak_tree_rss_bytes"] = max(0, peak_tree_rss - baseline_tree_rss)
        exec_block["peak_tree_rss_mib"] = peak_tree_rss / (1024.0 * 1024.0)
        exec_block["delta_peak_tree_rss_mib"] = max(0, peak_tree_rss - baseline_tree_rss) / (1024.0 * 1024.0)
        memory_block = {**pss_tracker.to_dict(), **cgroup_block, "pss_interval_seconds": pss_interval_seconds}
        exec_block["memory"] = memory_block
        # Headline physical-memory figures (the RSS sum above is kept only for continuity).
        exec_block["pss_peak_mib"] = memory_block.get("pss_peak_mib")
        exec_block["cgroup_memory_peak_mib"] = memory_block.get("cgroup_memory_peak_mib")

    if save_series_metrics and payload.get("series_metrics_file"):
        src_csv = Path(payload["series_metrics_file"])
        if src_csv.exists():
            dst_csv = final_output.with_suffix(".series.csv")
            dst_csv.parent.mkdir(parents=True, exist_ok=True)
            dst_csv.write_bytes(src_csv.read_bytes())
            payload["series_metrics_file"] = str(dst_csv)

    atomic_json(final_output, payload)
    return payload


def _fmt_mib(value: float | None) -> str:
    return f"{value:.1f} MiB" if value is not None else "n/a"


def _upload_s3(bucket: str, prefix: str, path: Path) -> None:
    import boto3

    s3 = boto3.client("s3")
    key = f"{prefix.rstrip('/')}/{path.name}"
    s3.upload_file(str(path), bucket, key)


def _check_fail_fast(
    cell_results: dict[str, dict[str, Any]],
    max_smape_delta: float,
) -> list[str]:
    reasons: list[str] = []
    def _first(engine: str) -> dict[str, Any] | None:
        for name, payload in cell_results.items():
            if get_engine_profile(name).engine == engine:
                return payload
        return None

    bk = _first("bankai")
    sf = _first("statsforecast")
    if bk is None or bk.get("status") != "success":
        reasons.append("bankai failed to execute")
        return reasons
    if sf is None or sf.get("status") != "success":
        return reasons

    bk_t = bk["execution"]["forecast_seconds"]
    sf_t = sf["execution"]["forecast_seconds"]
    if bk_t > sf_t:
        reasons.append(f"bankai slower than statsforecast ({bk_t:.2f}s vs {sf_t:.2f}s)")

    bk_ac = bk["accuracy"]
    sf_ac = sf["accuracy"]
    n_series = bk_ac["n_series"]
    if bk_ac.get("n_nan_series", 0) > 0:
        reasons.append(f"bankai produced NaN in {bk_ac['n_nan_series']}/{n_series} series")
    extreme_limit = max(2, int(0.01 * n_series))
    if bk_ac.get("n_extreme_series", 0) > extreme_limit and bk_ac["n_extreme_series"] > sf_ac.get("n_extreme_series", 0):
        reasons.append(
            f"bankai extreme blowups ({bk_ac['n_extreme_series']}) > statsforecast ({sf_ac.get('n_extreme_series', 0)})"
        )

    bk_smape = bk_ac.get("global_smape")
    sf_smape = sf_ac.get("global_smape")
    if bk_smape is None:
        reasons.append("bankai global_smape is None/NaN")
    elif sf_smape is not None and (bk_smape - sf_smape) > max_smape_delta:
        reasons.append(
            f"bankai sMAPE worse by +{bk_smape - sf_smape:.2f}pp ({bk_smape:.2f}% vs {sf_smape:.2f}%)"
        )
    return reasons


def run_benchmark(args: argparse.Namespace) -> list[dict[str, Any]]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    results: list[dict[str, Any]] = []
    stop_early = False

    with tempfile.TemporaryDirectory(prefix="bankai-arima-worker-") as tmp:
        work_dir = Path(tmp)
        for dataset in args.datasets:
            if stop_early:
                break
            print(f"[{datetime.now(timezone.utc).isoformat()}] Preparing dataset: {dataset}", flush=True)
            bundle_dir = prepare_dataset(
                dataset,
                cache_dir,
                max_series_override=args.max_series,
                seed=args.seed,
            )

            for threads in args.threads:
                if stop_early:
                    break
                for repeat in range(1, args.repeats + 1):
                    cell_results: dict[str, dict[str, Any]] = {}
                    order = list(args.methods) if repeat % 2 == 1 else list(reversed(args.methods))
                    for method in order:
                        tag = f"{dataset}-t{threads}-r{repeat}-{method}"
                        out_file = output_dir / f"{tag}.json"
                        print(f"  -> Running {tag} ...", flush=True)
                        payload = _run_isolated_trial(
                            dataset=dataset,
                            bundle_dir=bundle_dir,
                            method=method,
                            threads=threads,
                            repeat=repeat,
                            work_dir=work_dir,
                            timeout_seconds=args.timeout_seconds,
                            no_warmup=args.no_warmup,
                            no_strict_topology=args.no_strict_topology,
                            save_series_metrics=args.save_series_metrics,
                            profile_stages=args.profile_stages,
                            final_output=out_file,
                            levels=args.levels,
                            nmodels=args.nmodels,
                            pss_interval_seconds=args.pss_interval_ms / 1000.0,
                        )
                        results.append(payload)
                        cell_results[method] = payload

                        if payload.get("status") == "success":
                            ex = payload["execution"]
                            ac = payload["accuracy"]
                            smape_val = ac.get("global_smape")
                            smape_str = f"{smape_val:.2f}%" if smape_val is not None else "NaN"
                            print(
                                f"     OK | {ex['forecast_seconds']:.2f}s | "
                                f"{ex['throughput_series_per_sec']:.1f} series/s | "
                                f"PSS {_fmt_mib(ex.get('pss_peak_mib'))} | RSS-sum {ex['peak_tree_rss_mib']:.1f} MiB | "
                                f"sMAPE {smape_str} | p95={ac['series_smape']['p95']:.2f}% | "
                                f"extreme={ac['n_extreme_series']} nan={ac['n_nan_series']}",
                                flush=True,
                            )
                            tm = ex.get("timing")
                            if tm:
                                print(
                                    f"     TIMING | prep={tm['prep_seconds']:.3f}s | "
                                    f"engine={tm['engine_seconds']:.3f}s | post={tm['post_seconds']:.3f}s | "
                                    f"warmup={ex.get('warmup_seconds', 0.0):.3f}s (untimed)",
                                    flush=True,
                                )
                            sd = ex.get("sub_stage_diagnostic")
                            if sd:
                                print(
                                    f"     SUB-STAGE (n={sd['sample_series']}) | "
                                    f"ndiffs={sd['ndiffs_mean_ms']:.2f}ms nsdiffs={sd['nsdiffs_mean_ms']:.2f}ms "
                                    f"({sd['stationarity_pct_of_fit']:.1f}% of fit) | "
                                    f"fit p50={sd['fit_p50_ms']:.2f}ms p95={sd['fit_p95_ms']:.2f}ms "
                                    f"p99={sd['fit_p99_ms']:.2f}ms max={sd['fit_max_ms']:.2f}ms",
                                    flush=True,
                                )
                        else:
                            err = payload.get("error", {})
                            print(f"     FAILED | {err.get('type')}: {err.get('message')}", flush=True)

                        if args.bucket:
                            prefix = f"{args.experiment or PROTOCOL}"
                            _upload_s3(args.bucket, prefix, out_file)
                            csv_file = out_file.with_suffix(".series.csv")
                            if csv_file.exists():
                                _upload_s3(args.bucket, prefix, csv_file)

                    if args.fail_fast and len(cell_results) >= 2:
                        reasons = _check_fail_fast(cell_results, args.max_smape_delta)
                        if reasons:
                            print(f"  !! FAIL-FAST TRIGGERED on {dataset} (t={threads}): {'; '.join(reasons)}", flush=True)
                            ff_file = output_dir / "fail_fast.json"
                            atomic_json(
                                ff_file,
                                {
                                    "triggered_at_utc": datetime.now(timezone.utc).isoformat(),
                                    "dataset": dataset,
                                    "threads": threads,
                                    "repeat": repeat,
                                    "reasons": reasons,
                                },
                            )
                            if args.bucket:
                                _upload_s3(args.bucket, f"{args.experiment or PROTOCOL}", ff_file)
                            stop_early = True
                            break

    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="bankai-arima-bench",
        description="Process-isolated benchmark suite for bankai-auto-arima vs statsforecast vs R forecast.",
    )
    parser.add_argument("--datasets", nargs="+", default=["m3_monthly"], choices=sorted(PROFILES))
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(METHODS),
        choices=sorted(ENGINE_PROFILES),
        help="Engine profiles: {bankai,sf,r}_{exact,approx,auto} or the legacy bankai/statsforecast defaults.",
    )
    parser.add_argument("--levels", nargs="*", type=float, default=list(DEFAULT_LEVELS), help="Prediction interval levels.")
    parser.add_argument("--nmodels", type=int, default=DEFAULT_NMODELS, help="Stepwise model budget for every engine.")
    parser.add_argument("--threads", nargs="+", type=int, default=[4])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-series", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--cache-dir", default="/tmp/bankai-arima-cache")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--bucket", default=None)
    parser.add_argument("--experiment", default=PROTOCOL)
    parser.add_argument(
        "--pss-interval-ms",
        type=float,
        default=50.0,
        help="Sampling period of the PSS reader (/proc/<pid>/smaps_rollup) over the process tree.",
    )
    parser.add_argument("--timeout-seconds", type=int, default=7200)
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--no-strict-topology", action="store_true")
    parser.add_argument("--save-series-metrics", action="store_true")
    parser.add_argument("--profile-stages", action="store_true", help="Log per-stage timing breakdown for bankai.")
    parser.add_argument("--fail-fast", action="store_true", help="Stop remaining runs if bankai loses on speed or sMAPE.")
    parser.add_argument("--max-smape-delta", type=float, default=1.0, help="Allowed sMAPE delta (pp) before fail-fast.")
    args = parser.parse_args(argv)
    run_benchmark(args)


if __name__ == "__main__":
    main()
