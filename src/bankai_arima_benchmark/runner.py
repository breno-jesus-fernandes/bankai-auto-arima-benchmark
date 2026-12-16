"""Process-isolated benchmark runner with external RSS tree polling and S3 upload."""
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
    final_output: Path,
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
    ]
    if no_warmup:
        cmd.append("--no-warmup")
    if no_strict_topology:
        cmd.append("--no-strict-topology")
    if save_series_metrics:
        cmd.append("--save-series-metrics")

    child = subprocess.Popen(cmd)
    ps_proc = psutil.Process(child.pid)
    deadline = time.monotonic() + timeout_seconds

    try:
        # Wait for worker to finish dataset loading + warmup
        while not ready_file.exists():
            if child.poll() is not None:
                break
            if time.monotonic() > deadline:
                child.kill()
                raise TimeoutError(f"Worker timed out before ready: {dataset}/{method}")
            time.sleep(0.01)

        baseline_tree_rss = _process_tree_rss_bytes(ps_proc) if child.poll() is None else 0
        peak_tree_rss = baseline_tree_rss
        go_file.touch()

        while not done_file.exists() and child.poll() is None:
            peak_tree_rss = max(peak_tree_rss, _process_tree_rss_bytes(ps_proc))
            if time.monotonic() > deadline:
                for sub in ps_proc.children(recursive=True):
                    sub.kill()
                child.kill()
                raise TimeoutError(f"Worker timed out during forecast: {dataset}/{method}")
            time.sleep(0.005)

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

    # Copy series metrics file if generated
    if save_series_metrics and payload.get("series_metrics_file"):
        src_csv = Path(payload["series_metrics_file"])
        if src_csv.exists():
            dst_csv = final_output.with_suffix(".series.csv")
            dst_csv.parent.mkdir(parents=True, exist_ok=True)
            dst_csv.write_bytes(src_csv.read_bytes())
            payload["series_metrics_file"] = str(dst_csv)

    atomic_json(final_output, payload)
    return payload


def _upload_s3(bucket: str, prefix: str, path: Path) -> None:
    import boto3

    s3 = boto3.client("s3")
    key = f"{prefix.rstrip('/')}/{path.name}"
    s3.upload_file(str(path), bucket, key)


def run_benchmark(args: argparse.Namespace) -> list[dict[str, Any]]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="bankai-arima-worker-") as tmp:
        work_dir = Path(tmp)
        for dataset in args.datasets:
            print(f"[{datetime.now(timezone.utc).isoformat()}] Preparing dataset: {dataset}", flush=True)
            bundle_dir = prepare_dataset(
                dataset,
                cache_dir,
                max_series_override=args.max_series,
                seed=args.seed,
            )

            for threads in args.threads:
                for repeat in range(1, args.repeats + 1):
                    # Interleave methods across repeats to reduce drift bias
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
                            final_output=out_file,
                        )
                        results.append(payload)

                        if payload.get("status") == "success":
                            ex = payload["execution"]
                            ac = payload["accuracy"]
                            smape_val = ac.get("global_smape")
                            smape_str = f"{smape_val:.2f}%" if smape_val is not None else "NaN"
                            print(
                                f"     OK | {ex['forecast_seconds']:.2f}s | "
                                f"{ex['throughput_series_per_sec']:.1f} series/s | "
                                f"peak RSS {ex['peak_tree_rss_mib']:.1f} MiB | "
                                f"sMAPE {smape_str} | extreme={ac['n_extreme_series']} nan={ac['n_nan_series']}",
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

    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="bankai-arima-bench",
        description="Process-isolated benchmark suite for bankai-auto-arima vs statsforecast.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["m3_monthly"],
        choices=sorted(PROFILES),
        help="Dataset profiles to benchmark.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(METHODS),
        choices=list(METHODS),
        help="Engines to compare.",
    )
    parser.add_argument(
        "--threads",
        nargs="+",
        type=int,
        default=[4],
        help="One or more thread counts (e.g., --threads 8 16 32 64).",
    )
    parser.add_argument("--repeats", type=int, default=1, help="Repeats per (dataset, threads, method).")
    parser.add_argument("--max-series", type=int, default=None, help="Override max series count (useful for smoke tests).")
    parser.add_argument("--seed", type=int, default=None, help="Optional deterministic seed when sampling max-series.")
    parser.add_argument("--cache-dir", default="/tmp/bankai-arima-cache", help="Directory for cached datasets.")
    parser.add_argument("--output-dir", default="results", help="Directory for JSON result artifacts.")
    parser.add_argument("--bucket", default=None, help="Optional S3 bucket to upload artifacts.")
    parser.add_argument("--experiment", default=PROTOCOL, help="S3 key prefix / experiment identifier.")
    parser.add_argument("--timeout-seconds", type=int, default=7200, help="Per-trial timeout in seconds.")
    parser.add_argument("--no-warmup", action="store_true", help="Disable Numba JIT warmup for statsforecast.")
    parser.add_argument(
        "--no-strict-topology",
        action="store_true",
        help="Allow logical CPU affinity fallback on virtualized CI hosts.",
    )
    parser.add_argument(
        "--save-series-metrics",
        action="store_true",
        help="Save per-series accuracy CSV alongside each trial JSON for worst-series analysis.",
    )
    args = parser.parse_args(argv)
    run_benchmark(args)


if __name__ == "__main__":
    main()
