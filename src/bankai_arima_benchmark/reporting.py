"""Aggregate trial JSON artifacts into Markdown tables, CSV summaries, and worst-series diagnostics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
from typing import Any

import pandas as pd


def _median(values: list[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    return float(statistics.median(clean)) if clean else None


def load_trials(results_dir: str | Path) -> list[dict[str, Any]]:
    root = Path(results_dir)
    trials = []
    for path in sorted(root.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and "method" in data and "dataset" in data:
            data["_file"] = str(path)
            trials.append(data)
    return trials


def aggregate(results_dir: str | Path, output_dir: str | Path) -> pd.DataFrame:
    trials = load_trials(results_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    for trial in trials:
        if trial.get("status") != "success":
            continue
        key = (str(trial["dataset"]), int(trial["threads"]), str(trial["method"]))
        grouped.setdefault(key, []).append(trial)

    rows = []
    for (dataset, threads, method), items in sorted(grouped.items()):
        n_series = items[0]["dataset_meta"]["n_series"]
        horizon = items[0]["profile"]["horizon"]
        rows.append(
            {
                "dataset": dataset,
                "n_series": n_series,
                "horizon": horizon,
                "threads": threads,
                "method": method,
                "repeats": len(items),
                "time_s": _median([x["execution"]["forecast_seconds"] for x in items]),
                "throughput_sps": _median([x["execution"]["throughput_series_per_sec"] for x in items]),
                "peak_rss_mib": _median([x["execution"].get("peak_tree_rss_mib") for x in items]),
                "delta_rss_mib": _median([x["execution"].get("delta_peak_tree_rss_mib") for x in items]),
                "global_smape": _median([x["accuracy"].get("global_smape") for x in items]),
                "global_wape": _median([x["accuracy"].get("global_wape") for x in items]),
                "global_bias_pct": _median([x["accuracy"].get("global_bias_pct") for x in items]),
                "global_vn1_score": _median([x["accuracy"].get("global_vn1_score") for x in items]),
                "mean_smape": _median([x["accuracy"]["series_smape"].get("mean") for x in items]),
                "p50_smape": _median([x["accuracy"]["series_smape"].get("p50") for x in items]),
                "p95_smape": _median([x["accuracy"]["series_smape"].get("p95") for x in items]),
                "p99_smape": _median([x["accuracy"]["series_smape"].get("p99") for x in items]),
                "mean_mase": _median([x["accuracy"]["series_mase"].get("mean") for x in items]),
                "p50_mase": _median([x["accuracy"]["series_mase"].get("p50") for x in items]),
                "n_nan_series": max(int(x["accuracy"].get("n_nan_series", 0)) for x in items),
                "n_extreme_series": max(int(x["accuracy"].get("n_extreme_series", 0)) for x in items),
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        # Compute speedup vs statsforecast for matching (dataset, threads)
        sf_times = {
            (r["dataset"], r["threads"]): r["time_s"]
            for _, r in df[df["method"] == "statsforecast"].iterrows()
            if pd.notna(r["time_s"]) and r["time_s"] > 0
        }
        df["speedup_vs_sf"] = [
            sf_times[(r["dataset"], r["threads"])] / r["time_s"]
            if (r["dataset"], r["threads"]) in sf_times and pd.notna(r["time_s"]) and r["time_s"] > 0
            else None
            for _, r in df.iterrows()
        ]
        df.to_csv(out / "summary.csv", index=False)

    # Render Markdown summary
    md_lines = ["# Benchmark Summary (`bankai-auto-arima` vs `statsforecast`)", ""]
    if df.empty:
        md_lines.append("_No successful trials found._")
    else:
        headers = [
            "Dataset",
            "Series",
            "Threads",
            "Method",
            "Time (s)",
            "Series/s",
            "Speedup",
            "Peak RSS (MiB)",
            "sMAPE (%)",
            "WAPE (%)",
            "Bias (%)",
            "VN1 Score",
            "p50 sMAPE",
            "p95 sMAPE",
            "p99 sMAPE",
            "MASE",
            "NaN",
            "Extreme",
        ]
        md_lines.append("| " + " | ".join(headers) + " |")
        md_lines.append("| " + " | ".join(["---"] * 4 + ["---:"] * (len(headers) - 4)) + " |")
        for _, r in df.iterrows():
            def _fmt(val: Any, spec: str = ".2f", suffix: str = "") -> str:
                if val is None or pd.isna(val):
                    return "—"
                return f"{val:{spec}}{suffix}"

            md_lines.append(
                "| "
                + " | ".join(
                    [
                        str(r["dataset"]),
                        str(int(r["n_series"])),
                        str(int(r["threads"])),
                        str(r["method"]),
                        _fmt(r["time_s"], ".2f"),
                        _fmt(r["throughput_sps"], ".1f"),
                        _fmt(r["speedup_vs_sf"], ".2f", "x"),
                        _fmt(r["peak_rss_mib"], ".1f"),
                        _fmt(r["global_smape"], ".2f"),
                        _fmt(r["global_wape"], ".2f"),
                        _fmt(r["global_bias_pct"], "+.2f"),
                        _fmt(r["global_vn1_score"], ".2f"),
                        _fmt(r["p50_smape"], ".2f"),
                        _fmt(r["p95_smape"], ".2f"),
                        _fmt(r["p99_smape"], ".2f"),
                        _fmt(r["mean_mase"], ".3f"),
                        str(int(r["n_nan_series"])),
                        str(int(r["n_extreme_series"])),
                    ]
                )
                + " |"
            )

    # Head-to-head series diagnostics if per-series CSVs exist
    worst_frames = []
    by_ds_t: dict[tuple[str, int], dict[str, Path]] = {}
    for trial in trials:
        if trial.get("status") != "success" or not trial.get("series_metrics_file"):
            continue
        csv_path = Path(trial["series_metrics_file"])
        if not csv_path.exists():
            # Try sibling next to JSON in case files were downloaded from S3
            alt = Path(trial["_file"]).with_suffix(".series.csv")
            csv_path = alt if alt.exists() else csv_path
        if csv_path.exists():
            by_ds_t.setdefault((trial["dataset"], int(trial["threads"])), {})[trial["method"]] = csv_path

    if by_ds_t:
        md_lines.extend(["", "## Head-to-Head Per-Series Comparison (`bankai` vs `statsforecast`)", ""])
        for (dataset, threads), paths in sorted(by_ds_t.items()):
            if "bankai" not in paths or "statsforecast" not in paths:
                continue
            bk = pd.read_csv(paths["bankai"])
            sf = pd.read_csv(paths["statsforecast"])
            merged = bk.merge(sf, on="unique_id", suffixes=("_bankai", "_sf"))
            merged["smape_diff"] = merged["smape_bankai"] - merged["smape_sf"]
            merged["dataset"] = dataset
            merged["threads"] = threads
            bk_wins = int((merged["smape_diff"] < -1e-9).sum())
            sf_wins = int((merged["smape_diff"] > 1e-9).sum())
            ties = len(merged) - bk_wins - sf_wins
            md_lines.append(
                f"- **{dataset} (t={threads})**: `bankai` wins {bk_wins}/{len(merged)} "
                f"({100.0 * bk_wins / len(merged):.1f}%), `statsforecast` wins {sf_wins}/{len(merged)} "
                f"({100.0 * sf_wins / len(merged):.1f}%), ties {ties}."
            )
            worst_frames.append(merged.sort_values("smape_diff", ascending=False).head(50))

    if worst_frames:
        pd.concat(worst_frames, ignore_index=True).to_csv(out / "worst_series.csv", index=False)

    (out / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return df


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="bankai-arima-report", description="Aggregate AutoARIMA benchmark results.")
    parser.add_argument("results_dir", help="Directory containing trial JSON files.")
    parser.add_argument("--output", default="reports", help="Directory to write summary.md / summary.csv.")
    args = parser.parse_args(argv)
    aggregate(args.results_dir, args.output)
    print(f"Report written to {Path(args.output) / 'summary.md'}")


if __name__ == "__main__":
    main()
