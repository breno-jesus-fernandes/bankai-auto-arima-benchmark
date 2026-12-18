"""Generate publication-grade core-scaling charts from multi-repeat benchmark JSONs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_scaling_frame(results_dir: Path, dataset: str | None = None) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for path in sorted(results_dir.glob("*.json")):
        if path.name == "manifest.json":
            continue
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec.get("status") != "success":
            continue
        if dataset is not None and rec.get("dataset") != dataset:
            continue
        exe = rec.get("execution", {})
        acc = rec.get("accuracy", {})
        rows.append(
            {
                "dataset": rec["dataset"],
                "n_series": int(rec.get("dataset_meta", {}).get("n_series", 0)),
                "method": rec["method"],
                "threads": int(rec["threads"]),
                "repeat": int(rec.get("repeat", 1)),
                "seconds": float(exe["forecast_seconds"]),
                "series_per_sec": float(exe["throughput_series_per_sec"]),
                "peak_rss_gib": float(exe["peak_tree_rss_mib"]) / 1024.0,
                "smape": float(acc.get("global_smape", float("nan"))),
            }
        )
    if not rows:
        raise ValueError(f"No successful benchmark JSON files found in {results_dir}")
    return pd.DataFrame(rows)


def plot_scaling(
    results_dir: str | Path,
    output_path: str | Path,
    *,
    dataset: str | None = None,
    title: str | None = None,
) -> Path:
    df = load_scaling_frame(Path(results_dir), dataset=dataset)
    ds_name = dataset or str(df["dataset"].iloc[0])
    df = df[df["dataset"] == ds_name].copy()
    n_series = int(df["n_series"].iloc[0])
    n_reps = int(df.groupby(["method", "threads"]).size().median())

    agg = (
        df.groupby(["method", "threads"], as_index=False)
        .agg(
            sec_med=("seconds", "median"),
            sec_min=("seconds", "min"),
            sec_max=("seconds", "max"),
            sps_med=("series_per_sec", "median"),
            sps_min=("series_per_sec", "min"),
            sps_max=("series_per_sec", "max"),
            rss_med=("peak_rss_gib", "median"),
            rss_min=("peak_rss_gib", "min"),
            rss_max=("peak_rss_gib", "max"),
        )
        .sort_values(["method", "threads"])
    )

    colors = {"bankai": "#0f766e", "statsforecast": "#dc2626"}
    labels = {"bankai": "bankai-auto-arima (Rust + Rayon)", "statsforecast": "statsforecast (Numba + multiprocessing)"}
    markers = {"bankai": "o", "statsforecast": "s"}

    threads_all = sorted(agg["threads"].unique())
    base_t = threads_all[0]

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160)
    fig.patch.set_facecolor("white")

    # Panel 1: Throughput (series/sec) vs Physical Cores
    ax = axes[0]
    for method in ("bankai", "statsforecast"):
        sub = agg[agg["method"] == method]
        if sub.empty:
            continue
        x = sub["threads"].to_numpy()
        y = sub["sps_med"].to_numpy()
        yerr = np.vstack([y - sub["sps_min"].to_numpy(), sub["sps_max"].to_numpy() - y])
        ax.errorbar(
            x,
            y,
            yerr=yerr,
            label=labels[method],
            color=colors[method],
            marker=markers[method],
            linewidth=2.2,
            markersize=6.5,
            capsize=3.5,
        )
        # Ideal linear scaling dashed guide from base_t
        base_y = float(sub.loc[sub["threads"] == base_t, "sps_med"].iloc[0])
        ideal = base_y * (x / base_t)
        ax.plot(x, ideal, linestyle="--", color=colors[method], alpha=0.35, linewidth=1.2)
    ax.set_title("Throughput (Series / sec)")
    ax.set_xlabel("Physical CPU Cores (SMT off)")
    ax.set_ylabel("Series / sec (median, min–max)")
    ax.set_xticks(threads_all)
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)

    # Panel 2: Wall-Clock Time (log scale) + Speedup ratio
    ax = axes[1]
    for method in ("bankai", "statsforecast"):
        sub = agg[agg["method"] == method]
        if sub.empty:
            continue
        x = sub["threads"].to_numpy()
        y = sub["sec_med"].to_numpy()
        yerr = np.vstack([y - sub["sec_min"].to_numpy(), sub["sec_max"].to_numpy() - y])
        ax.errorbar(
            x,
            y,
            yerr=yerr,
            label=labels[method],
            color=colors[method],
            marker=markers[method],
            linewidth=2.2,
            markersize=6.5,
            capsize=3.5,
        )
    # Annotate speedup at each thread count
    bk = agg[agg["method"] == "bankai"].set_index("threads")
    sf = agg[agg["method"] == "statsforecast"].set_index("threads")
    for t in threads_all:
        if t in bk.index and t in sf.index:
            ratio = float(sf.loc[t, "sec_med"]) / float(bk.loc[t, "sec_med"])
            y_pos = float(bk.loc[t, "sec_med"]) * 1.38
            ax.annotate(
                f"{ratio:.1f}×",
                xy=(t, float(bk.loc[t, "sec_med"])),
                xytext=(t, y_pos),
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color=colors["bankai"],
            )
    ax.set_yscale("log")
    ax.set_title("Wall-Clock Time (lower is better)")
    ax.set_xlabel("Physical CPU Cores (SMT off)")
    ax.set_ylabel("Seconds (log scale, median & min–max)")
    ax.set_xticks(threads_all)

    # Panel 3: Peak Process-Tree RAM (GiB) vs Physical Cores
    ax = axes[2]
    for method in ("bankai", "statsforecast"):
        sub = agg[agg["method"] == method]
        if sub.empty:
            continue
        x = sub["threads"].to_numpy()
        y = sub["rss_med"].to_numpy()
        yerr = np.vstack([y - sub["rss_min"].to_numpy(), sub["rss_max"].to_numpy() - y])
        ax.errorbar(
            x,
            y,
            yerr=yerr,
            label=labels[method],
            color=colors[method],
            marker=markers[method],
            linewidth=2.2,
            markersize=6.5,
            capsize=3.5,
        )
    ax.set_title("Peak Process-Tree RAM (lower is better)")
    ax.set_xlabel("Physical CPU Cores (SMT off)")
    ax.set_ylabel("Peak Tree RSS (GiB)")
    ax.set_xticks(threads_all)

    sup = title or f"Core Scaling: {ds_name} ({n_series:,} series, {n_reps} repeats/core) — AWS c7a.8xlarge (AMD EPYC)"
    fig.suptitle(sup, fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot core-scaling benchmark results.")
    parser.add_argument("results_dir", help="Directory with benchmark JSON artifacts.")
    parser.add_argument("--output", required=True, help="Output PNG path.")
    parser.add_argument("--dataset", default=None, help="Filter to a single dataset profile.")
    parser.add_argument("--title", default=None, help="Optional chart title.")
    args = parser.parse_args(argv)
    out = plot_scaling(args.results_dir, args.output, dataset=args.dataset, title=args.title)
    print(f"Scaling chart written to {out}")


if __name__ == "__main__":
    main()
