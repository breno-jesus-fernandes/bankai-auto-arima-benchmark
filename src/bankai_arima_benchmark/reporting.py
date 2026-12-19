"""Aggregate trial JSON artifacts into Markdown tables, CSV summaries, and worst-series diagnostics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
from typing import Any

import numpy as np
import pandas as pd

from .config import atomic_json
from .engines import get_engine_profile, matched_profile
from .inference import mcb, mcs_cross_sectional, tost_paired_mean, tost_wilcoxon
from .metrics import SMAPE_SOURCES, assert_equivalence_metric_allowed, equivalence_metrics

# Provisional equivalence margin on per-series MASE differences. The binding
# value is fixed in PREREGISTRATION.md before the definitive campaign.
DEFAULT_TOST_MARGIN_MASE = 0.05
SUB_SECOND_THRESHOLD = 1.0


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


def _matched(method: str, engine: str) -> str | None:
    try:
        return matched_profile(method, engine)
    except ValueError:
        return None


def same_mode_pairs(methods: list[str]) -> list[tuple[str, str]]:
    """(candidate, reference) pairs under equal approximation mode: bankai vs sf, bankai vs R, sf vs R."""
    pairs: list[tuple[str, str]] = []
    present = set(methods)
    for cand_engine, ref_engine in (("bankai", "statsforecast"), ("bankai", "r"), ("statsforecast", "r")):
        for method in methods:
            try:
                if get_engine_profile(method).engine != cand_engine:
                    continue
            except ValueError:
                continue
            ref = _matched(method, ref_engine)
            if ref in present and ref != method and (method, ref) not in pairs:
                pairs.append((method, ref))
    return pairs


def panel_inference(
    frames: dict[str, pd.DataFrame],
    source: str,
    *,
    tost_margin: float = DEFAULT_TOST_MARGIN_MASE,
    alpha: float = 0.05,
    mcs_alpha: float = 0.10,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """TOST, MCB and cross-sectional MCS for one (dataset, threads) cell.

    ``frames`` maps each method to its per-series metrics. Only series with a
    finite MASE under every method enter the comparison.
    """
    methods = list(frames)
    merged: pd.DataFrame | None = None
    for method, frame in frames.items():
        cols = [c for c in ("mase", "smape", "rmsse", "msis_80", "msis_95") if c in frame.columns]
        part = frame[["unique_id", *cols]].rename(columns={c: f"{c}__{method}" for c in cols})
        merged = part if merged is None else merged.merge(part, on="unique_id", how="inner")
    assert merged is not None
    mase_cols = [f"mase__{m}" for m in methods]
    complete = merged[np.isfinite(merged[mase_cols].to_numpy(dtype=np.float64)).all(axis=1)]
    out: dict[str, Any] = {
        "methods": methods,
        "n_series_common": int(len(complete)),
        "n_series_dropped": int(len(merged) - len(complete)),
        "primary_metric": "mase",
        "tost_margin": tost_margin,
        "tost_margin_status": "provisional until PREREGISTRATION.md (PLAN.md, Etapa 3.3)",
        "alpha": alpha,
    }
    if len(methods) < 2 or len(complete) < 6:
        out["skipped"] = "needs at least 2 methods and 6 common series"
        return out

    losses = complete[mase_cols].to_numpy(dtype=np.float64)
    out["mcb"] = mcb(losses, methods, alpha=alpha)
    out["mcb_ranks"] = out["mcb"]["mcb_ranks"]
    out["mcs"] = mcs_cross_sectional(losses, methods, alpha=mcs_alpha, n_boot=n_boot, seed=seed)
    msis_cols = [f"msis_95__{m}" for m in methods]
    if all(c in complete.columns for c in msis_cols):
        msis_losses = complete[msis_cols].to_numpy(dtype=np.float64)
        if np.isfinite(msis_losses).all(axis=1).sum() >= 6:
            out["mcb_msis_95"] = mcb(msis_losses, methods, alpha=alpha)

    tests = []
    for candidate, reference in same_mode_pairs(methods):
        for metric in equivalence_metrics(source):
            ca, cb = f"{metric}__{candidate}", f"{metric}__{reference}"
            if ca not in complete.columns or cb not in complete.columns:
                continue
            assert_equivalence_metric_allowed(metric, source)
            delta = (complete[ca] - complete[cb]).to_numpy(dtype=np.float64)
            delta = delta[np.isfinite(delta)]
            if len(delta) < 6:
                continue
            # The margin is defined on MASE; other metrics are reported descriptively only.
            entry: dict[str, Any] = {
                "candidate": candidate,
                "reference": reference,
                "metric": metric,
                "n": int(len(delta)),
                "mean_delta": float(np.mean(delta)),
                "median_delta": float(np.median(delta)),
                "wins": int((delta < -1e-9).sum()),
                "losses": int((delta > 1e-9).sum()),
                "ties": int((np.abs(delta) <= 1e-9).sum()),
            }
            if metric == "mase":
                wil = tost_wilcoxon(delta, tost_margin, alpha=alpha)
                par = tost_paired_mean(delta, tost_margin, alpha=alpha)
                entry.update(
                    tost_wilcoxon_p=wil["p_value"],
                    tost_wilcoxon_equivalent=wil["equivalent"],
                    hodges_lehmann=wil["hodges_lehmann"],
                    hodges_lehmann_ci=[wil["ci_low"], wil["ci_high"]],
                    tost_mean_p=par["p_value"],
                    tost_mean_equivalent=par["equivalent"],
                    mean_ci=[par["ci_low"], par["ci_high"]],
                    tost_trimmed=par["trimmed"],
                    tail=par["tail"],
                )
            tests.append(entry)
    out["tost"] = tests
    mase_tests = [t for t in tests if t["metric"] == "mase"]
    out["tost_wilcoxon_p"] = {f"{t['candidate']}_vs_{t['reference']}": t["tost_wilcoxon_p"] for t in mase_tests}
    return out


def _fmt(val: Any, spec: str = ".2f", suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val):
        return "—"
    return f"{val:{spec}}{suffix}"


def aggregate(
    results_dir: str | Path,
    output_dir: str | Path,
    *,
    tost_margin: float = DEFAULT_TOST_MARGIN_MASE,
    alpha: float = 0.05,
    mcs_alpha: float = 0.10,
    n_boot: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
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
        engine = items[0].get("engine", {})

        def ex(key: str) -> float | None:
            return _median([x["execution"].get(key) for x in items])

        def ac(key: str) -> float | None:
            return _median([x["accuracy"].get(key) for x in items])

        def tm(key: str) -> float | None:
            return _median([(x["execution"].get("timing") or {}).get(key) for x in items])

        rows.append(
            {
                "dataset": dataset,
                "source": items[0]["profile"].get("source"),
                "n_series": n_series,
                "horizon": horizon,
                "threads": threads,
                "method": method,
                "engine": engine.get("engine", method),
                "mode": engine.get("mode"),
                "nmodels": engine.get("nmodels"),
                "repeats": len(items),
                "time_s": ex("forecast_seconds"),
                "prep_s": tm("prep_seconds"),
                "fit_predict_s": tm("engine_seconds"),
                "post_s": tm("post_seconds"),
                "warmup_s": ex("warmup_seconds"),
                "throughput_sps": ex("throughput_series_per_sec"),
                "pss_peak_mib": ex("pss_peak_mib"),
                "cgroup_memory_peak_mib": ex("cgroup_memory_peak_mib"),
                "peak_rss_mib": ex("peak_tree_rss_mib"),
                "delta_rss_mib": ex("delta_peak_tree_rss_mib"),
                "mean_mase": _median([x["accuracy"]["series_mase"].get("mean") for x in items]),
                "p50_mase": _median([x["accuracy"]["series_mase"].get("p50") for x in items]),
                "msis_80": ac("msis_80"),
                "msis_95": ac("msis_95"),
                "coverage_80": ac("coverage_80"),
                "coverage_95": ac("coverage_95"),
                "scaled_width_80": ac("scaled_width_80"),
                "scaled_width_95": ac("scaled_width_95"),
                "owa": ac("owa"),
                "mean_rmsse": ac("mean_rmsse"),
                "global_smape": ac("global_smape"),
                "global_wape": ac("global_wape"),
                "global_bias_pct": ac("global_bias_pct"),
                "global_vn1_score": ac("global_vn1_score"),
                "mean_smape": _median([x["accuracy"]["series_smape"].get("mean") for x in items]),
                "p50_smape": _median([x["accuracy"]["series_smape"].get("p50") for x in items]),
                "p95_smape": _median([x["accuracy"]["series_smape"].get("p95") for x in items]),
                "p99_smape": _median([x["accuracy"]["series_smape"].get("p99") for x in items]),
                "n_nan_series": max(int(x["accuracy"].get("n_nan_series", 0)) for x in items),
                "n_extreme_series": max(int(x["accuracy"].get("n_extreme_series", 0)) for x in items),
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        times = {
            (r["dataset"], r["threads"], r["method"]): r["time_s"]
            for _, r in df.iterrows()
            if pd.notna(r["time_s"]) and r["time_s"] > 0
        }
        pss = {
            (r["dataset"], r["threads"], r["method"]): r["pss_peak_mib"]
            for _, r in df.iterrows()
            if pd.notna(r["pss_peak_mib"]) and r["pss_peak_mib"] > 0
        }

        def ratio(table: dict, r: pd.Series, engine: str, invert: bool = False) -> float | None:
            ref = _matched(r["method"], engine)
            own = table.get((r["dataset"], r["threads"], r["method"]))
            base = table.get((r["dataset"], r["threads"], ref)) if ref else None
            if own is None or base is None or ref == r["method"]:
                return None
            return own / base if invert else base / own

        # Speedups and memory ratios are always against the SAME approximation mode.
        df["speedup_vs_sf"] = [ratio(times, r, "statsforecast") for _, r in df.iterrows()]
        df["speedup_vs_r"] = [ratio(times, r, "r") for _, r in df.iterrows()]
        # Ratios involving a run shorter than 1 s are dominated by fixed overheads and
        # timer noise; they are flagged and must stay out of published speedup ranges.
        def sub_second(r: pd.Series) -> bool:
            involved = [times.get((r["dataset"], r["threads"], r["method"]))]
            for engine in ("statsforecast", "r"):
                ref = _matched(r["method"], engine)
                if ref and ref != r["method"]:
                    involved.append(times.get((r["dataset"], r["threads"], ref)))
            return any(t is not None and t < SUB_SECOND_THRESHOLD for t in involved)

        df["speedup_sub_second"] = [sub_second(r) for _, r in df.iterrows()]
        df["pss_saving_vs_sf"] = [ratio(pss, r, "statsforecast") for _, r in df.iterrows()]
        df["pss_saving_vs_r"] = [ratio(pss, r, "r") for _, r in df.iterrows()]
        df.to_csv(out / "summary.csv", index=False)

    md_lines = ["# Benchmark Summary (`bankai-auto-arima` vs `statsforecast` vs R `forecast`)", ""]
    if df.empty:
        md_lines.append("_No successful trials found._")
    else:
        md_lines += [
            "Speedups and memory ratios compare profiles with the **same approximation mode**. "
            "`Time` is end-to-end (conversion + fit/forecast + assembly); `Fit` is the pure engine time. "
            "`PSS` is the physical memory of the whole process tree. "
            "Speedups marked with `*` involve a run shorter than 1 s and are excluded from speedup ranges.",
            "",
            "## Time and physical memory",
            "",
            "| Dataset | Series | Threads | Method | Time (s) | Fit (s) | Series/s | vs sf | vs R | PSS (MiB) | "
            "cgroup peak (MiB) | RSS sum (MiB) | PSS saving vs sf |",
            "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for _, r in df.iterrows():
            md_lines.append(
                "| "
                + " | ".join(
                    [
                        str(r["dataset"]),
                        str(int(r["n_series"])),
                        str(int(r["threads"])),
                        f"`{r['method']}`",
                        _fmt(r["time_s"], ".3f"),
                        _fmt(r["fit_predict_s"], ".3f"),
                        _fmt(r["throughput_sps"], ".1f"),
                        _fmt(r["speedup_vs_sf"], ".2f", "x*" if r["speedup_sub_second"] else "x"),
                        _fmt(r["speedup_vs_r"], ".2f", "x*" if r["speedup_sub_second"] else "x"),
                        _fmt(r["pss_peak_mib"], ".1f"),
                        _fmt(r["cgroup_memory_peak_mib"], ".1f"),
                        _fmt(r["peak_rss_mib"], ".1f"),
                        _fmt(r["pss_saving_vs_sf"], ".2f", "x"),
                    ]
                )
                + " |"
            )
        md_lines += [
            "",
            "## Accuracy and intervals (primary metric: MASE)",
            "",
            "| Dataset | Method | MASE | p50 MASE | MSIS 80 | MSIS 95 | Cov. 80 | Cov. 95 | Native metric | NaN | Extreme |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
        ]
        for _, r in df.iterrows():
            source = r["source"]
            if source in SMAPE_SOURCES:
                native = f"sMAPE {_fmt(r['mean_smape'])}% · OWA {_fmt(r['owa'], '.3f')}"
            elif source == "m5":
                native = f"WAPE {_fmt(r['global_wape'])}% · RMSSE {_fmt(r['mean_rmsse'], '.3f')}"
            elif source == "vn1":
                native = f"VN1 Score {_fmt(r['global_vn1_score'])}"
            else:
                native = f"sMAPE {_fmt(r['global_smape'])}%"
            md_lines.append(
                "| "
                + " | ".join(
                    [
                        str(r["dataset"]),
                        f"`{r['method']}`",
                        _fmt(r["mean_mase"], ".4f"),
                        _fmt(r["p50_mase"], ".4f"),
                        _fmt(r["msis_80"], ".3f"),
                        _fmt(r["msis_95"], ".3f"),
                        _fmt(None if pd.isna(r["coverage_80"]) else 100 * r["coverage_80"], ".1f", "%"),
                        _fmt(None if pd.isna(r["coverage_95"]) else 100 * r["coverage_95"], ".1f", "%"),
                        native,
                        str(int(r["n_nan_series"])),
                        str(int(r["n_extreme_series"])),
                    ]
                )
                + " |"
            )

    # Panel inference from per-series CSVs (first repeat of each method).
    by_cell: dict[tuple[str, int], dict[str, Path]] = {}
    sources: dict[str, str] = {}
    for trial in sorted(trials, key=lambda t: int(t.get("repeat", 1))):
        if trial.get("status") != "success" or not trial.get("series_metrics_file"):
            continue
        csv_path = Path(trial["series_metrics_file"])
        if not csv_path.exists():
            alt = Path(trial["_file"]).with_suffix(".series.csv")
            csv_path = alt if alt.exists() else csv_path
        if csv_path.exists():
            by_cell.setdefault((trial["dataset"], int(trial["threads"])), {}).setdefault(trial["method"], csv_path)
            sources[trial["dataset"]] = trial.get("profile", {}).get("source", "")

    cells = []
    worst_frames = []
    for (dataset, threads), paths in sorted(by_cell.items()):
        if len(paths) < 2:
            continue
        frames = {method: pd.read_csv(path) for method, path in sorted(paths.items())}
        cell = panel_inference(
            frames,
            sources.get(dataset, ""),
            tost_margin=tost_margin,
            alpha=alpha,
            mcs_alpha=mcs_alpha,
            n_boot=n_boot,
            seed=seed,
        )
        cell.update(dataset=dataset, threads=threads)
        cells.append(cell)
        for candidate, reference in same_mode_pairs(list(frames)):
            merged = frames[candidate].merge(frames[reference], on="unique_id", suffixes=("_cand", "_ref"))
            merged["mase_diff"] = merged["mase_cand"] - merged["mase_ref"]
            merged.insert(0, "reference", reference)
            merged.insert(0, "candidate", candidate)
            merged.insert(0, "threads", threads)
            merged.insert(0, "dataset", dataset)
            worst_frames.append(merged.sort_values("mase_diff", ascending=False).head(50))

    if cells:
        atomic_json(out / "inference.json", {"cells": cells})
        md_lines += ["", "## Panel inference on per-series MASE", ""]
        for cell in cells:
            md_lines.append(f"### {cell['dataset']} (threads={cell['threads']}, N={cell['n_series_common']})")
            md_lines.append("")
            if "skipped" in cell:
                md_lines += [f"_Skipped: {cell['skipped']}._", ""]
                continue
            m = cell["mcb"]
            md_lines += [
                f"**MCB** (Friedman/Nemenyi, alpha={m['alpha']}, CD={m['critical_distance']:.4f}, "
                f"Friedman p={_fmt(m['friedman_p_value'], '.3g')}): best = `{m['best']}`; "
                f"not significantly worse: {', '.join(f'`{x}`' for x in m['not_worse_than_best'])}.",
                "",
                "| Method | Mean rank | Interval | MCS p-value | In MCS |",
                "| --- | ---: | --- | ---: | :---: |",
            ]
            s_ = cell["mcs"]
            for name in sorted(m["mcb_ranks"], key=m["mcb_ranks"].get):
                lo, hi = m["intervals"][name]
                md_lines.append(
                    f"| `{name}` | {m['mcb_ranks'][name]:.3f} | [{lo:.3f}, {hi:.3f}] | "
                    f"{s_['mcs_p_values'][name]:.3f} | {'yes' if name in s_['included'] else 'no'} |"
                )
            md_lines += [
                "",
                f"MCS: {s_['resampling']} resampling (block length {s_['block_length']}), B={s_['n_boot']}, "
                f"alpha={s_['alpha']}, backend `{s_['backend']}`.",
                "",
            ]
            mase_tests = [t for t in cell["tost"] if t["metric"] == "mase"]
            if mase_tests:
                md_lines += [
                    f"**TOST** on paired ΔMASE (candidate − reference), margin ±{cell['tost_margin']} "
                    f"({cell['tost_margin_status']}):",
                    "",
                    "| Candidate | Reference | Hodges–Lehmann | 90% CI | Wilcoxon TOST p | Mean Δ | Mean TOST p | "
                    "Tail share of mean | W/L/T |",
                    "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |",
                ]
                for t in mase_tests:
                    tail = t["tail"]
                    share = tail["mean_contribution_tail"] / t["mean_delta"] if t["mean_delta"] else float("nan")
                    md_lines.append(
                        f"| `{t['candidate']}` | `{t['reference']}` | {t['hodges_lehmann']:+.4f} | "
                        f"[{t['hodges_lehmann_ci'][0]:+.4f}, {t['hodges_lehmann_ci'][1]:+.4f}] | "
                        f"{t['tost_wilcoxon_p']:.3g} | {t['mean_delta']:+.4f} | {t['tost_mean_p']:.3g} | "
                        f"{_fmt(100 * share, '.0f', '%')} | {t['wins']}/{t['losses']}/{t['ties']} |"
                    )
                md_lines.append("")

    if worst_frames:
        pd.concat(worst_frames, ignore_index=True).to_csv(out / "worst_series.csv", index=False)

    (out / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return df


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="bankai-arima-report", description="Aggregate AutoARIMA benchmark results.")
    parser.add_argument("results_dir", help="Directory containing trial JSON files.")
    parser.add_argument("--output", default="reports", help="Directory to write summary.md / summary.csv / inference.json.")
    parser.add_argument(
        "--tost-margin",
        type=float,
        default=DEFAULT_TOST_MARGIN_MASE,
        help="Equivalence margin on paired per-series MASE differences (provisional until pre-registration).",
    )
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--mcs-alpha", type=float, default=0.10)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    aggregate(
        args.results_dir,
        args.output,
        tost_margin=args.tost_margin,
        alpha=args.alpha,
        mcs_alpha=args.mcs_alpha,
        n_boot=args.bootstrap,
        seed=args.seed,
    )
    print(f"Report written to {Path(args.output) / 'summary.md'}")


if __name__ == "__main__":
    main()
