"""Automated zero-manual-number LaTeX table and PDF figure exporter (`make replicate-paper`).

Reads raw JSON/CSV artifacts from `verification/` and exports publication-ready
booktabs `.tex` fragments and vector `.pdf` figures with:
- strict two-regime speedup separation (exact vs exact, approx vs sf_exact)
- sub-second run flagging (`*` for median < 1.0 s per PREREGISTRATION.md)
- physical PSS + cgroup memory reporting
- AWS on-demand cost conversion (USD per 1,000 series)
- strict bankai-auto-arima version lock verification
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import INSTANCES, atomic_json

SUB_SECOND_THRESHOLD = 1.0
TEX_TIMES = r"$\times$"
TEX_PCT = r"\%"


def _tex_escape(text: str) -> str:
    return (
        str(text)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def usd_per_1k_series(seconds: float, n_series: int, instance: str = "c7a.8xlarge") -> float:
    """Convert wall-clock seconds on an AWS instance into USD per 1,000 series."""
    if n_series <= 0 or not np.isfinite(seconds):
        return float("nan")
    hour_usd = float(INSTANCES[instance]["hour_usd"])
    return (float(seconds) / 3600.0) * hour_usd * (1000.0 / float(n_series))


def _load_trials_recursive(root: Path) -> list[dict[str, Any]]:
    if not root.exists():
        return []
    trials: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*.json")):
        if path.name.startswith("manifest") or path.name.endswith("_summary.json"):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and "method" in data and "dataset" in data:
            data["_file"] = str(path)
            trials.append(data)
    return trials


def verify_campaign_version_lock(
    campaign_dir: str | Path,
    *,
    expected_version: str = "1.0.0",
    min_timestamp_utc: str = "2026-12-22T00:00:00+00:00",
) -> dict[str, Any]:
    """Verify every bankai trial JSON in campaign_dir runs the single frozen release."""
    root = Path(campaign_dir)
    trials = _load_trials_recursive(root)
    versions: set[str] = set()
    mismatches: list[str] = []
    pre_prereg: list[str] = []
    min_dt = datetime.fromisoformat(min_timestamp_utc)
    for t in trials:
        ver = (
            t.get("provenance", {}).get("packages", {}).get("bankai-auto-arima")
            or t.get("software", {}).get("bankai_auto_arima")
        )
        if ver is not None:
            versions.add(str(ver))
            if str(ver) != expected_version:
                mismatches.append(f"{t['_file']} (bankai={ver})")
        ts = t.get("timestamp_utc")
        if ts:
            try:
                dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
                if dt < min_dt:
                    pre_prereg.append(f"{t['_file']} ({ts})")
            except ValueError:
                pass
    return {
        "campaign_dir": str(root),
        "n_trials": len(trials),
        "expected_version": expected_version,
        "versions_found": sorted(versions),
        "mismatches": mismatches,
        "pre_preregistration_files": pre_prereg,
        "all_locked": len(mismatches) == 0 and len(pre_prereg) == 0 and (len(trials) == 0 or expected_version in versions),
    }


def _trials_to_frame(trials: list[dict[str, Any]], *, instance: str = "c7a.8xlarge") -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for t in trials:
        if t.get("status") != "success":
            continue
        exe = t.get("execution", {})
        acc = t.get("accuracy", {})
        meta = t.get("dataset_meta", {})
        sec = float(exe.get("forecast_seconds", float("nan")))
        n_ser = int(meta.get("n_series", 0))
        pss = exe.get("pss_peak_mib")
        if pss is None:
            pss = exe.get("memory", {}).get("pss_peak_mib")
        if pss is None:
            pss = exe.get("peak_tree_pss_mib")
        rss = exe.get("peak_tree_rss_mib")
        cg = exe.get("cgroup_memory_peak_mib")
        if cg is None:
            cg = exe.get("memory", {}).get("cgroup_memory_peak_mib")
        msis80 = acc.get("msis_80") if acc.get("msis_80") is not None else acc.get("mean_msis_80")
        msis95 = acc.get("msis_95") if acc.get("msis_95") is not None else acc.get("mean_msis_95")
        rows.append(
            {
                "dataset": t["dataset"],
                "method": t["method"],
                "threads": int(t.get("threads", 1)),
                "repeat": int(t.get("repeat", 1)),
                "n_series": n_ser,
                "seconds": sec,
                "series_per_sec": float(exe.get("throughput_series_per_sec", float("nan"))),
                "pss_mib": float(pss) if pss is not None else float("nan"),
                "rss_mib": float(rss) if rss is not None else float("nan"),
                "cgroup_mib": float(cg) if cg is not None else float("nan"),
                "usd_per_1k": usd_per_1k_series(sec, n_ser, instance) if instance in INSTANCES else float("nan"),
                "mase": float(acc.get("mean_mase", float("nan"))) if acc.get("mean_mase") is not None else float("nan"),
                "smape": float(acc.get("global_smape", float("nan"))) if acc.get("global_smape") is not None else float("nan"),
                "msis_80": float(msis80) if msis80 is not None else float("nan"),
                "msis_95": float(msis95) if msis95 is not None else float("nan"),
                "cov_80": float(acc.get("coverage_80", float("nan"))) if acc.get("coverage_80") is not None else float("nan"),
                "cov_95": float(acc.get("coverage_95", float("nan"))) if acc.get("coverage_95") is not None else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def _fmt_num(val: float, spec: str = ".2f", suffix: str = "") -> str:
    if val is None or not np.isfinite(val):
        return "--"
    return f"{val:{spec}}{suffix}"


def _write_main_speed_memory_tex(df: pd.DataFrame, out_path: Path) -> None:
    lines = [
        "% Auto-generated by bankai-arima-paper-export. Do not edit manually.",
        "\\begin{tabular}{l r r r r r r r r r}",
        "\\toprule",
        "Dataset & $N$ & \\texttt{bankai\\_exact} (s) & \\texttt{sf\\_exact} (s) & \\texttt{r\\_exact} (s) & "
        "Speedup (vs SF) & Speedup (vs R) & \\texttt{bankai\\_approx} vs SF & PSS bk/sf/R (MiB) & USD/1k (bk/sf) \\\\",
        "\\midrule",
    ]
    for dataset, grp in df.groupby("dataset", sort=True):
        # Use max available thread count per dataset for headline table
        max_t = int(grp["threads"].max())
        sub = grp[grp["threads"] == max_t]
        n_ser = int(sub["n_series"].iloc[0])

        def _med(method: str, col: str) -> float:
            m = sub[sub["method"] == method][col].dropna()
            return float(m.median()) if not m.empty else float("nan")

        t_bk = _med("bankai_exact", "seconds")
        t_bka = _med("bankai_approx", "seconds")
        t_sf = _med("sf_exact", "seconds")
        t_r = _med("r_exact", "seconds")
        subsec_mark = "$^*$" if (np.isfinite(t_bk) and t_bk < SUB_SECOND_THRESHOLD) else ""

        sp_sf = (t_sf / t_bk) if (np.isfinite(t_sf) and np.isfinite(t_bk) and t_bk > 0) else float("nan")
        sp_r = (t_r / t_bk) if (np.isfinite(t_r) and np.isfinite(t_bk) and t_bk > 0) else float("nan")
        sp_comb = (t_sf / t_bka) if (np.isfinite(t_sf) and np.isfinite(t_bka) and t_bka > 0) else float("nan")

        pss_bk = _med("bankai_exact", "pss_mib")
        pss_sf = _med("sf_exact", "pss_mib")
        pss_r = _med("r_exact", "pss_mib")
        if not np.isfinite(pss_bk):
            pss_bk, pss_sf, pss_r = _med("bankai_exact", "rss_mib"), _med("sf_exact", "rss_mib"), _med("r_exact", "rss_mib")

        usd_bk = _med("bankai_exact", "usd_per_1k")
        usd_sf = _med("sf_exact", "usd_per_1k")

        lines.append(
            f"\\texttt{{{_tex_escape(dataset)}}} & {n_ser:,} & "
            f"{_fmt_num(t_bk, '.2f')}{subsec_mark} & {_fmt_num(t_sf, '.2f')} & {_fmt_num(t_r, '.2f')} & "
            f"{_fmt_num(sp_sf, '.2f', TEX_TIMES)} & {_fmt_num(sp_r, '.2f', TEX_TIMES)} & "
            f"{_fmt_num(sp_comb, '.2f', TEX_TIMES)} & "
            f"{_fmt_num(pss_bk, '.0f')}/{_fmt_num(pss_sf, '.0f')}/{_fmt_num(pss_r, '.0f')} & "
            f"{_fmt_num(usd_bk, '.4f')}/{_fmt_num(usd_sf, '.4f')} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _write_accuracy_tex(df: pd.DataFrame, out_path: Path) -> None:
    lines = [
        "% Auto-generated by bankai-arima-paper-export. Do not edit manually.",
        "\\begin{tabular}{l l r r r r r}",
        "\\toprule",
        "Dataset & Method & MASE & sMAPE (\\%) & MSIS 80\\% & MSIS 95\\% & Cov 95\\% \\\\",
        "\\midrule",
    ]
    for (dataset, method), grp in df.groupby(["dataset", "method"], sort=True):
        lines.append(
            f"\\texttt{{{_tex_escape(dataset)}}} & \\texttt{{{_tex_escape(method)}}} & "
            f"{_fmt_num(float(grp['mase'].median()), '.4f')} & "
            f"{_fmt_num(float(grp['smape'].median()), '.2f')} & "
            f"{_fmt_num(float(grp['msis_80'].median()), '.3f')} & "
            f"{_fmt_num(float(grp['msis_95'].median()), '.3f')} & "
            f"{_fmt_num(100.0 * float(grp['cov_95'].median()), '.1f', TEX_PCT)} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _write_edge_cases_tex(edge_csv: Path, out_path: Path) -> None:
    df = pd.read_csv(edge_csv)
    lines = [
        "% Auto-generated by bankai-arima-paper-export. Do not edit manually.",
        "\\begin{tabular}{l l r r r r r r}",
        "\\toprule",
        "Category & Method & Cases & OK & Exc. & NaN/Inf & Expl. & OK Rate \\\\",
        "\\midrule",
    ]
    for _, r in df.iterrows():
        cat = "\\textbf{OVERALL}" if r["category"] == "OVERALL" else f"\\texttt{{{_tex_escape(r['category'])}}}"
        lines.append(
            f"{cat} & \\texttt{{{_tex_escape(r['method'])}}} & {int(r['n_cases'])} & {int(r['ok'])} & "
            f"{int(r['exception'])} & {int(r['nan_or_inf'])} & {int(r['explosion'])} & {100.0 * float(r['ok_rate']):.1f}\\% \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _write_arm64_comparison_tex(
    arm_apple: pd.DataFrame,
    arm_graviton: pd.DataFrame,
    x86_amd: pd.DataFrame,
    out_path: Path,
) -> None:
    lines = [
        "% Auto-generated by bankai-arima-paper-export. Do not edit manually.",
        "\\begin{tabular}{l l r r r r}",
        "\\toprule",
        "Host / Arch & Dataset & \\texttt{bankai\\_exact} (s) & \\texttt{sf\\_exact} (s) & \\texttt{r\\_exact} (s) & Speedup (vs SF / vs R) \\\\",
        "\\midrule",
    ]
    for host_label, frame in (
        ("AMD EPYC c7a (x86\\_64)", x86_amd),
        ("Apple Silicon M1 (ARM64, 8c)", arm_apple),
        ("AWS Graviton c7g (ARM64)", arm_graviton),
    ):
        if frame.empty:
            continue
        for dataset, grp in frame.groupby("dataset", sort=True):
            max_t = int(grp["threads"].max())
            sub = grp[grp["threads"] == max_t]
            t_bk = float(sub[sub["method"] == "bankai_exact"]["seconds"].median()) if not sub[sub["method"] == "bankai_exact"].empty else float("nan")
            t_sf = float(sub[sub["method"] == "sf_exact"]["seconds"].median()) if not sub[sub["method"] == "sf_exact"].empty else float("nan")
            t_r = float(sub[sub["method"] == "r_exact"]["seconds"].median()) if not sub[sub["method"] == "r_exact"].empty else float("nan")
            sp_sf = (t_sf / t_bk) if (np.isfinite(t_sf) and np.isfinite(t_bk) and t_bk > 0) else float("nan")
            sp_r = (t_r / t_bk) if (np.isfinite(t_r) and np.isfinite(t_bk) and t_bk > 0) else float("nan")
            lines.append(
                f"{host_label} & \\texttt{{{_tex_escape(dataset)}}} & "
                f"{_fmt_num(t_bk, '.2f')} & {_fmt_num(t_sf, '.2f')} & {_fmt_num(t_r, '.2f')} & "
                f"{_fmt_num(sp_sf, '.2f', TEX_TIMES)} / {_fmt_num(sp_r, '.2f', TEX_TIMES)} \\\\"
            )
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _plot_scaling_pdf(scaling_df: pd.DataFrame, out_pdf: Path) -> None:
    if scaling_df.empty:
        return
    ds = str(scaling_df["dataset"].iloc[0])
    sub = scaling_df[scaling_df["dataset"] == ds]
    agg = (
        sub.groupby(["method", "threads"], as_index=False)
        .agg(sec=("seconds", "median"), sps=("series_per_sec", "median"), pss=("pss_mib", "median"))
        .sort_values(["method", "threads"])
    )
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), dpi=160)
    styles = {
        "bankai_exact": ("#0f766e", "o", "bankai (exact)"),
        "bankai_approx": ("#14b8a6", "^", "bankai (approx)"),
        "sf_exact": ("#dc2626", "s", "statsforecast (exact)"),
        "r_exact": ("#2563eb", "D", "R forecast (exact)"),
    }
    for method, (color, marker, label) in styles.items():
        m = agg[agg["method"] == method]
        if m.empty:
            continue
        axes[0].plot(m["threads"], m["sps"], marker=marker, color=color, linewidth=2, label=label)
        axes[1].plot(m["threads"], m["sec"], marker=marker, color=color, linewidth=2, label=label)
        if m["pss"].notna().any():
            axes[2].plot(m["threads"], m["pss"], marker=marker, color=color, linewidth=2, label=label)
    axes[0].set_title(f"Throughput ({ds})")
    axes[0].set_xlabel("Physical Cores")
    axes[0].set_ylabel("Series / sec")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Wall-Clock Time (log)")
    axes[1].set_xlabel("Physical Cores")
    axes[1].set_ylabel("Seconds")
    axes[1].set_yscale("log")
    axes[1].grid(True, alpha=0.25)

    axes[2].set_title("Physical Memory (PSS)")
    axes[2].set_xlabel("Physical Cores")
    axes[2].set_ylabel("Peak Tree PSS (MiB)")
    axes[2].set_yscale("log")
    axes[2].grid(True, alpha=0.25)

    fig.tight_layout()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_paper_artifacts(
    *,
    verification_dir: str | Path = "verification",
    output_dir: str | Path = "paper_artifacts",
    expected_version: str = "1.0.0",
) -> dict[str, Any]:
    ver = Path(verification_dir)
    out = Path(output_dir)
    tables_dir = out / "tables"
    figures_dir = out / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    camp = ver / "campaign-v100"
    version_lock = verify_campaign_version_lock(camp, expected_version=expected_version)

    amd_df = _trials_to_frame(_load_trials_recursive(camp / "amd32"), instance="c7a.8xlarge")
    arm_apple_df = _trials_to_frame(_load_trials_recursive(camp / "arm64_apple"), instance="c7g.8xlarge")
    arm_grav_df = _trials_to_frame(_load_trials_recursive(camp / "arm64_graviton"), instance="c7g.8xlarge")
    scaling_df = _trials_to_frame(_load_trials_recursive(camp / "scaling_amd32"), instance="c7a.8xlarge")
    if scaling_df.empty:
        scaling_df = _trials_to_frame(_load_trials_recursive(ver / "ablation-etapa3-amd32"), instance="c7a.8xlarge")

    generated: list[Path] = []
    primary_df = amd_df if not amd_df.empty else arm_apple_df
    if not primary_df.empty:
        p1 = tables_dir / "tab_main_speed_memory.tex"
        _write_main_speed_memory_tex(primary_df, p1)
        generated.append(p1)

        p2 = tables_dir / "tab_accuracy_equivalence.tex"
        _write_accuracy_tex(primary_df, p2)
        generated.append(p2)

    edge_csv = camp / "edge_cases" / "edge_cases_summary.csv"
    if edge_csv.exists():
        p3 = tables_dir / "tab_edge_cases.tex"
        _write_edge_cases_tex(edge_csv, p3)
        generated.append(p3)

    if not arm_apple_df.empty or not arm_grav_df.empty:
        p4 = tables_dir / "tab_arm64_generalization.tex"
        _write_arm64_comparison_tex(arm_apple_df, arm_grav_df, amd_df, p4)
        generated.append(p4)

    if not scaling_df.empty:
        f1 = figures_dir / "fig_scaling_amd32.pdf"
        _plot_scaling_pdf(scaling_df, f1)
        generated.append(f1)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "verification_dir": str(ver),
        "output_dir": str(out),
        "version_lock": version_lock,
        "artifacts": {str(p.relative_to(out)): _sha256(p) for p in generated},
    }
    atomic_json(out / "manifest_replicate_paper.json", manifest)
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export paper LaTeX tables and PDF figures from raw campaign artifacts.")
    parser.add_argument("--verification-dir", default="verification")
    parser.add_argument("--output-dir", default="paper_artifacts")
    parser.add_argument("--expected-version", default="1.0.0")
    args = parser.parse_args(argv)
    manifest = export_paper_artifacts(
        verification_dir=args.verification_dir,
        output_dir=args.output_dir,
        expected_version=args.expected_version,
    )
    print(f"Exported {len(manifest['artifacts'])} paper artifacts to {args.output_dir}")
    print(f"Version lock ({args.expected_version}): all_locked={manifest['version_lock']['all_locked']} (trials={manifest['version_lock']['n_trials']})")


if __name__ == "__main__":
    main()
