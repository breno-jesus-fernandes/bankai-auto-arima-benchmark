"""Etapa 3.2: Local Factorial Ablation & Pareto Frontier (Runtime, Algorithm, Parallel 1->8c, nmodels).

Runs process-isolated trials via `bankai-arima-bench` on full M3 Quarterly (756 series, m=4)
across `bankai`, `statsforecast`, and `R forecast`, and aggregates the decomposition into
`verification/ablation-etapa3-local/ablation_summary.csv` and `summary.md`.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH_BIN = ROOT / ".venv" / "bin" / "bankai-arima-bench"
OUT_DIR = ROOT / "verification" / "ablation-etapa3-local"
CACHE_DIR = Path("/tmp/bankai_fair_bench_data")


def _run_bench(subdir: str, methods: list[str], threads: list[int], nmodels: int = 94) -> Path:
    target = OUT_DIR / subdir
    target.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(BENCH_BIN),
        "--datasets",
        "m3_quarterly",
        "--methods",
        *methods,
        "--threads",
        *[str(t) for t in threads],
        "--repeats",
        "1",
        "--nmodels",
        str(nmodels),
        "--levels",
        "80",
        "95",
        "--no-strict-topology",
        "--cache-dir",
        str(CACHE_DIR),
        "--output-dir",
        str(target),
    ]
    env = os.environ.copy()
    env.setdefault("PYTHONWARNINGS", "ignore")
    env.setdefault("R_LIBS_USER", str(Path.home() / "Library/R/arm64/4.6/library"))
    print(f"[ablation] running {subdir}: methods={methods} threads={threads} nmodels={nmodels}", flush=True)
    subprocess.run(cmd, env=env, check=True)
    return target


def _collect_rows(base: Path) -> list[dict]:
    rows = []
    for jf in sorted(base.rglob("*.json")):
        if jf.name in ("inference.json", "meta.json"):
            continue
        data = json.loads(jf.read_text())
        if "execution" not in data or "accuracy" not in data:
            continue
        ex = data["execution"]
        acc = data["accuracy"]
        eng = data.get("engine", {})
        sub = ex.get("sub_stage_diagnostic") or {}
        rows.append(
            {
                "experiment": jf.parent.name,
                "dataset": data.get("dataset", ""),
                "method": data.get("method", ""),
                "threads": data.get("threads", 0),
                "nmodels": eng.get("nmodels", 94),
                "time_s": ex.get("forecast_seconds", float("nan")),
                "fit_s": sub.get("engine_seconds", ex.get("fit_predict_seconds", float("nan"))),
                "rss_mib": ex.get("peak_tree_rss_mib", float("nan")),
                "mase": acc.get("mean_mase", float("nan")),
                "smape": acc.get("global_smape", float("nan")),
                "owa": acc.get("owa", float("nan")),
                "msis_80": acc.get("msis_80", float("nan")),
                "msis_95": acc.get("msis_95", float("nan")),
                "cov_80": acc.get("coverage_80", float("nan")),
                "cov_95": acc.get("coverage_95", float("nan")),
            }
        )
    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if "--aggregate-only" not in sys.argv:
        # 1) Runtime (1 core) + Parallel Scaling (1, 2, 4, 8 cores) under strict algorithmic parity (exact)
        _run_bench("scaling_exact", ["bankai_exact", "sf_exact", "r_exact"], threads=[1, 2, 4, 8], nmodels=94)

        # 2) Algorithm factor (exact vs approx vs auto at 4 threads)
        _run_bench(
            "algorithm_t4",
            ["bankai_approx", "sf_approx", "r_approx", "bankai_auto", "sf_auto", "r_auto"],
            threads=[4],
            nmodels=94,
        )

        # 3) Pareto frontier: nmodels in {10, 20, 40, 60} (94 already in scaling_exact & algorithm_t4)
        for nm in (10, 20, 40, 60):
            _run_bench(
                f"pareto_nm{nm}",
                ["bankai_exact", "bankai_approx", "sf_exact", "sf_approx", "r_exact", "r_approx"],
                threads=[4],
                nmodels=nm,
            )

    rows = _collect_rows(OUT_DIR)
    csv_path = OUT_DIR / "ablation_summary.csv"
    fieldnames = [
        "experiment", "dataset", "method", "threads", "nmodels",
        "time_s", "fit_s", "rss_mib", "mase", "smape", "owa",
        "msis_80", "msis_95", "cov_80", "cov_95",
    ]
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    # Build concise Markdown summary
    md = [
        "# Etapa 3.2 — Factorial Ablation & Pareto Frontier (Local ARM64, M3 Quarterly 756 series)\n",
        "| Experiment | Method | Threads | nmodels | Time (s) | Fit (s) | RSS sum (MiB) | MASE | sMAPE (%) | MSIS 95 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        md.append(
            f"| {r['experiment']} | `{r['method']}` | {r['threads']} | {r['nmodels']} | "
            f"{r['time_s']:.3f} | {r['fit_s']:.3f} | {r['rss_mib']:.1f} | "
            f"{r['mase']:.4f} | {r['smape']:.2f} | {r['msis_95']:.3f} |"
        )
    (OUT_DIR / "summary.md").write_text("\n".join(md) + "\n")
    print(f"[ablation] wrote {csv_path} and {OUT_DIR / 'summary.md'} ({len(rows)} trials)")


if __name__ == "__main__":
    main()
