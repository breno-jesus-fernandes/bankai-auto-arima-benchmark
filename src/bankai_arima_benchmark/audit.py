"""Triple audit of differencing and model selection: R x statsforecast x bankai.

For each series the three engines report the number of regular (``ndiffs``)
and seasonal (``nsdiffs``) differences from their standalone tests and the
order selected by the exact stepwise search (``approximation = False``). R
``forecast`` is the reference: a disagreement between an engine and R on the
differencing orders is a translation divergence, not a modelling choice.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import pandas as pd

from . import rengine
from .config import PROFILES, atomic_json
from .datasets import load_prepared, prepare_dataset
from .parity import sample_series

R_AUDIT_SCRIPT = Path(__file__).resolve().parent / "r" / "audit_worker.R"
ORDER_COLS = ("p", "d", "q", "P", "D", "Q")
ENGINES = ("r", "statsforecast", "bankai")


def _row(ndiffs: Any, nsdiffs: Any, order: tuple[int, ...] | None, constant: Any, aicc: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"ndiffs": ndiffs, "nsdiffs": nsdiffs, "constant": constant, "aicc": aicc}
    for name, value in zip(ORDER_COLS, order if order is not None else (np.nan,) * 6):
        out[name] = value
    return out


def audit_bankai(y: np.ndarray, m: int) -> dict[str, Any]:
    from bankai_auto_arima import AutoARIMA, ndiffs, nsdiffs

    y = np.ascontiguousarray(y, dtype=np.float64)
    nd = _safe(lambda: int(ndiffs(y)))
    ns = _safe(lambda: int(nsdiffs(y, m=m))) if m > 1 else 0
    try:
        model = AutoARIMA(season_length=m, approximation=False)
        model.fit(y)
        fit = model.model_
        p, d, q = (int(v) for v in fit.order)
        sp, sd, sq = (int(v) for v in fit.seasonal_order[:3])
        return _row(nd, ns, (p, d, q, sp, sd, sq), int(bool(fit.has_constant)), float(fit.aicc))
    except Exception:  # noqa: BLE001 - a failure is an audit outcome
        return _row(nd, ns, None, np.nan, np.nan)


def audit_statsforecast(y: np.ndarray, m: int) -> dict[str, Any]:
    import warnings

    import statsforecast.arima as sa

    y = np.ascontiguousarray(y, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nd = _safe(lambda: int(sa.ndiffs(y)))
        ns = _safe(lambda: int(sa.nsdiffs(y, period=m))) if m > 1 else 0
        try:
            fit = sa.auto_arima_f(y.copy(), period=m, approximation=False)
            p, q, sp, sq, _, d, sd = (int(v) for v in fit["arma"])
            constant = int(any(k in ("drift", "intercept") for k in fit["coef"]))
            return _row(nd, ns, (p, d, q, sp, sd, sq), constant, float(fit["aicc"]))
        except Exception:  # noqa: BLE001
            return _row(nd, ns, None, np.nan, np.nan)


def _safe(fn: Any) -> Any:
    try:
        return fn()
    except Exception:  # noqa: BLE001
        return np.nan


def audit_r(series: list[np.ndarray], m: int, threads: int, work_dir: str | Path) -> tuple[pd.DataFrame, dict[str, str]]:
    rscript = rengine.rscript_path()
    if rscript is None:
        raise rengine.REngineError("Rscript not found; install R and the 'forecast' package")
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    in_prefix, out_prefix = work / "audit_in", work / "audit_out"
    rengine.export_panel(np.concatenate(series), np.concatenate([[0], np.cumsum([len(s) for s in series])]), in_prefix)
    cmd = [rscript, "--vanilla", str(R_AUDIT_SCRIPT), "--input", str(in_prefix), "--output", str(out_prefix),
           "--season-length", str(m), "--threads", str(threads)]
    proc = subprocess.run(cmd, env=rengine.r_environment(), capture_output=True, text=True)
    if proc.returncode != 0:
        raise rengine.REngineError(f"R audit worker failed (exit {proc.returncode}): {proc.stderr[-2000:]}")
    meta = dict(line.split("=", 1) for line in Path(f"{out_prefix}.meta").read_text().splitlines() if "=" in line)
    return pd.read_csv(f"{out_prefix}.csv").sort_values("series").reset_index(drop=True), meta


def run_audit(
    dataset: str,
    *,
    cache_dir: str | Path,
    work_dir: str | Path,
    n_series: int | None = None,
    seed: int = 0,
    threads: int = 2,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Wide table with one row per series and one column block per engine."""
    bundle = load_prepared(prepare_dataset(dataset, cache_dir))
    m = bundle.profile.season_length
    series = sample_series(bundle.train_df, n_series if n_series is not None else 10**9, seed)
    ys = [y for _, y in series]
    r_out, meta = audit_r(ys, m, threads, work_dir)
    blocks = {
        "r": [_row(r.ndiffs, r.nsdiffs, tuple(getattr(r, c) for c in ORDER_COLS), r.constant, r.aicc)
              for r in r_out.itertuples(index=False)],
        "statsforecast": [audit_statsforecast(y, m) for y in ys],
        "bankai": [audit_bankai(y, m) for y in ys],
    }
    table = pd.DataFrame({"dataset": dataset, "unique_id": [uid for uid, _ in series], "n": [len(y) for y in ys]})
    for engine, rows in blocks.items():
        frame = pd.DataFrame(rows).add_suffix(f"_{engine}")
        table = pd.concat([table, frame], axis=1)
    return table, meta


def order_string(row: pd.Series, engine: str) -> str:
    vals = [row[f"{c}_{engine}"] for c in ORDER_COLS]
    if any(pd.isna(v) for v in vals):
        return "failed"
    p, d, q, sp, sd, sq = (int(v) for v in vals)
    text = f"({p},{d},{q})" + (f"({sp},{sd},{sq})" if (sp or sd or sq) else "")
    return text + ("+c" if row[f"constant_{engine}"] == 1 else "")


def agreement(table: pd.DataFrame) -> pd.DataFrame:
    """Share of series where each engine matches R on d, D, both, and the full order."""
    rows = []
    for dataset, grp in table.groupby("dataset", sort=True):
        for engine in ("statsforecast", "bankai"):
            same = lambda col: (grp[f"{col}_{engine}"] == grp[f"{col}_r"])  # noqa: E731
            full = np.logical_and.reduce([same(c) for c in ORDER_COLS] + [same("constant")])
            rows.append({
                "dataset": dataset, "engine": engine, "n_series": int(len(grp)),
                "ndiffs_test_match": float(same("ndiffs").mean()),
                "nsdiffs_test_match": float(same("nsdiffs").mean()),
                "d_match": float(same("d").mean()),
                "D_match": float(same("D").mean()),
                "d_and_D_match": float((same("d") & same("D")).mean()),
                "full_order_match": float(np.mean(full)),
            })
    return pd.DataFrame(rows)


def render_markdown(table: pd.DataFrame, meta: dict[str, Any], highlight: dict[str, list[str]]) -> str:
    pct = lambda v: f"{100 * v:.1f}%"  # noqa: E731
    lines = [
        "# Triple audit of differencing and selected orders (`R` × `statsforecast` × `bankai`)",
        "",
        f"Versions: R {meta.get('r_version')}, forecast {meta.get('forecast_version')}, "
        f"bankai-auto-arima {meta.get('bankai')}, statsforecast {meta.get('statsforecast')}. "
        "Exact stepwise search (`approximation = False`). R is the reference.",
        "",
        "## Agreement with R",
        "",
        "| Dataset | Engine | Series | `ndiffs` test | `nsdiffs` test | Selected `d` | Selected `D` | `d` and `D` | Full order |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in agreement(table).iterrows():
        lines.append(
            f"| {r['dataset']} | `{r['engine']}` | {int(r['n_series'])} | {pct(r['ndiffs_test_match'])} | "
            f"{pct(r['nsdiffs_test_match'])} | {pct(r['d_match'])} | {pct(r['D_match'])} | "
            f"{pct(r['d_and_D_match'])} | {pct(r['full_order_match'])} |"
        )
    lines += ["", "## Named series", "",
              "| Dataset | Series | n | Engine | `ndiffs` | `nsdiffs` | Selected model | AICc |",
              "| --- | --- | ---: | --- | ---: | ---: | --- | ---: |"]
    for dataset, uids in highlight.items():
        for uid in uids:
            hit = table[(table["dataset"] == dataset) & (table["unique_id"] == uid)]
            if hit.empty:
                lines.append(f"| {dataset} | {uid} | — | — | — | — | series not available | — |")
                continue
            row = hit.iloc[0]
            for engine in ENGINES:
                fmt = lambda v: "—" if pd.isna(v) else f"{int(v)}"  # noqa: E731
                aicc = row[f"aicc_{engine}"]
                lines.append(
                    f"| {dataset} | {uid} | {int(row['n'])} | `{engine}` | {fmt(row[f'ndiffs_{engine}'])} | "
                    f"{fmt(row[f'nsdiffs_{engine}'])} | {order_string(row, engine)} | "
                    f"{'—' if pd.isna(aicc) else f'{aicc:.2f}'} |"
                )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    import importlib.metadata as md

    parser = argparse.ArgumentParser(
        prog="bankai-arima-audit", description="Audit differencing tests and selected orders against R forecast."
    )
    parser.add_argument("--datasets", nargs="+", required=True, choices=sorted(PROFILES))
    parser.add_argument("--n-series", type=int, default=None, help="Seeded sample size per dataset (default: all).")
    parser.add_argument(
        "--n-series-for", nargs="*", default=[], metavar="DATASET=N",
        help="Per-dataset sample size override, e.g. vn1=20 for slow high-period panels.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--highlight", nargs="*", default=[], metavar="DATASET:UNIQUE_ID")
    parser.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--cache-dir", default="/tmp/bankai-arima-cache")
    parser.add_argument("--output-dir", default="results/audit")
    args = parser.parse_args(argv)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    overrides = {k: int(v) for k, v in (item.split("=", 1) for item in args.n_series_for)}
    sample_sizes = {d: overrides.get(d, args.n_series) for d in args.datasets}
    tables, meta = [], {}
    for dataset in args.datasets:
        print(f"[audit] {dataset} (n_series={sample_sizes[dataset]}) ...", flush=True)
        table, r_meta = run_audit(dataset, cache_dir=args.cache_dir, work_dir=out / "_work" / dataset,
                                  n_series=sample_sizes[dataset], seed=args.seed, threads=args.threads)
        tables.append(table)
        meta = r_meta or meta
    table = pd.concat(tables, ignore_index=True)
    meta = {**meta, "bankai": md.version("bankai-auto-arima"), "statsforecast": md.version("statsforecast"),
            "datasets": args.datasets, "n_series": sample_sizes, "seed": args.seed}
    highlight: dict[str, list[str]] = {}
    for item in args.highlight:
        dataset, uid = item.split(":", 1)
        highlight.setdefault(dataset, []).append(uid)
    table.to_csv(out / "audit.csv", index=False)
    agreement(table).to_csv(out / "agreement.csv", index=False)
    atomic_json(out / "meta.json", meta)
    (out / "summary.md").write_text(render_markdown(table, meta, highlight), encoding="utf-8")
    print(f"[audit] wrote {out / 'summary.md'}")


if __name__ == "__main__":
    main()
