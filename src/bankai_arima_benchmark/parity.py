"""Fixed-order estimator parity: R ``forecast::Arima`` x statsforecast x bankai.

With the order ``(p,d,q)(P,D,Q)_m`` fixed, the three engines estimate the same
model, so the search algorithm is out of the picture and only the estimator is
compared. For every (series, order, method) the log-likelihood, AICc, point
forecasts and 95% interval bounds are collected and compared pairwise.

Forecast differences are divided by the in-sample seasonal-naive MAE of the
series (the MASE scale) so that they are unit-free across datasets.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import itertools
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Iterable

import numpy as np
import pandas as pd

from . import rengine
from .config import PROFILES, atomic_json
from .datasets import load_prepared, prepare_dataset

ENGINES = ("r", "statsforecast", "bankai")
PAIRS = (("bankai", "r"), ("statsforecast", "r"), ("bankai", "statsforecast"))
METHODS = ("CSS-ML", "ML")
LEVEL = 95.0
R_FIXED_SCRIPT = Path(__file__).resolve().parent / "r" / "fixed_arima_worker.R"


@dataclass(frozen=True)
class FixedSpec:
    """One fixed ARIMA specification; seasonal order excludes the period."""

    order: tuple[int, int, int]
    seasonal: tuple[int, int, int] = (0, 0, 0)
    include_mean: bool = False
    include_drift: bool = False

    def __post_init__(self) -> None:
        diffs = self.order[1] + self.seasonal[1]
        if self.include_mean and diffs != 0:
            raise ValueError("include_mean requires d + D == 0")
        if self.include_drift and diffs != 1:
            raise ValueError("include_drift requires d + D == 1")
        if self.include_mean and self.include_drift:
            raise ValueError("mean and drift are mutually exclusive")

    @property
    def is_seasonal(self) -> bool:
        return any(self.seasonal)

    def label(self, m: int) -> str:
        text = "({},{},{})".format(*self.order)
        if self.is_seasonal:
            text += "({},{},{})[{}]".format(*self.seasonal, m)
        if self.include_mean:
            text += "+mean"
        if self.include_drift:
            text += "+drift"
        return text

    def min_length(self, m: int) -> int:
        """Smallest series for which every engine has enough residual degrees of freedom."""
        p, d, q = self.order
        sp, sd, sq = self.seasonal
        n_coef = p + q + sp + sq + int(self.include_mean or self.include_drift)
        lost = d + m * sd + p + m * sp
        return lost + max(q + m * sq, 1) + n_coef + 10


NON_SEASONAL_GRID: tuple[FixedSpec, ...] = (
    FixedSpec((1, 1, 1)),
    FixedSpec((0, 1, 1), include_drift=True),
    FixedSpec((1, 0, 1), include_mean=True),
    FixedSpec((2, 1, 2)),
    FixedSpec((0, 2, 2)),
    FixedSpec((2, 1, 0), include_drift=True),
)
SEASONAL_GRID: tuple[FixedSpec, ...] = (
    FixedSpec((0, 1, 1), (0, 1, 1)),
    FixedSpec((1, 0, 0), (0, 1, 1), include_drift=True),
    FixedSpec((1, 1, 1), (1, 0, 1)),
    FixedSpec((2, 0, 0), (1, 1, 0), include_drift=True),
)


def default_grid(m: int) -> tuple[FixedSpec, ...]:
    """Orders with and without constant/drift; seasonal orders only when ``m > 1``."""
    return NON_SEASONAL_GRID + (SEASONAL_GRID if m > 1 else ())


def naive_scale(y: np.ndarray, m: int) -> float:
    y = np.asarray(y, dtype=np.float64)
    lag = m if len(y) > m else 1
    scale = float(np.mean(np.abs(y[lag:] - y[:-lag]))) if len(y) > lag else 0.0
    if scale > 0.0:
        return scale
    fallback = float(np.mean(np.abs(y)))
    return fallback if fallback > 0.0 else 1.0


def _empty(horizon: int, error: str | None = None) -> dict[str, Any]:
    nan = np.full(horizon, np.nan)
    return {
        "ok": False, "error": error, "loglik": np.nan, "aicc": np.nan, "sigma2": np.nan,
        "mean": nan, "lo": nan.copy(), "hi": nan.copy(), "seconds": np.nan,
    }


def fit_bankai(y: np.ndarray, spec: FixedSpec, m: int, method: str, horizon: int) -> dict[str, Any]:
    from bankai_auto_arima import fit_arima_fixed

    t0 = time.perf_counter()
    try:
        fit = fit_arima_fixed(
            np.ascontiguousarray(y, dtype=np.float64),
            order=spec.order,
            seasonal_order=(*spec.seasonal, m if spec.is_seasonal else 0),
            include_mean=spec.include_mean,
            include_drift=spec.include_drift,
            method=method,
        )
        mean, bounds = fit.predict(horizon, [LEVEL])
        bounds = np.asarray(bounds, dtype=np.float64).reshape(horizon, 2)
        return {
            "ok": True, "error": None, "loglik": float(fit.llf), "aicc": float(fit.aicc),
            "sigma2": float(fit.sigma2), "mean": np.asarray(mean, dtype=np.float64),
            "lo": bounds[:, 0], "hi": bounds[:, 1], "seconds": time.perf_counter() - t0,
        }
    except Exception as exc:  # noqa: BLE001 - every engine failure is a recorded outcome
        return _empty(horizon, f"{type(exc).__name__}: {exc}")


def fit_statsforecast(y: np.ndarray, spec: FixedSpec, m: int, method: str, horizon: int) -> dict[str, Any]:
    import warnings

    from statsforecast.arima import Arima, forecast_arima

    t0 = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = Arima(
                np.ascontiguousarray(y, dtype=np.float64),
                order=spec.order,
                seasonal={"order": spec.seasonal, "period": m},
                include_mean=spec.include_mean,
                include_drift=spec.include_drift,
                method=method,
            )
            fc = forecast_arima(fit, h=horizon, level=[int(LEVEL)])
        out = {
            "ok": True, "error": None, "loglik": float(fit["loglik"]),
            "aicc": float(fit["aicc"]) if fit.get("aicc") is not None else np.nan,
            "sigma2": float(fit["sigma2"]), "mean": np.asarray(fc["mean"], dtype=np.float64),
            "lo": np.asarray(fc["lower"], dtype=np.float64).reshape(-1),
            "hi": np.asarray(fc["upper"], dtype=np.float64).reshape(-1),
            "seconds": time.perf_counter() - t0, "optim_code": int(fit.get("code", 0) or 0),
        }
        if not np.isfinite(out["loglik"]):
            return {**_empty(horizon, "non-finite log-likelihood"), "seconds": out["seconds"]}
        return out
    except Exception as exc:  # noqa: BLE001
        return _empty(horizon, f"{type(exc).__name__}: {exc}")


def run_r_fixed(
    series: list[np.ndarray],
    tasks: pd.DataFrame,
    *,
    season_length: int,
    horizon: int,
    threads: int,
    work_dir: str | Path,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Fit every task with ``forecast::Arima``; ``tasks`` needs the worker columns."""
    rscript = rengine.rscript_path()
    if rscript is None:
        raise rengine.REngineError("Rscript not found; install R and the 'forecast' package")
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    in_prefix, out_prefix = work / "fixed_in", work / "fixed_out"
    rengine.export_panel(np.concatenate(series), np.concatenate([[0], np.cumsum([len(s) for s in series])]), in_prefix)
    cols = ["task", "series", "p", "d", "q", "P", "D", "Q", "mean", "drift", "method"]
    tasks[cols].to_csv(f"{in_prefix}.tasks", sep="\t", index=False)
    cmd = [
        rscript, "--vanilla", str(R_FIXED_SCRIPT), "--input", str(in_prefix), "--output", str(out_prefix),
        "--season-length", str(season_length), "--horizon", str(horizon), "--threads", str(threads),
        "--level", f"{LEVEL:g}",
    ]
    proc = subprocess.run(cmd, env=rengine.r_environment(), capture_output=True, text=True)
    if proc.returncode != 0:
        raise rengine.REngineError(f"R fixed-order worker failed (exit {proc.returncode}): {proc.stderr[-2000:]}")
    meta = dict(line.split("=", 1) for line in Path(f"{out_prefix}.meta").read_text().splitlines() if "=" in line)
    return pd.read_csv(f"{out_prefix}.csv"), meta


def _r_row_to_fit(row: pd.Series, horizon: int) -> dict[str, Any]:
    if not row["ok"] == 1 or not np.isfinite(row["loglik"]):
        return _empty(horizon, "R fit failed")
    grab = lambda prefix: row[[f"{prefix}_{i}" for i in range(1, horizon + 1)]].to_numpy(dtype=np.float64)  # noqa: E731
    return {
        "ok": True, "error": None, "loglik": float(row["loglik"]), "aicc": float(row["aicc"]),
        "sigma2": float(row["sigma2"]), "mean": grab("mean"), "lo": grab("lo"), "hi": grab("hi"), "seconds": np.nan,
    }


def pair_deltas(a: dict[str, Any], b: dict[str, Any], scale: float) -> dict[str, float]:
    """Absolute differences between two fits; forecasts are scaled by ``scale``."""
    if not (a["ok"] and b["ok"]):
        return {"both_ok": False, "d_loglik": np.nan, "d_aicc": np.nan, "d_mean": np.nan, "d_ci95": np.nan,
                "loglik_gap": np.nan}
    ci = max(float(np.max(np.abs(a["lo"] - b["lo"]))), float(np.max(np.abs(a["hi"] - b["hi"]))))
    return {
        "both_ok": True,
        "d_loglik": abs(a["loglik"] - b["loglik"]),
        "d_aicc": abs(a["aicc"] - b["aicc"]),
        "d_mean": float(np.max(np.abs(a["mean"] - b["mean"]))) / scale,
        "d_ci95": ci / scale,
        # Signed: positive means the first engine reached the higher likelihood.
        "loglik_gap": a["loglik"] - b["loglik"],
    }


def sample_series(train_df: pd.DataFrame, n_series: int, seed: int) -> list[tuple[str, np.ndarray]]:
    groups = [(str(uid), g["y"].to_numpy(dtype=np.float64)) for uid, g in train_df.groupby("unique_id", sort=True)]
    if len(groups) > n_series:
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(len(groups), size=n_series, replace=False))
        groups = [groups[i] for i in keep]
    return groups


def run_dataset(
    dataset: str,
    *,
    cache_dir: str | Path,
    work_dir: str | Path,
    n_series: int = 30,
    seed: int = 0,
    methods: Iterable[str] = METHODS,
    engines: Iterable[str] = ENGINES,
    threads: int = 2,
    grid: Iterable[FixedSpec] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Run the fixed-order grid on a sample of ``dataset``; returns ``(fits, pairs, r_meta)``."""
    bundle = load_prepared(prepare_dataset(dataset, cache_dir))
    m, horizon = bundle.profile.season_length, bundle.profile.horizon
    series = sample_series(bundle.train_df, n_series, seed)
    specs = tuple(default_grid(m) if grid is None else grid)
    engines = tuple(engines)

    rows = []
    spec_objs: list[FixedSpec] = []
    for (s_idx, (uid, y)), spec, method in itertools.product(enumerate(series), specs, tuple(methods)):
        if len(y) < spec.min_length(m):
            continue
        p, d, q = spec.order
        sp, sd, sq = spec.seasonal
        rows.append({
            "task": len(rows), "series": s_idx, "unique_id": uid, "n": len(y), "spec": spec.label(m),
            "p": p, "d": d, "q": q, "P": sp, "D": sd, "Q": sq, "mean": int(spec.include_mean),
            "drift": int(spec.include_drift), "method": method,
        })
        spec_objs.append(spec)
    tasks = pd.DataFrame(rows)
    if tasks.empty:
        return pd.DataFrame(), pd.DataFrame(), {}

    fits: dict[str, list[dict[str, Any]]] = {}
    r_meta: dict[str, str] = {}
    if "r" in engines:
        r_out, r_meta = run_r_fixed(
            [y for _, y in series], tasks, season_length=m, horizon=horizon, threads=threads, work_dir=work_dir
        )
        r_out = r_out.set_index("task")
        fits["r"] = [_r_row_to_fit(r_out.loc[t], horizon) for t in tasks["task"]]
    for engine, fn in (("statsforecast", fit_statsforecast), ("bankai", fit_bankai)):
        if engine in engines:
            fits[engine] = [
                fn(series[s_idx][1], spec, m, method, horizon)
                for s_idx, spec, method in zip(tasks["series"], spec_objs, tasks["method"])
            ]

    scales = [naive_scale(y, m) for _, y in series]
    base = tasks.drop(columns=["p", "d", "q", "P", "D", "Q", "mean", "drift"])
    fit_frames, pair_frames = [], []
    for engine, results in fits.items():
        frame = base.copy()
        frame.insert(0, "dataset", dataset)
        frame["engine"] = engine
        for key in ("ok", "loglik", "aicc", "sigma2", "seconds", "error"):
            frame[key] = [r.get(key) for r in results]
        frame["optim_code"] = [r.get("optim_code") for r in results]
        fit_frames.append(frame)
    for a, b in PAIRS:
        if a in fits and b in fits:
            frame = base.copy()
            frame.insert(0, "dataset", dataset)
            frame["pair"] = f"{a}_vs_{b}"
            deltas = [pair_deltas(x, y, scales[s]) for x, y, s in zip(fits[a], fits[b], tasks["series"])]
            frame = pd.concat([frame, pd.DataFrame(deltas, index=frame.index)], axis=1)
            pair_frames.append(frame)
    return pd.concat(fit_frames, ignore_index=True), pd.concat(pair_frames, ignore_index=True), r_meta


QUANTILES = (0.50, 0.95)


def summarize(pairs: pd.DataFrame, by: tuple[str, ...] = ("pair", "method")) -> pd.DataFrame:
    """Quantiles of the absolute differences per group, plus the share of comparable fits."""
    rows = []
    for key, grp in pairs.groupby(list(by), sort=True):
        key = key if isinstance(key, tuple) else (key,)
        ok = grp[grp["both_ok"]]
        row: dict[str, Any] = dict(zip(by, key))
        row["n_tasks"] = int(len(grp))
        row["n_both_ok"] = int(len(ok))
        for col in ("d_loglik", "d_aicc", "d_mean", "d_ci95"):
            vals = ok[col].to_numpy(dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            for qv in QUANTILES:
                row[f"{col}_p{int(qv * 100)}"] = float(np.quantile(vals, qv)) if len(vals) else np.nan
            row[f"{col}_max"] = float(np.max(vals)) if len(vals) else np.nan
        gap = ok["loglik_gap"].to_numpy(dtype=np.float64)
        row["share_d_loglik_le_1e-3"] = float(np.mean(ok["d_loglik"] <= 1e-3)) if len(ok) else np.nan
        row["share_d_loglik_le_1e-1"] = float(np.mean(ok["d_loglik"] <= 1e-1)) if len(ok) else np.nan
        # Likelihood wins beyond 0.1 log-units: who found the better optimum.
        row["first_higher_loglik"] = int(np.sum(gap > 0.1))
        row["second_higher_loglik"] = int(np.sum(gap < -0.1))
        rows.append(row)
    return pd.DataFrame(rows)


def _total_diffs(label: str) -> int:
    """``d + D`` parsed from a spec label such as ``(0,1,1)(0,1,1)[12]+drift``."""
    import re

    groups = re.findall(r"\((\d+),(\d+),(\d+)\)", label)
    return sum(int(g[1]) for g in groups)


def _fmt(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value:.2e}" if (abs(value) < 1e-3 or abs(value) >= 1e3) and value != 0 else f"{value:.4f}"


def render_markdown(fits: pd.DataFrame, pairs: pd.DataFrame, meta: dict[str, Any]) -> str:
    lines = [
        "# Fixed-order estimator parity (`R forecast::Arima` × `statsforecast` × `bankai`)",
        "",
        f"Versions: R {meta.get('r_version')}, forecast {meta.get('forecast_version')}, "
        f"bankai-auto-arima {meta.get('bankai')}, statsforecast {meta.get('statsforecast')}.",
        "",
        "Forecast and interval differences are divided by the in-sample seasonal-naive MAE of each series. "
        "`p50`/`p95`/`max` are over the tasks where both engines returned a finite fit.",
        "",
        "## Engine failures",
        "",
        "| Dataset | Method | Engine | Tasks | Failed |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for (dataset, method, engine), grp in fits.groupby(["dataset", "method", "engine"], sort=True):
        lines.append(f"| {dataset} | {method} | `{engine}` | {len(grp)} | {int((~grp['ok'].astype(bool)).sum())} |")
    sf = fits[(fits["engine"] == "statsforecast") & fits["ok"].astype(bool)]
    if not sf.empty and sf["optim_code"].notna().any():
        lines += [
            "",
            "## `statsforecast` optimizer status",
            "",
            "Share of fits where `scipy.optimize.minimize` returned a non-zero status "
            "(2 = desired error not achieved due to precision loss), split by total differencing `d + D`.",
            "",
            "| Dataset | Method | d + D | Fits | Non-zero status |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        sf = sf.assign(diffs=sf["spec"].map(_total_diffs))
        for (dataset, method, diffs), grp in sf.groupby(["dataset", "method", "diffs"], sort=True):
            bad = int((grp["optim_code"].fillna(0) != 0).sum())
            lines.append(f"| {dataset} | {method} | {diffs} | {len(grp)} | {bad} ({100 * bad / len(grp):.1f}%) |")
    for title, by in (("All datasets", ("pair", "method")), ("Per dataset", ("dataset", "pair", "method"))):
        table = summarize(pairs, by)
        lines += ["", f"## {title}", ""]
        head = [c.capitalize() for c in by] + [
            "Both ok", "|Δ logL| p50", "p95", "max", "|Δ AICc| p95", "|Δ ŷ| p95", "max", "|Δ CI95| p95", "max",
            "|Δ logL| ≤ 1e-3", "≤ 0.1", "Higher logL (1st / 2nd)",
        ]
        lines.append("| " + " | ".join(head) + " |")
        lines.append("| " + " | ".join(["---"] * len(by) + ["---:"] * (len(head) - len(by))) + " |")
        for _, r in table.iterrows():
            cells = [f"`{r[c]}`" if c == "pair" else str(r[c]) for c in by] + [
                f"{int(r['n_both_ok'])}/{int(r['n_tasks'])}", _fmt(r["d_loglik_p50"]), _fmt(r["d_loglik_p95"]),
                _fmt(r["d_loglik_max"]), _fmt(r["d_aicc_p95"]), _fmt(r["d_mean_p95"]), _fmt(r["d_mean_max"]),
                _fmt(r["d_ci95_p95"]), _fmt(r["d_ci95_max"]),
                f"{100 * r['share_d_loglik_le_1e-3']:.1f}%", f"{100 * r['share_d_loglik_le_1e-1']:.1f}%",
                f"{int(r['first_higher_loglik'])} / {int(r['second_higher_loglik'])}",
            ]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    import importlib.metadata as md

    parser = argparse.ArgumentParser(
        prog="bankai-arima-parity", description="Fixed-order ARIMA estimator parity across R, statsforecast and bankai."
    )
    parser.add_argument("--datasets", nargs="+", required=True, choices=sorted(PROFILES))
    parser.add_argument("--n-series", type=int, default=30)
    parser.add_argument(
        "--n-series-for", nargs="*", default=[], metavar="DATASET=N",
        help="Per-dataset sample size override, e.g. vn1=10 for slow high-period panels.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=["CSS-ML", "ML", "CSS"])
    parser.add_argument("--engines", nargs="+", default=list(ENGINES), choices=list(ENGINES))
    parser.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--cache-dir", default="/tmp/bankai-arima-cache")
    parser.add_argument("--output-dir", default="results/parity")
    args = parser.parse_args(argv)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    overrides = {k: int(v) for k, v in (item.split("=", 1) for item in args.n_series_for)}
    sample_sizes = {d: overrides.get(d, args.n_series) for d in args.datasets}
    all_fits, all_pairs, r_meta = [], [], {}
    for dataset in args.datasets:
        t0 = time.perf_counter()
        print(f"[parity] {dataset} (n_series={sample_sizes[dataset]}) ...", flush=True)
        fits, pairs, meta = run_dataset(
            dataset, cache_dir=args.cache_dir, work_dir=out / "_work" / dataset, n_series=sample_sizes[dataset],
            seed=args.seed, methods=args.methods, engines=args.engines, threads=args.threads,
        )
        r_meta = meta or r_meta
        print(f"[parity] {dataset} done in {time.perf_counter() - t0:.1f}s ({len(fits)} fits)", flush=True)
        if not fits.empty:
            all_fits.append(fits)
            all_pairs.append(pairs)
    fits_df, pairs_df = pd.concat(all_fits, ignore_index=True), pd.concat(all_pairs, ignore_index=True)
    meta = {
        **r_meta, "bankai": md.version("bankai-auto-arima"), "statsforecast": md.version("statsforecast"),
        "datasets": args.datasets, "n_series": sample_sizes, "seed": args.seed, "methods": args.methods, "level": LEVEL,
    }
    fits_df.to_csv(out / "fits.csv", index=False)
    pairs_df.to_csv(out / "pairs.csv", index=False)
    summarize(pairs_df).to_csv(out / "summary.csv", index=False)
    summarize(pairs_df, ("dataset", "pair", "method")).to_csv(out / "summary_by_dataset.csv", index=False)
    atomic_json(out / "meta.json", meta)
    (out / "summary.md").write_text(render_markdown(fits_df, pairs_df, meta), encoding="utf-8")
    print(f"[parity] wrote {out / 'summary.md'}")


if __name__ == "__main__":
    main()
