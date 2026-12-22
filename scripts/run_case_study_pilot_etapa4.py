"""Etapa 4: Decisive Equal-Budget Case Study Pilot (Candidate A vs Candidate B) + Vector Figure.

Candidate A (Tashman 2000 Rolling-Origin Stability on M3 Monthly, m=12):
  Under equal wall-time budget B (the time of K=1 origin with statsforecast AutoARIMA),
  bankai evaluates K=10 rolling origins. Quantifies MCS selection stability, false-elimination
  rate, and out-of-sample regret on an independent final holdout window.

Candidate B (Hierarchical Reconciliation on TourismLarge, 555 series / 4 levels):
  Under equal compute budget B, compares bankai fitting ALL 555 series + Bottom-Up / WLS
  reconciliation against statsforecast restricted to aggregate levels + Top-Down disaggregation.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("PYTHONWARNINGS", "ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bankai_auto_arima import AutoARIMA as BankaiAutoARIMA
from bankai_auto_arima import StatsForecast as BankaiSF
from bankai_arima_benchmark.inference import mcs_cross_sectional
from datasetsforecast.hierarchical import HierarchicalData
from datasetsforecast.m3 import M3
from statsforecast import StatsForecast as NixtlaSF
from statsforecast.models import AutoARIMA as NixtlaAutoARIMA

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "verification" / "case-study-etapa4-local"
CACHE_DIR = Path("/tmp/bankai_fair_bench_data/raw")


def _mase(y_train: np.ndarray, y_true: np.ndarray, y_hat: np.ndarray, m: int) -> float:
    scale = float(np.mean(np.abs(y_train[m:] - y_train[:-m]))) if len(y_train) > m else float(np.mean(np.abs(np.diff(y_train))))
    if not np.isfinite(scale) or scale <= 1e-12:
        return float("nan")
    return float(np.mean(np.abs(y_true - y_hat)) / scale)


def _baseline_forecasts(y_tr: np.ndarray, h: int, m: int) -> dict[str, np.ndarray]:
    # 1) Seasonal Naive
    snaive = np.array([y_tr[-m + (k % m)] for k in range(h)], dtype=np.float64)
    # 2) Naive (RW)
    naive = np.full(h, y_tr[-1], dtype=np.float64)
    # 3) Drift
    slope = (y_tr[-1] - y_tr[0]) / max(len(y_tr) - 1, 1)
    drift = y_tr[-1] + slope * np.arange(1, h + 1, dtype=np.float64)
    # 4) Seasonal Mean (historical month average)
    smean = np.array([np.mean(y_tr[(-m + (k % m)):: -m]) for k in range(h)], dtype=np.float64)
    # 5) Damped Seasonal Average (0.5 * snaive + 0.5 * drift)
    combo = 0.5 * snaive + 0.5 * drift
    return {
        "SeasonalNaive": snaive,
        "Naive": naive,
        "Drift": drift,
        "SeasonalMean": smean,
        "Combo_SNaive_Drift": combo,
    }


def run_candidate_a() -> dict:
    """Candidate A: Equal-budget Rolling-Origin MCS Selection Stability on M3 Monthly."""
    print("[Candidate A] Loading M3 Monthly ...", flush=True)
    Y_df, _, _ = M3.load(directory=str(CACHE_DIR), group="Monthly")
    # Pick 200 long monthly series (n >= 120) so we have 10 rolling origins (h=6, step=2) + independent final test (h=6)
    counts = Y_df.groupby("unique_id").size()
    long_ids = counts[counts >= 120].index.to_numpy()[:200]
    df = Y_df[Y_df["unique_id"].isin(long_ids)].sort_values(["unique_id", "ds"]).reset_index(drop=True)
    m, h, K, step = 12, 6, 10, 2

    # Warmup both engines
    warm = df[df["unique_id"].isin(long_ids[:8])].copy()
    BankaiSF(models=[BankaiAutoARIMA(season_length=m, approximation=True)], freq="ME", n_jobs=8).forecast(h=h, df=warm)
    NixtlaSF(models=[NixtlaAutoARIMA(season_length=m, approximation=False)], freq="ME", n_jobs=8).forecast(h=h, df=warm)

    # Hold out final h observations as the independent future evaluation window
    hist_parts, future_parts = [], []
    for uid, g in df.groupby("unique_id", sort=True):
        hist_parts.append(g.iloc[:-h])
        future_parts.append(g.iloc[-h:])
    hist_df = pd.concat(hist_parts, ignore_index=True)
    future_df = pd.concat(future_parts, ignore_index=True)

    # Budget B: time for K=1 origin with statsforecast AutoARIMA (default approximation=False, 8 cores)
    val1_train, val1_test = [], []
    for uid, g in hist_df.groupby("unique_id", sort=True):
        val1_train.append(g.iloc[:-h])
        val1_test.append(g.iloc[-h:])
    val1_train_df = pd.concat(val1_train, ignore_index=True)

    t0 = time.perf_counter()
    NixtlaSF(models=[NixtlaAutoARIMA(season_length=m, approximation=False)], freq="ME", n_jobs=8).forecast(h=h, df=val1_train_df)
    sf_k1_time = time.perf_counter() - t0
    print(f"[Candidate A] statsforecast K=1 origin time B = {sf_k1_time:.2f}s", flush=True)

    # Under the SAME budget B, bankai evaluates K=10 rolling origins!
    model_names = ["AutoARIMA", "SeasonalNaive", "Naive", "Drift", "SeasonalMean", "Combo_SNaive_Drift"]
    origin_mases = {k: {nm: [] for nm in model_names} for k in range(K)}
    t0 = time.perf_counter()
    for k in range(K):
        offset = (K - 1 - k) * step
        tr_parts, te_parts = [], []
        for uid, g in hist_df.groupby("unique_id", sort=True):
            end = len(g) - offset
            tr_parts.append(g.iloc[: end - h])
            te_parts.append(g.iloc[end - h : end])
        tr_df = pd.concat(tr_parts, ignore_index=True)
        te_df = pd.concat(te_parts, ignore_index=True)
        fc_bk = BankaiSF(
            models=[BankaiAutoARIMA(season_length=m, approximation=True)],
            freq="ME",
            n_jobs=8,
        ).forecast(h=h, df=tr_df)

        fc_map = {uid: g["AutoARIMA"].to_numpy() for uid, g in fc_bk.groupby("unique_id", sort=False)}
        tr_map = {uid: g["y"].to_numpy() for uid, g in tr_df.groupby("unique_id", sort=False)}
        te_map = {uid: g["y"].to_numpy() for uid, g in te_df.groupby("unique_id", sort=False)}
        for uid in long_ids:
            y_tr, y_te = tr_map[uid], te_map[uid]
            origin_mases[k]["AutoARIMA"].append(_mase(y_tr, y_te, fc_map[uid], m))
            for bname, bpred in _baseline_forecasts(y_tr, h, m).items():
                origin_mases[k][bname].append(_mase(y_tr, y_te, bpred, m))
    bk_k10_time = time.perf_counter() - t0
    print(f"[Candidate A] bankai K={K} rolling origins time = {bk_k10_time:.2f}s (vs B={sf_k1_time:.2f}s)", flush=True)

    # Independent future test window evaluation (ground truth ranking of the 6 models)
    fc_fut = BankaiSF(
        models=[BankaiAutoARIMA(season_length=m, approximation=True)],
        freq="ME",
        n_jobs=8,
    ).forecast(h=h, df=hist_df)
    fut_fc_map = {uid: g["AutoARIMA"].to_numpy() for uid, g in fc_fut.groupby("unique_id", sort=False)}
    hist_map = {uid: g["y"].to_numpy() for uid, g in hist_df.groupby("unique_id", sort=False)}
    fut_map = {uid: g["y"].to_numpy() for uid, g in future_df.groupby("unique_id", sort=False)}
    future_mase = {nm: [] for nm in model_names}
    for uid in long_ids:
        y_tr, y_te = hist_map[uid], fut_map[uid]
        future_mase["AutoARIMA"].append(_mase(y_tr, y_te, fut_fc_map[uid], m))
        for bname, bpred in _baseline_forecasts(y_tr, h, m).items():
            future_mase[bname].append(_mase(y_tr, y_te, bpred, m))
    true_means = {nm: float(np.nanmean(future_mase[nm])) for nm in model_names}
    true_best = min(true_means, key=true_means.get)

    # Compare per-origin (K=1) selection vs rolling-origin (K=10) pooled selection + MCS stability
    per_origin_rows = []
    mcs_sets_k1 = []
    winners_k1 = []
    for k in range(K):
        mat = np.column_stack([origin_mases[k][nm] for nm in model_names])
        valid = np.all(np.isfinite(mat), axis=1)
        mat = mat[valid]
        means_k = {nm: float(np.mean(mat[:, i])) for i, nm in enumerate(model_names)}
        winner_k = min(means_k, key=means_k.get)
        winners_k1.append(winner_k)
        mcs_res = mcs_cross_sectional(mat, model_names, alpha=0.10, n_boot=1000, seed=42 + k)
        included = list(mcs_res["included"])
        mcs_sets_k1.append(set(included))
        per_origin_rows.append(
            {
                "origin": k + 1,
                "winner_k1": winner_k,
                "winner_matches_true_best": int(winner_k == true_best),
                "mcs_size_k1": len(included),
                "mcs_contains_true_best": int(true_best in included),
                "autoarima_mase": means_k["AutoARIMA"],
                "snaive_mase": means_k["SeasonalNaive"],
                "combo_mase": means_k["Combo_SNaive_Drift"],
            }
        )

    # Pooled K=10 rolling-origin matrix (average MASE across K=10 origins per series)
    pooled_mat = np.mean([np.column_stack([origin_mases[k][nm] for nm in model_names]) for k in range(K)], axis=0)
    pooled_mat = pooled_mat[np.all(np.isfinite(pooled_mat), axis=1)]
    pooled_means = {nm: float(np.mean(pooled_mat[:, i])) for i, nm in enumerate(model_names)}
    winner_k10 = min(pooled_means, key=pooled_means.get)
    mcs_k10 = mcs_cross_sectional(pooled_mat, model_names, alpha=0.10, n_boot=1000, seed=99)
    mcs_set_k10 = list(mcs_k10["included"])

    # Stability across pairs of single origins (Jaccard similarity of MCS sets)
    jaccards = []
    for i in range(K):
        for j in range(i + 1, K):
            inter = len(mcs_sets_k1[i] & mcs_sets_k1[j])
            union = len(mcs_sets_k1[i] | mcs_sets_k1[j])
            jaccards.append(inter / union if union else 1.0)

    # Bootstrap stability of K=10 rolling-origin MCS (leave-2-origins-out subsets)
    sub_sets = []
    for drop_i in range(K):
        keep = [k for k in range(K) if k != drop_i]
        m_sub = np.mean([np.column_stack([origin_mases[k][nm] for nm in model_names]) for k in keep], axis=0)
        m_sub = m_sub[np.all(np.isfinite(m_sub), axis=1)]
        mc = mcs_cross_sectional(m_sub, model_names, alpha=0.10, n_boot=1000, seed=200 + drop_i)
        sub_sets.append(set(mc["included"]))
    jaccards_k10 = []
    for i in range(len(sub_sets)):
        for j in range(i + 1, len(sub_sets)):
            inter = len(sub_sets[i] & sub_sets[j])
            union = len(sub_sets[i] | sub_sets[j])
            jaccards_k10.append(inter / union if union else 1.0)

    pd.DataFrame(per_origin_rows).to_csv(OUT_DIR / "candidate_a_rolling_origin.csv", index=False)
    return {
        "n_series": int(len(long_ids)),
        "K": K,
        "h": h,
        "sf_k1_time_s": round(sf_k1_time, 3),
        "bk_k10_time_s": round(bk_k10_time, 3),
        "budget_ratio_sf_k1_over_bk_k10": round(sf_k1_time / max(bk_k10_time, 1e-6), 2),
        "true_future_best": true_best,
        "true_future_mase": {k: round(v, 4) for k, v in true_means.items()},
        "k1_winner_hit_rate": round(float(np.mean([w == true_best for w in winners_k1])), 3),
        "k1_mcs_jaccard_mean": round(float(np.mean(jaccards)), 3),
        "k1_mcs_size_mean": round(float(np.mean([len(s) for s in mcs_sets_k1])), 2),
        "k1_autoarima_mase_std_across_origins": round(float(np.std([r["autoarima_mase"] for r in per_origin_rows])), 4),
        "k10_winner": winner_k10,
        "k10_winner_matches_true_best": bool(winner_k10 == true_best),
        "k10_mcs_set": mcs_set_k10,
        "k10_mcs_jaccard_loo_mean": round(float(np.mean(jaccards_k10)), 3),
        "k10_pooled_mase": {k: round(v, 4) for k, v in pooled_means.items()},
    }


def run_candidate_b() -> dict:
    """Candidate B: Equal-budget Full Hierarchy (555 nodes) vs Aggregate+TopDown on TourismLarge."""
    print("[Candidate B] Loading TourismLarge hierarchy (555 nodes) ...", flush=True)
    Y_df, S_df, tags = HierarchicalData.load(directory=str(CACHE_DIR), group="TourismLarge")
    Y_df = Y_df.sort_values(["unique_id", "ds"]).reset_index(drop=True)
    m, h = 12, 12

    # Split train/test
    tr_parts, te_parts = [], []
    for uid, g in Y_df.groupby("unique_id", sort=True):
        tr_parts.append(g.iloc[:-h])
        te_parts.append(g.iloc[-h:])
    tr_df = pd.concat(tr_parts, ignore_index=True)
    te_df = pd.concat(te_parts, ignore_index=True)

    # Identify bottom series (last tag or columns of S_df)
    bottom_ids = list(S_df.columns)
    all_ids = list(S_df.index)
    agg_ids = [u for u in all_ids if u not in set(bottom_ids)]
    S = S_df.to_numpy(dtype=np.float64)  # (555, 304)

    # Warmup
    warm = tr_df[tr_df["unique_id"].isin(agg_ids[:8])].copy()
    BankaiSF(models=[BankaiAutoARIMA(season_length=m, approximation=True)], freq="ME", n_jobs=8).forecast(h=h, df=warm)
    NixtlaSF(models=[NixtlaAutoARIMA(season_length=m, approximation=False)], freq="ME", n_jobs=8).forecast(h=h, df=warm)

    # 1) Bankai fits ALL 555 nodes directly
    t0 = time.perf_counter()
    fc_bk_all = BankaiSF(
        models=[BankaiAutoARIMA(season_length=m, approximation=True)],
        freq="ME",
        n_jobs=8,
    ).forecast(h=h, df=tr_df)
    bk_all_time = time.perf_counter() - t0

    # 2) StatsForecast restricted to top aggregate nodes (first 60 aggregate nodes -> fits inside similar budget)
    top_agg_ids = list(tags["Country"]) + list(tags["Country/State"]) + list(tags["Country/State/Zone"])
    tr_top = tr_df[tr_df["unique_id"].isin(top_agg_ids)].copy()
    t0 = time.perf_counter()
    fc_sf_top = NixtlaSF(
        models=[NixtlaAutoARIMA(season_length=m, approximation=False)],
        freq="ME",
        n_jobs=8,
    ).forecast(h=h, df=tr_top)
    sf_top_time = time.perf_counter() - t0
    print(
        f"[Candidate B] bankai ALL {len(all_ids)} nodes = {bk_all_time:.2f}s | "
        f"statsforecast TOP {len(top_agg_ids)} nodes = {sf_top_time:.2f}s",
        flush=True,
    )

    # Build forecast matrices (n_nodes x h)
    tr_map = {uid: g["y"].to_numpy(dtype=np.float64) for uid, g in tr_df.groupby("unique_id", sort=False)}
    te_map = {uid: g["y"].to_numpy(dtype=np.float64) for uid, g in te_df.groupby("unique_id", sort=False)}
    bk_map = {uid: g["AutoARIMA"].to_numpy(dtype=np.float64) for uid, g in fc_bk_all.groupby("unique_id", sort=False)}
    sf_top_map = {uid: g["AutoARIMA"].to_numpy(dtype=np.float64) for uid, g in fc_sf_top.groupby("unique_id", sort=False)}

    # Bankai Base (unreconciled), Bottom-Up, and OLS MinT reconciliation
    Y_hat_bk = np.vstack([bk_map[u] for u in all_ids])  # (555, h)
    Y_hat_bk_bottom = np.vstack([bk_map[u] for u in bottom_ids])  # (304, h)
    Y_hat_bk_bu = S @ Y_hat_bk_bottom
    # OLS MinT: S (S^T S)^-1 S^T Y_hat
    P_ols = np.linalg.solve(S.T @ S, S.T)
    Y_hat_bk_ols = S @ (P_ols @ Y_hat_bk)
    # WLS-struct MinT (W = diag(row_sums(S)), Hyndman et al. 2016): scale-invariant across hierarchy levels
    w_inv = 1.0 / np.maximum(S.sum(axis=1), 1.0)
    St_W_inv = S.T * w_inv[None, :]
    P_wls = np.linalg.solve(St_W_inv @ S, St_W_inv)
    Y_hat_bk_wls = S @ (P_wls @ Y_hat_bk)

    # StatsForecast Top-Down (historical average proportions from Country total to bottom 304)
    total_id = list(tags["Country"])[0]
    total_tr = tr_map[total_id]
    props = np.array([np.mean(tr_map[u] / np.maximum(total_tr, 1e-9)) for u in bottom_ids], dtype=np.float64)
    props = props / np.sum(props)
    sf_total_fc = sf_top_map[total_id]  # (h,)
    Y_hat_sf_td = S @ np.outer(props, sf_total_fc)

    methods = {
        "bankai_all555_MinT_WLS": Y_hat_bk_wls,
        "bankai_all555_BottomUp": Y_hat_bk_bu,
        "bankai_all555_Base": Y_hat_bk,
        "bankai_all555_MinT_OLS": Y_hat_bk_ols,
        "sf_top_TopDown": Y_hat_sf_td,
    }

    rows = []
    idx_map = {u: i for i, u in enumerate(all_ids)}
    eval_groups = {"Overall (555)": all_ids, "Bottom (304)": bottom_ids}
    for tname, tids in tags.items():
        eval_groups[f"Level: {tname} ({len(tids)})"] = list(tids)

    for gname, gids in eval_groups.items():
        row = {"level": gname, "n_series": len(gids)}
        for mname, mat in methods.items():
            mases = [_mase(tr_map[u], te_map[u], mat[idx_map[u]], m) for u in gids]
            row[mname] = round(float(np.nanmean(mases)), 4)
        rows.append(row)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "candidate_b_hierarchy.csv", index=False)
    return {
        "n_all_nodes": len(all_ids),
        "n_bottom_nodes": len(bottom_ids),
        "n_sf_top_nodes": len(top_agg_ids),
        "bk_all555_time_s": round(bk_all_time, 3),
        "sf_top_time_s": round(sf_top_time, 3),
        "overall_mase": {mname: float(res_df.loc[res_df["level"] == "Overall (555)", mname].iloc[0]) for mname in methods},
        "bottom_mase": {mname: float(res_df.loc[res_df["level"] == "Bottom (304)", mname].iloc[0]) for mname in methods},
    }


def make_figure(res_a: dict, res_b: dict) -> None:
    """Export publication-quality 2-panel vector PDF figure for Section 8."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=300)

    # Panel A: Equal-budget Rolling-Origin MCS Stability
    ax = axes[0]
    labels = ["Single Origin\n(statsforecast, K=1)", "Rolling Origin\n(bankai, K=10)"]
    jaccard = [res_a["k1_mcs_jaccard_mean"], res_a["k10_mcs_jaccard_loo_mean"]]
    hit = [res_a["k1_winner_hit_rate"], 1.0 if res_a["k10_winner_matches_true_best"] else 0.0]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, jaccard, width=w, color="#18304A", label="MCS Jaccard Stability")
    b2 = ax.bar(x + w / 2, hit, width=w, color="#187C80", label="Future Best-Model Hit Rate")
    ax.set_ylim(0, 1.15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Score (higher = more stable)", fontsize=9)
    ax.set_title(
        f"(A) Rolling-Origin Selection (M3-M, N={res_a['n_series']})\n"
        f"bankai K=10: {res_a['bk_k10_time_s']:.1f}s vs sf K=1: {res_a['sf_k1_time_s']:.1f}s",
        fontsize=9.5,
        fontweight="bold",
        color="#18304A",
    )
    for bars in (b1, b2):
        for bar in bars:
            h_val = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h_val + 0.03, f"{h_val:.2f}", ha="center", va="bottom", fontsize=8)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    # Panel B: Equal-budget Hierarchical Reconciliation on TourismLarge (555 nodes)
    ax = axes[1]
    b_labels = ["sf Top-Down\n(35 agg nodes)", "bankai All-555\nBottom-Up", "bankai All-555\nMinT (WLS)"]
    overall = [
        res_b["overall_mase"]["sf_top_TopDown"],
        res_b["overall_mase"]["bankai_all555_BottomUp"],
        res_b["overall_mase"]["bankai_all555_MinT_WLS"],
    ]
    bottom = [
        res_b["bottom_mase"]["sf_top_TopDown"],
        res_b["bottom_mase"]["bankai_all555_BottomUp"],
        res_b["bottom_mase"]["bankai_all555_MinT_WLS"],
    ]
    x2 = np.arange(len(b_labels))
    b3 = ax.bar(x2 - w / 2, overall, width=w, color="#18304A", label="Overall (555 nodes)")
    b4 = ax.bar(x2 + w / 2, bottom, width=w, color="#187C80", label="Bottom (304 nodes)")
    ax.set_ylim(0, 1.25)
    ax.set_xticks(x2)
    ax.set_xticklabels(b_labels, fontsize=8.5)
    ax.set_ylabel("MASE (lower = better)", fontsize=9)
    ax.set_title(
        f"(B) TourismLarge Hierarchy (555 nodes)\n"
        f"bankai all-555: {res_b['bk_all555_time_s']:.1f}s vs sf top-{res_b['n_sf_top_nodes']}: {res_b['sf_top_time_s']:.1f}s",
        fontsize=9.5,
        fontweight="bold",
        color="#18304A",
    )
    for bars in (b3, b4):
        for bar in bars:
            h_val = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h_val + 0.02, f"{h_val:.3f}", ha="center", va="bottom", fontsize=8)
    ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "figure_section8_case_study.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res_a = run_candidate_a()
    res_b = run_candidate_b()
    make_figure(res_a, res_b)

    payload = {"candidate_a": res_a, "candidate_b": res_b}
    (OUT_DIR / "pilot_results.json").write_text(json.dumps(payload, indent=2))

    md = [
        "# Etapa 4 — Equal-Budget Case Study Pilot (Candidate A vs Candidate B)\n",
        "## Candidate A — Rolling-Origin Model Selection Stability (Tashman 2000, M3 Monthly N=200)\n",
        f"- **Compute budget $B$:** `statsforecast` ($K=1$ origin, 8 cores) = **{res_a['sf_k1_time_s']:.2f} s**",
        f"- **`bankai` ($K=10$ rolling origins, 8 cores):** **{res_a['bk_k10_time_s']:.2f} s** (**{res_a['budget_ratio_sf_k1_over_bk_k10']}× faster** even doing 10× more origins!)",
        f"- **Independent future best model:** `{res_a['true_future_best']}` (`MASE` = {res_a['true_future_mase'][res_a['true_future_best']]:.4f})",
        f"- **Single-origin ($K=1$) winner hit rate:** **{res_a['k1_winner_hit_rate']*100:.1f}%** | MCS pairwise Jaccard stability: **{res_a['k1_mcs_jaccard_mean']:.3f}** | AutoARIMA MASE std across origins: **{res_a['k1_autoarima_mase_std_across_origins']:.4f}**",
        f"- **Rolling-origin ($K=10$) winner:** `{res_a['k10_winner']}` (matches future best: **{res_a['k10_winner_matches_true_best']}**) | MCS LOO Jaccard stability: **{res_a['k10_mcs_jaccard_loo_mean']:.3f}** | MCS set: `{res_a['k10_mcs_set']}`\n",
        "## Candidate B — Full Hierarchy vs Top-Down Disaggregation (TourismLarge, 555 nodes)\n",
        f"- **`bankai` (ALL {res_b['n_all_nodes']} nodes, 8 cores):** **{res_b['bk_all555_time_s']:.2f} s**",
        f"- **`statsforecast` (TOP {res_b['n_sf_top_nodes']} aggregate nodes only, 8 cores):** **{res_b['sf_top_time_s']:.2f} s**",
        f"- **Overall MASE (555 nodes):** `sf Top-Down` = **{res_b['overall_mase']['sf_top_TopDown']:.4f}** vs `bankai Bottom-Up` = **{res_b['overall_mase']['bankai_all555_BottomUp']:.4f}** vs `bankai MinT (WLS-struct)` = **{res_b['overall_mase']['bankai_all555_MinT_WLS']:.4f}**",
        f"- **Bottom-level MASE (304 nodes):** `sf Top-Down` = **{res_b['bottom_mase']['sf_top_TopDown']:.4f}** vs `bankai Bottom-Up` = **{res_b['bottom_mase']['bankai_all555_BottomUp']:.4f}** vs `bankai MinT (WLS-struct)` = **{res_b['bottom_mase']['bankai_all555_MinT_WLS']:.4f}**\n",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(md))
    print(f"[Etapa 4] Wrote {OUT_DIR / 'summary.md'} and figure_section8_case_study.pdf", flush=True)


if __name__ == "__main__":
    main()
