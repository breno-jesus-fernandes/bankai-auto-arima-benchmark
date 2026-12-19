"""Tests for the hardened metric and inference package (Etapa 2.4)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pytest

from bankai_arima_benchmark import inference, metrics, rengine
from bankai_arima_benchmark.reporting import aggregate, panel_inference, same_mode_pairs


# --------------------------------------------------------------------------- #
# Metric policy (Furo #04)
# --------------------------------------------------------------------------- #
def test_mase_is_primary_and_smape_is_banned_from_equivalence_on_intermittent_panels() -> None:
    assert metrics.PRIMARY_METRIC == "mase"
    for source in ("m1", "m3", "m4", "hierarchical", "m5", "vn1"):
        assert "mase" in metrics.equivalence_metrics(source)
    for source in ("m5", "vn1"):
        assert "smape" not in metrics.equivalence_metrics(source)
        assert "smape" not in metrics.native_metrics(source) and "owa" not in metrics.native_metrics(source)
        with pytest.raises(ValueError, match="not allowed"):
            metrics.assert_equivalence_metric_allowed("smape", source)
    metrics.assert_equivalence_metric_allowed("smape", "m4")
    assert metrics.native_metrics("m4") == ("smape", "owa")
    assert metrics.native_metrics("m5") == ("wape", "rmsse")
    assert metrics.native_metrics("vn1") == ("vn1_score",)


# --------------------------------------------------------------------------- #
# MSIS / coverage / width (Furo #06)
# --------------------------------------------------------------------------- #
def test_interval_score_matches_winkler_definition() -> None:
    y = np.array([10.0, 4.0, 17.0])
    lo = np.array([8.0, 8.0, 8.0])
    hi = np.array([12.0, 12.0, 12.0])
    # alpha = 0.2 -> penalty factor 2/alpha = 10
    np.testing.assert_allclose(metrics.interval_score(y, lo, hi, 80), [4.0, 4.0 + 10 * 4.0, 4.0 + 10 * 5.0])
    # alpha = 0.05 -> penalty factor 40
    np.testing.assert_allclose(metrics.interval_score(y, lo, hi, 95), [4.0, 4.0 + 40 * 4.0, 4.0 + 40 * 5.0])
    assert metrics.msis(y, lo, hi, 80, scale=2.0) == pytest.approx((4.0 + 44.0 + 54.0) / 3 / 2.0)
    assert np.isnan(metrics.msis(y, lo, hi, 80, scale=0.0))


def test_interval_score_is_proper_true_quantiles_beat_distorted_intervals() -> None:
    rng = np.random.default_rng(0)
    y = rng.normal(0.0, 1.0, 200_000)
    z = 1.2815515655446004  # 90th percentile: exact 80% central interval
    exact = metrics.interval_score(y, np.full_like(y, -z), np.full_like(y, z), 80).mean()
    for factor in (0.6, 0.8, 1.25, 1.8):
        distorted = metrics.interval_score(y, np.full_like(y, -z * factor), np.full_like(y, z * factor), 80).mean()
        assert exact < distorted
    shifted = metrics.interval_score(y, np.full_like(y, -z + 0.5), np.full_like(y, z + 0.5), 80).mean()
    assert exact < shifted


def _frames(with_intervals: bool = True):
    train = pd.DataFrame(
        {
            "unique_id": ["A"] * 24 + ["B"] * 24,
            "ds": list(range(24)) * 2,
            "y": [10.0 + (i % 12) for i in range(24)] + [100.0 + 2.0 * i for i in range(24)],
        }
    )
    test = pd.DataFrame({"unique_id": ["A"] * 4 + ["B"] * 4, "ds": list(range(24, 28)) * 2, "y": [10.0, 11.0, 12.0, 13.0, 148.0, 150.0, 152.0, 154.0]})
    pred = test.rename(columns={"y": "AutoARIMA"}).copy()
    pred["AutoARIMA"] = [10.0, 11.0, 12.0, 15.0, 148.0, 150.0, 152.0, 154.0]
    if with_intervals:
        for tag, half in (("80", 1.0), ("95", 3.0)):
            pred[f"AutoARIMA-lo-{tag}"] = pred["AutoARIMA"] - half
            pred[f"AutoARIMA-hi-{tag}"] = pred["AutoARIMA"] + half
    return train, test, pred


def test_compute_metrics_reports_msis_coverage_and_scaled_width() -> None:
    train, test, pred = _frames()
    summary, per_series = metrics.compute_metrics(train, test, pred, season_length=12, levels=(80, 95), source="m3")
    a = per_series.set_index("unique_id").loc["A"]
    # Series A: seasonal naive scale = mean |y_t - y_{t-12}| = 0 -> scaled metrics undefined, coverage defined.
    assert np.isnan(a["mase"]) and np.isnan(a["msis_80"])
    assert a["coverage_80"] == pytest.approx(0.75) and a["coverage_95"] == pytest.approx(1.0)
    b = per_series.set_index("unique_id").loc["B"]
    assert b["mase"] == pytest.approx(0.0)
    assert b["coverage_80"] == pytest.approx(1.0)
    assert b["width_80"] == pytest.approx(2.0 / 24.0)  # scale = |y_t - y_{t-12}| = 24
    assert b["msis_80"] == pytest.approx(2.0 / 24.0)
    assert b["msis_95"] == pytest.approx(6.0 / 24.0)
    assert summary["primary_metric"] == "mase"
    assert summary["msis_80"] == pytest.approx(2.0 / 24.0) and summary["msis_95"] == pytest.approx(6.0 / 24.0)
    assert summary["coverage_80"] == pytest.approx(0.875)
    assert summary["coverage_error_95"] == pytest.approx(0.05)
    assert summary["equivalence_metrics"] == ["mase", "smape"]
    assert "owa" in summary


def test_compute_metrics_requires_interval_columns_and_keeps_legacy_call() -> None:
    train, test, pred = _frames(with_intervals=False)
    with pytest.raises(ValueError, match="interval columns"):
        metrics.compute_metrics(train, test, pred, season_length=12, levels=(80,))
    summary, _ = metrics.compute_metrics(train, test, pred, season_length=12)
    assert summary["n_series"] == 2 and "msis_80" not in summary


def test_m5_and_vn1_sources_report_native_metrics_without_owa() -> None:
    rng = np.random.default_rng(5)
    n, h = 120, 28
    y = rng.poisson(0.6, size=(3, n + h)).astype(float)
    y[:, :10] = 0.0
    ids = ["i0", "i1", "i2"]
    train = pd.DataFrame({"unique_id": np.repeat(ids, n), "ds": np.tile(np.arange(n), 3), "y": y[:, :n].ravel()})
    test = pd.DataFrame({"unique_id": np.repeat(ids, h), "ds": np.tile(np.arange(n, n + h), 3), "y": y[:, n:].ravel()})
    pred = test.rename(columns={"y": "AutoARIMA"}).assign(AutoARIMA=0.6)
    summary, per_series = metrics.compute_metrics(train, test, pred, season_length=7, source="m5")
    assert "owa" not in summary and "rmsse" in per_series.columns
    assert summary["mean_rmsse"] > 0 and summary["volume_weighted_rmsse"] > 0
    assert set(summary["native_value"]) == {"wape", "rmsse"}
    assert summary["equivalence_metrics"] == ["mase", "rmsse"]
    summary_vn1, _ = metrics.compute_metrics(train, test, pred, season_length=7, source="vn1")
    assert set(summary_vn1["native_value"]) == {"vn1_score"} and summary_vn1["equivalence_metrics"] == ["mase"]


def test_naive2_falls_back_to_naive_without_seasonality() -> None:
    y = np.arange(1.0, 41.0)
    np.testing.assert_allclose(metrics.naive2_forecast(y, 1, 5), np.full(5, 40.0))
    np.testing.assert_allclose(metrics.naive2_forecast(np.arange(1.0, 20.0), 12, 3), np.full(3, 19.0))  # n < 3m


@pytest.mark.skipif(rengine.rscript_path() is None, reason="Rscript not installed")
def test_naive2_matches_m4_reference_implementation_in_r(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    cases = []
    for m, n in ((12, 96), (4, 50), (12, 61), (7, 140)):
        t = np.arange(n)
        cases.append((m, 200.0 + 1.5 * t + 40.0 * np.sin(2 * np.pi * t / m) + rng.normal(0, 5.0, n)))
    cases.append((12, 500.0 + rng.normal(0, 30.0, 80)))  # no seasonality -> plain naive
    script = tmp_path / "naive2.R"
    script.write_text(
        """
args <- commandArgs(trailingOnly = TRUE)
x <- scan(args[1], quiet = TRUE); ppy <- as.integer(args[2]); fh <- as.integer(args[3])
SeasonalityTest <- function(input, ppy) {
  tcrit <- 1.645
  if (length(input) < 3 * ppy) return(FALSE)
  xacf <- acf(input, plot = FALSE)$acf[-1, 1, 1]
  clim <- tcrit / sqrt(length(input)) * sqrt(cumsum(c(1, 2 * xacf^2)))
  abs(xacf[ppy]) > clim[ppy]
}
input <- ts(x, frequency = ppy)
SIout <- rep(1, fh); des <- input
if (ppy > 1 && SeasonalityTest(input, ppy)) {
  dec <- decompose(input, type = "multiplicative")
  des <- input / dec$seasonal
  SIout <- head(rep(dec$seasonal[(length(dec$seasonal) - ppy + 1):length(dec$seasonal)], fh), fh)
}
cat(format(as.numeric(tail(des, 1)) * SIout, digits = 17), sep = "\\n")
""",
        encoding="utf-8",
    )
    for idx, (m, y) in enumerate(cases):
        data = tmp_path / f"y{idx}.txt"
        np.savetxt(data, y, fmt="%.17g")
        out = subprocess.run(
            [rengine.rscript_path(), "--vanilla", str(script), str(data), str(m), "9"],
            capture_output=True, text=True, check=True,
        )
        expected = np.array([float(v) for v in out.stdout.split()])
        np.testing.assert_allclose(metrics.naive2_forecast(y, m, 9), expected, rtol=1e-10)


# --------------------------------------------------------------------------- #
# TOST (Furo #05)
# --------------------------------------------------------------------------- #
def test_hodges_lehmann_exact_and_bisection_paths_agree(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(2)
    d = rng.standard_t(3, 301)
    i, j = np.triu_indices(len(d))
    walsh = np.sort((d[i] + d[j]) / 2.0)
    assert inference.hodges_lehmann(d) == pytest.approx(np.median(walsh), abs=1e-12)
    direct_ci = inference.hodges_lehmann_ci(d)
    monkeypatch.setattr(inference, "DIRECT_WALSH_LIMIT", 10)
    assert inference.hodges_lehmann(d) == pytest.approx(np.median(walsh), abs=1e-9)
    for k in (1, 77, len(walsh) // 2, len(walsh)):
        assert inference.walsh_quantile(d, k) == pytest.approx(walsh[k - 1], abs=1e-9)
    assert inference.hodges_lehmann_ci(d) == pytest.approx(direct_ci, abs=1e-9)
    assert direct_ci[0] < inference.hodges_lehmann(d) < direct_ci[1]


def test_tost_declares_equivalence_only_inside_the_margin() -> None:
    rng = np.random.default_rng(3)
    same = rng.normal(0.0, 0.1, 2000)
    for fn in (inference.tost_wilcoxon, inference.tost_paired_mean):
        res = fn(same, margin=0.02)
        assert res["equivalent"] and res["p_value"] < 0.05
        assert -0.02 < res["ci_low"] < res["ci_high"] < 0.02
        shifted = fn(same + 0.05, margin=0.02)
        assert not shifted["equivalent"] and shifted["p_value"] > 0.5
        with pytest.raises(ValueError):
            fn(same, margin=0.0)
    par = inference.tost_paired_mean(same, margin=0.02)
    assert par["p_value"] == pytest.approx(max(par["p_lower"], par["p_upper"]))
    assert par["confidence"] == pytest.approx(0.90)


def test_wilcoxon_tost_is_immune_to_one_extreme_short_series_but_mean_tost_is_not() -> None:
    rng = np.random.default_rng(4)
    delta = rng.normal(0.0, 0.05, 645)  # e.g. M3 Yearly
    delta[48] = 60.0  # one n=14 I(2) blow-up such as Y49
    mean_tost = inference.tost_paired_mean(delta, margin=0.02)
    wil_tost = inference.tost_wilcoxon(delta, margin=0.02)
    assert not mean_tost["equivalent"]
    assert wil_tost["equivalent"] and abs(wil_tost["hodges_lehmann"]) < 0.01
    # The tail decomposition attributes the whole mean shift to that single series.
    tail = mean_tost["tail"]
    assert tail["max_abs_delta"] == pytest.approx(60.0) and tail["max_abs_delta_position"] == 48
    assert tail["mean_contribution_tail"] / mean_tost["estimate"] > 0.95
    assert abs(tail["mean_contribution_core"]) < 0.01
    assert mean_tost["trimmed"]["0.01"]["equivalent"]


# --------------------------------------------------------------------------- #
# MCB / MCS (Furo #03)
# --------------------------------------------------------------------------- #
def _panel_losses(n: int = 3000, seed: int = 6) -> np.ndarray:
    """Two models tied by construction (antisymmetric noise) plus one that is 0.15 worse."""
    rng = np.random.default_rng(seed)
    base = np.abs(rng.normal(1.0, 0.4, n))
    half = rng.normal(0.0, 0.05, n // 2)
    e = np.concatenate([half, -half])  # sum(e) == 0 and exactly n/2 wins for each tied model
    return np.column_stack([base + e, base - e, base + 0.15 + rng.normal(0.0, 0.05, n)])


def test_mcb_ranks_identify_best_group_and_critical_distance() -> None:
    names = ["a", "b", "bad"]
    res = inference.mcb(_panel_losses(), names)
    assert set(res["mcb_ranks"]) == set(names)
    assert sum(res["mcb_ranks"].values()) == pytest.approx(6.0)  # 1 + 2 + 3 per series
    assert res["mcb_ranks"]["bad"] > 2.5
    assert "bad" not in res["not_worse_than_best"] and {"a", "b"} <= set(res["not_worse_than_best"])
    # Nemenyi: q_0.05(3, inf)/sqrt(2) = 2.343
    assert res["critical_distance"] == pytest.approx(2.3437 * np.sqrt(3 * 4 / (6 * 3000)), rel=1e-3)
    assert res["friedman_p_value"] < 1e-10
    two = inference.mcb(_panel_losses()[:, :2], ["a", "b"])
    assert two["friedman_p_value"] is None and len(two["not_worse_than_best"]) == 2
    ties = inference.mcb(np.ones((50, 3)), names)
    assert ties["mcb_ranks"] == {"a": 2.0, "b": 2.0, "bad": 2.0}


def test_mcs_cross_sectional_excludes_inferior_model_with_both_backends() -> None:
    names = ["a", "b", "bad"]
    losses = _panel_losses()
    fast = inference.mcs_cross_sectional(losses, names, seed=1)
    builtin = inference.mcs_cross_sectional(losses, names, seed=1, backend="builtin")
    for res in (fast, builtin):
        assert res["excluded"] == ["bad"] and set(res["included"]) == {"a", "b"}
        assert res["resampling"] == "iid_series" and res["block_length"] == 1
        assert res["mcs_p_values"]["bad"] < 0.01
    assert fast["backend"] == "bankai-fast-mcs" and builtin["backend"] == "builtin-tmax"


def test_mcs_is_invariant_to_the_order_of_unique_id() -> None:
    names = ["a", "b", "bad"]
    losses = _panel_losses(n=1500)
    perm = np.random.default_rng(9).permutation(len(losses))
    sorted_by_loss = losses[np.argsort(losses[:, 0])]  # the most adversarial ordering for block bootstraps
    ref = inference.mcs_cross_sectional(losses, names, seed=3, backend="builtin", n_boot=2000)
    for other in (losses[perm], sorted_by_loss):
        res = inference.mcs_cross_sectional(other, names, seed=3, backend="builtin", n_boot=2000)
        assert res["included"] == ref["included"]
        for name in names:
            assert res["mcs_p_values"][name] == pytest.approx(ref["mcs_p_values"][name], abs=0.06)


def test_mcs_has_no_block_length_on_the_series_axis_and_supports_clusters() -> None:
    names = ["a", "b", "bad"]
    losses = _panel_losses(n=1200)
    with pytest.raises(TypeError):
        inference.mcs_cross_sectional(losses, names, block_length=10)  # type: ignore[call-arg]
    clusters = np.arange(len(losses)) // 12
    res = inference.mcs_cross_sectional(losses, names, clusters=clusters, seed=2)
    assert res["resampling"] == "cluster" and res["n_clusters"] == 100 and res["backend"] == "builtin-tmax"
    assert res["excluded"] == ["bad"]
    with pytest.raises(ValueError):
        inference.mcs_cross_sectional(losses, names, clusters=clusters, backend="fast-mcs")


def test_cluster_bootstrap_widens_uncertainty_under_within_cluster_dependence() -> None:
    rng = np.random.default_rng(12)
    n_clusters, size = 60, 40
    shock = np.repeat(rng.normal(0.0, 0.3, n_clusters), size)  # common shock on the loss differential
    base = np.abs(rng.normal(1.0, 0.2, n_clusters * size))
    losses = np.column_stack([base, base + 0.03 + shock + rng.normal(0, 0.05, len(base))])
    clusters = np.repeat(np.arange(n_clusters), size)
    iid = inference._bootstrap_means(losses, None, 2000, 0)
    clu = inference._bootstrap_means(losses, clusters, 2000, 0)
    sd_iid = np.std(iid[:, 1] - iid[:, 0])
    sd_clu = np.std(clu[:, 1] - clu[:, 0])
    assert sd_clu > 3.0 * sd_iid


def test_temporal_mcs_rejects_short_axes_and_unit_blocks() -> None:
    names = ["a", "b"]
    with pytest.raises(ValueError, match="aligned periods"):
        inference.mcs_temporal(np.ones((18, 2)), names, block_length=4)
    rng = np.random.default_rng(1)
    long = np.abs(rng.normal(1, 1, (300, 2)))
    long[:, 1] += 0.8
    with pytest.raises(ValueError, match="block_length"):
        inference.mcs_temporal(long, names, block_length=1)
    res = inference.mcs_temporal(long, names, block_length=6)
    assert res["included"] == ["a"] and res["resampling"] == "stationary_time"


def test_no_series_level_diebold_mariano_is_exposed() -> None:
    public = [n.lower() for n in dir(inference) if not n.startswith("_")]
    assert not any("diebold" in n or n.startswith("dm_") or "hln" in n for n in public)


# --------------------------------------------------------------------------- #
# Reporting integration
# --------------------------------------------------------------------------- #
def test_same_mode_pairs_never_mix_approximation_modes() -> None:
    methods = ["bankai_exact", "bankai_approx", "sf_exact", "sf_approx", "r_exact", "bankai", "statsforecast"]
    pairs = same_mode_pairs(methods)
    assert ("bankai_exact", "sf_exact") in pairs and ("bankai_exact", "r_exact") in pairs
    assert ("sf_exact", "r_exact") in pairs and ("bankai_approx", "sf_approx") in pairs
    assert ("bankai", "statsforecast") in pairs
    assert ("bankai_exact", "sf_approx") not in pairs and ("bankai_approx", "r_exact") not in pairs


def _series_frame(rng: np.random.Generator, base: np.ndarray, shift: float) -> pd.DataFrame:
    mase = base + shift + rng.normal(0, 0.01, len(base))
    return pd.DataFrame(
        {
            "unique_id": [f"S{i}" for i in range(len(base))],
            "mase": mase,
            "smape": 10 * mase,
            "msis_80": 5 * mase,
            "msis_95": 8 * mase,
        }
    )


def test_panel_inference_blocks_smape_on_vn1_and_reports_all_tests() -> None:
    rng = np.random.default_rng(8)
    base = np.abs(rng.normal(1.0, 0.3, 400))
    frames = {
        "bankai_exact": _series_frame(rng, base, 0.0),
        "sf_exact": _series_frame(rng, base, 0.0),
        "r_exact": _series_frame(rng, base, 0.3),
    }
    cell = panel_inference(frames, "vn1", tost_margin=0.05)
    assert {t["metric"] for t in cell["tost"]} == {"mase"}
    assert cell["tost_wilcoxon_p"]["bankai_exact_vs_sf_exact"] < 0.05
    assert cell["tost_wilcoxon_p"]["bankai_exact_vs_r_exact"] > 0.5
    assert cell["mcb_ranks"]["r_exact"] > cell["mcb_ranks"]["bankai_exact"]
    assert cell["mcs"]["excluded"] == ["r_exact"] and "mcb_msis_95" in cell
    cell_m4 = panel_inference(frames, "m4", tost_margin=0.05)
    assert {t["metric"] for t in cell_m4["tost"]} == {"mase", "smape"}
    assert all("tost_wilcoxon_p" not in t for t in cell_m4["tost"] if t["metric"] == "smape")


def test_report_writes_inference_json_with_required_fields(tmp_path: Path) -> None:
    rng = np.random.default_rng(10)
    base = np.abs(rng.normal(1.0, 0.3, 120))
    specs = {"bankai_exact": (2.0, 100.0, 0.0), "sf_exact": (10.0, 900.0, 0.0), "r_exact": (40.0, 600.0, 0.0)}
    for method, (secs, pss, shift) in specs.items():
        frame = _series_frame(rng, base, shift)
        csv = tmp_path / f"m4_monthly-t4-r1-{method}.series.csv"
        frame.to_csv(csv, index=False)
        engine, mode = {"bankai": "bankai", "sf": "statsforecast", "r": "r"}[method.split("_")[0]], "exact"
        payload = {
            "status": "success", "dataset": "m4_monthly", "threads": 4, "repeat": 1, "method": method,
            "profile": {"horizon": 18, "source": "m4"},
            "dataset_meta": {"n_series": 120},
            "engine": {"engine": engine, "mode": mode, "nmodels": 94},
            "execution": {
                "forecast_seconds": secs, "throughput_series_per_sec": 120 / secs, "peak_tree_rss_mib": 4 * pss,
                "pss_peak_mib": pss, "cgroup_memory_peak_mib": pss + 50,
                "timing": {"prep_seconds": 0.1, "engine_seconds": secs - 0.2, "post_seconds": 0.1},
            },
            "accuracy": {
                "global_smape": 12.0, "n_nan_series": 0, "n_extreme_series": 0, "msis_80": 5.0, "msis_95": 8.0,
                "coverage_80": 0.79, "coverage_95": 0.94, "owa": 0.9,
                "series_smape": {"mean": 12.0, "p50": 11.0, "p95": 30.0, "p99": 50.0},
                "series_mase": {"mean": float(frame["mase"].mean()), "p50": float(frame["mase"].median())},
            },
            "series_metrics_file": str(csv),
        }
        (tmp_path / f"m4_monthly-t4-r1-{method}.json").write_text(json.dumps(payload), encoding="utf-8")

    out = tmp_path / "report"
    df = aggregate(tmp_path, out)
    row = df.set_index("method").loc["bankai_exact"]
    assert row["speedup_vs_sf"] == pytest.approx(5.0) and row["speedup_vs_r"] == pytest.approx(20.0)
    assert row["pss_saving_vs_sf"] == pytest.approx(9.0)
    assert not row["speedup_sub_second"]
    assert row["msis_80"] == pytest.approx(5.0) and row["msis_95"] == pytest.approx(8.0)
    data = json.loads((out / "inference.json").read_text(encoding="utf-8"))
    cell = data["cells"][0]
    assert set(cell["mcb_ranks"]) == set(specs)
    assert "bankai_exact_vs_sf_exact" in cell["tost_wilcoxon_p"]
    assert cell["mcs"]["block_length"] == 1 and cell["mcs"]["resampling"] == "iid_series"
    text = (out / "summary.md").read_text(encoding="utf-8")
    assert "Wilcoxon TOST p" in text and "PSS (MiB)" in text and "MSIS 95" in text
