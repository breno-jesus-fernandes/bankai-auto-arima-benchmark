"""Tests for make replicate-paper LaTeX/PDF export and USD/1k series calculation."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from bankai_arima_benchmark.paper_export import (
    export_paper_artifacts,
    usd_per_1k_series,
    verify_campaign_version_lock,
)


def _write_trial(
    path: Path,
    *,
    dataset: str,
    method: str,
    threads: int,
    repeat: int,
    seconds: float,
    n_series: int,
    pss_mib: float,
    mase: float,
    bankai_version: str = "1.0.0",
) -> None:
    payload = {
        "dataset": dataset,
        "method": method,
        "threads": threads,
        "repeat": repeat,
        "status": "success",
        "timestamp_utc": "2026-12-22T20:30:00+00:00",
        "software": {"bankai_auto_arima": bankai_version, "statsforecast": "2.1.1"},
        "dataset_meta": {"n_series": n_series, "season_length": 12, "horizon": 18},
        "execution": {
            "forecast_seconds": seconds,
            "throughput_series_per_sec": n_series / seconds,
            "peak_tree_pss_mib": pss_mib,
            "peak_tree_rss_mib": pss_mib * 2.0,
            "cgroup_memory_peak_mib": pss_mib * 1.1,
        },
        "accuracy": {
            "mean_mase": mase,
            "global_smape": 12.5,
            "mean_msis_80": 4.2,
            "mean_msis_95": 6.1,
            "coverage_80": 0.79,
            "coverage_95": 0.94,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_usd_per_1k_series_matches_formula() -> None:
    # 3600s on c7a.8xlarge ($1.6429/h) for 1000 series == $1.6429 per 1k series
    assert abs(usd_per_1k_series(3600.0, 1000, "c7a.8xlarge") - 1.6429) < 1e-6
    assert abs(usd_per_1k_series(1800.0, 2000, "c7g.8xlarge") - 0.29) < 1e-6


def test_verify_campaign_version_lock_flags_mismatch(tmp_path: Path) -> None:
    _write_trial(tmp_path / "a.json", dataset="m3_monthly", method="bankai_exact", threads=32, repeat=1, seconds=2.0, n_series=1428, pss_mib=80.0, mase=0.86, bankai_version="1.0.0")
    ok = verify_campaign_version_lock(tmp_path, expected_version="1.0.0")
    assert ok["all_locked"] is True

    _write_trial(tmp_path / "b.json", dataset="m3_monthly", method="bankai_exact", threads=32, repeat=2, seconds=2.1, n_series=1428, pss_mib=80.0, mase=0.86, bankai_version="0.2.0a7")
    bad = verify_campaign_version_lock(tmp_path, expected_version="1.0.0")
    assert bad["all_locked"] is False
    assert "0.2.0a7" in bad["versions_found"]


def test_export_paper_artifacts_generates_tex_and_pdf(tmp_path: Path) -> None:
    ver = tmp_path / "verification"
    amd = ver / "campaign-v100" / "amd32"
    for rep in (1, 2, 3):
        _write_trial(amd / f"bk_{rep}.json", dataset="m3_monthly", method="bankai_exact", threads=32, repeat=rep, seconds=2.0 + 0.1 * rep, n_series=1428, pss_mib=90.0, mase=0.867)
        _write_trial(amd / f"bka_{rep}.json", dataset="m3_monthly", method="bankai_approx", threads=32, repeat=rep, seconds=1.1 + 0.05 * rep, n_series=1428, pss_mib=85.0, mase=0.871)
        _write_trial(amd / f"sf_{rep}.json", dataset="m3_monthly", method="sf_exact", threads=32, repeat=rep, seconds=18.0 + 0.5 * rep, n_series=1428, pss_mib=560.0, mase=0.872)
        _write_trial(amd / f"r_{rep}.json", dataset="m3_monthly", method="r_exact", threads=32, repeat=rep, seconds=24.0 + 0.5 * rep, n_series=1428, pss_mib=4800.0, mase=0.868)

    edge = ver / "campaign-v100" / "edge_cases"
    edge.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"category": "constant", "method": "bankai_exact", "n_cases": 4, "ok": 4, "exception": 0, "nan_or_inf": 0, "explosion": 0, "ok_rate": 1.0},
            {"category": "OVERALL", "method": "bankai_exact", "n_cases": 4, "ok": 4, "exception": 0, "nan_or_inf": 0, "explosion": 0, "ok_rate": 1.0},
        ]
    ).to_csv(edge / "edge_cases_summary.csv", index=False)

    out = tmp_path / "paper_artifacts"
    manifest = export_paper_artifacts(verification_dir=ver, output_dir=out, expected_version="1.0.0")
    assert manifest["version_lock"]["all_locked"] is True
    assert (out / "tables" / "tab_main_speed_memory.tex").exists()
    assert (out / "tables" / "tab_accuracy_equivalence.tex").exists()
    assert (out / "tables" / "tab_edge_cases.tex").exists()
    assert (out / "manifest_replicate_paper.json").exists()
    tex = (out / "tables" / "tab_main_speed_memory.tex").read_text(encoding="utf-8")
    assert "m3\\_monthly" in tex
    assert "\\toprule" in tex
