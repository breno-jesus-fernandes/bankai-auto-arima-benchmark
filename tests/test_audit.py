"""Tests for the triple differencing/order audit (Etapa 3.1)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bankai_arima_benchmark import audit, rengine


def _table() -> pd.DataFrame:
    rows = []
    # (r, statsforecast, bankai) as (p, d, q, P, D, Q, constant)
    cases = [
        ((0, 0, 0, 0, 0, 0, 1), (0, 0, 0, 0, 0, 0, 1), (0, 0, 0, 0, 1, 0, 0)),
        ((1, 1, 0, 0, 0, 0, 0), (1, 1, 0, 0, 0, 0, 0), (1, 1, 0, 0, 0, 0, 0)),
        ((0, 1, 1, 0, 1, 1, 0), (0, 0, 1, 0, 1, 1, 0), (0, 1, 1, 0, 1, 1, 0)),
        ((2, 0, 0, 0, 0, 0, 1), (1, 0, 0, 0, 0, 0, 1), (2, 0, 0, 0, 0, 0, 1)),
    ]
    for i, engines in enumerate(cases):
        row = {"dataset": "demo", "unique_id": f"S{i}", "n": 40}
        for name, vals in zip(("r", "statsforecast", "bankai"), engines):
            for col, v in zip((*audit.ORDER_COLS, "constant"), vals):
                row[f"{col}_{name}"] = v
            row[f"ndiffs_{name}"] = vals[1]
            row[f"nsdiffs_{name}"] = vals[4]
            row[f"aicc_{name}"] = 100.0 + i
        rows.append(row)
    return pd.DataFrame(rows)


def test_agreement_is_measured_against_r() -> None:
    agg = audit.agreement(_table()).set_index("engine")
    sf, bk = agg.loc["statsforecast"], agg.loc["bankai"]
    assert sf["n_series"] == 4
    assert sf["D_match"] == pytest.approx(1.0) and sf["d_match"] == pytest.approx(0.75)
    assert sf["d_and_D_match"] == pytest.approx(0.75) and sf["full_order_match"] == pytest.approx(0.5)
    assert bk["D_match"] == pytest.approx(0.75) and bk["d_match"] == pytest.approx(1.0)
    assert bk["full_order_match"] == pytest.approx(0.75)


def test_order_string_and_markdown_mark_missing_series() -> None:
    table = _table()
    assert audit.order_string(table.iloc[0], "r") == "(0,0,0)+c"
    assert audit.order_string(table.iloc[0], "bankai") == "(0,0,0)(0,1,0)"
    assert audit.order_string(table.iloc[2], "r") == "(0,1,1)(0,1,1)"
    broken = table.iloc[1].copy()
    broken["p_bankai"] = np.nan
    assert audit.order_string(broken, "bankai") == "failed"
    text = audit.render_markdown(table, {"r_version": "x"}, {"demo": ["S0"], "m3_yearly": ["Y49"]})
    assert "| demo | S0 | 40 | `r` | 0 | 0 | (0,0,0)+c |" in text
    assert "| m3_yearly | Y49 | — | — | — | — | series not available | — |" in text
    assert "## Agreement with R" in text


def _seasonal(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 100.0 + 30.0 * np.sin(2 * np.pi * np.arange(1, n + 1) / 12) + rng.normal(0.0, 1.0, n)


def test_python_engines_return_complete_rows() -> None:
    y = _seasonal(60)
    for fn in (audit.audit_bankai, audit.audit_statsforecast):
        row = fn(y, 12)
        assert set(row) == {"ndiffs", "nsdiffs", "constant", "aicc", *audit.ORDER_COLS}
        assert row["D"] in (0, 1) and np.isfinite(row["aicc"])


@pytest.mark.skipif(rengine.rscript_path() is None, reason="Rscript not installed")
def test_r_reference_uses_no_seasonal_difference_when_n_is_at_most_two_periods(tmp_path: Path) -> None:
    # forecast::nsdiffs relies on stl(), which rejects series with n <= 2 * period;
    # R then falls back to D = 0. This is the reference behaviour for 24 monthly points.
    series = [_seasonal(24), _seasonal(36)]
    out, meta = audit.audit_r(series, 12, threads=1, work_dir=tmp_path)
    assert meta["forecast_version"]
    assert out.loc[0, "nsdiffs"] == 0 and out.loc[0, "D"] == 0
    assert out.loc[1, "nsdiffs"] == 1 and out.loc[1, "D"] == 1
    assert out[["p", "d", "q", "aicc"]].notna().all().all()
    # statsforecast reproduces the guard inside its search; its standalone test does not.
    assert audit.audit_statsforecast(series[0], 12)["D"] == 0
