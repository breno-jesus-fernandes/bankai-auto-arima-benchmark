"""Validate that a smoke run carries the evidence fields required by the protocol.

Usage: python scripts/check_smoke_evidence.py <results_dir> <report_dir>
           [--expect-r 4.6.1] [--expect-forecast 9.1.0]
Standard library only, so it runs outside the benchmark environment.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REQUIRED_ENGINES = {"bankai", "statsforecast", "r"}


def main(results_dir: str, report_dir: str, expect_r: str | None = None, expect_forecast: str | None = None) -> int:
    errors: list[str] = []
    engines: set[str] = set()
    trials = sorted(p for p in Path(results_dir).glob("*.json") if p.name != "fail_fast.json")
    if not trials:
        errors.append(f"no trial JSON found in {results_dir}")
    for path in trials:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("status") != "success":
            errors.append(f"{path.name}: status={data.get('status')} error={data.get('error')}")
            continue
        engines.add(data["engine"]["engine"])
        execution, accuracy = data["execution"], data["accuracy"]
        if not isinstance(execution.get("pss_peak_mib"), (int, float)) or execution["pss_peak_mib"] <= 0:
            errors.append(f"{path.name}: missing execution.pss_peak_mib")
        for key in ("msis_80", "msis_95"):
            if not isinstance(accuracy.get(key), (int, float)):
                errors.append(f"{path.name}: missing accuracy.{key}")
        if accuracy.get("n_nan_series", 0) != 0:
            errors.append(f"{path.name}: {accuracy['n_nan_series']} series with NaN forecasts")
        if data["engine"].get("stepwise") is not True:
            errors.append(f"{path.name}: stepwise is not TRUE")
        if data["engine"]["engine"] == "r":
            meta = data["engine"]["meta"]
            if meta.get("inner_parallel") is not False:
                errors.append(f"{path.name}: R worker used auto.arima(parallel = TRUE)")
            if expect_r and meta.get("r_version") != expect_r:
                errors.append(f"{path.name}: R {meta.get('r_version')} != expected {expect_r}")
            if expect_forecast and meta.get("forecast_version") != expect_forecast:
                errors.append(f"{path.name}: forecast {meta.get('forecast_version')} != expected {expect_forecast}")
    if engines != REQUIRED_ENGINES:
        errors.append(f"engines covered: {sorted(engines)}; expected {sorted(REQUIRED_ENGINES)}")

    inference_path = Path(report_dir) / "inference.json"
    if not inference_path.exists():
        errors.append(f"{inference_path} not found")
    else:
        for cell in json.loads(inference_path.read_text(encoding="utf-8"))["cells"]:
            tag = f"{cell.get('dataset')} t={cell.get('threads')}"
            if not cell.get("tost_wilcoxon_p"):
                errors.append(f"{tag}: missing tost_wilcoxon_p")
            if not cell.get("mcb_ranks"):
                errors.append(f"{tag}: missing mcb_ranks")
            if cell.get("mcs", {}).get("block_length") != 1:
                errors.append(f"{tag}: MCS is not cross-sectional (block length 1)")

    for line in errors:
        print(f"FAIL: {line}")
    if not errors:
        print(f"OK: {len(trials)} trials, engines {sorted(engines)}, evidence fields present")
    return 1 if errors else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results_dir")
    parser.add_argument("report_dir")
    parser.add_argument("--expect-r", default=None, help="Required R version of the R engine trials.")
    parser.add_argument("--expect-forecast", default=None, help="Required forecast package version.")
    cli = parser.parse_args()
    sys.exit(main(cli.results_dir, cli.report_dir, cli.expect_r, cli.expect_forecast))
