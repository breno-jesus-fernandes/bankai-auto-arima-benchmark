"""Protocol constants, dataset profiles, AWS instance specs, and utilities."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Any

PROTOCOL = "arima-foresight-v2"
SCHEMA_VERSION = 2
# Legacy default pair; the full list of engine profiles lives in engines.ENGINE_PROFILES.
METHODS = ("bankai", "statsforecast")

# AMD EPYC (x86_64, SMT off) and AWS Graviton3 (ARM64, 1 vCPU = 1 physical core).
# ECS memory leaves headroom for Amazon Linux 2023 + ECS agent.
INSTANCES: dict[str, dict[str, Any]] = {
    "c7a.4xlarge": {
        "instance_type": "c7a.4xlarge",
        "arch": "X86_64",
        "physical_cores": 16,
        "threads_per_core": 1,
        "cpu": 16384,
        "memory": 28672,
        "memory_gib": 32,
        "hour_usd": 0.8214,
    },
    "c7a.8xlarge": {
        "instance_type": "c7a.8xlarge",
        "arch": "X86_64",
        "physical_cores": 32,
        "threads_per_core": 1,
        "cpu": 32768,
        "memory": 59392,
        "memory_gib": 64,
        "hour_usd": 1.6429,
    },
    "c7a.16xlarge": {
        "instance_type": "c7a.16xlarge",
        "arch": "X86_64",
        "physical_cores": 64,
        "threads_per_core": 1,
        "cpu": 65536,
        "memory": 122880,
        "memory_gib": 128,
        "hour_usd": 3.2858,
    },
    "c7g.4xlarge": {
        "instance_type": "c7g.4xlarge",
        "arch": "ARM64",
        "physical_cores": 16,
        "threads_per_core": 1,
        "cpu": 16384,
        "memory": 28672,
        "memory_gib": 32,
        "hour_usd": 0.5800,
    },
    "c7g.8xlarge": {
        "instance_type": "c7g.8xlarge",
        "arch": "ARM64",
        "physical_cores": 32,
        "threads_per_core": 1,
        "cpu": 32768,
        "memory": 59392,
        "memory_gib": 64,
        "hour_usd": 1.1600,
    },
}

DEFAULT_INSTANCE = "c7a.4xlarge"


@dataclass(frozen=True)
class DatasetProfile:
    name: str
    source: str  # "m1" | "m3" | "m4" | "m5" | "hierarchical" | "vn1"
    group: str
    season_length: int
    freq: str | int
    horizon: int
    max_series: int | None = None
    min_train_len: int = 12

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PROFILES: dict[str, DatasetProfile] = {
    "m1_monthly": DatasetProfile(
        name="m1_monthly",
        source="m1",
        group="Monthly",
        season_length=12,
        freq=1,
        horizon=18,
        max_series=None,
        min_train_len=24,
    ),
    "m1_quarterly": DatasetProfile(
        name="m1_quarterly",
        source="m1",
        group="Quarterly",
        season_length=4,
        freq=1,
        horizon=8,
        max_series=None,
        min_train_len=12,
    ),
    "m1_yearly": DatasetProfile(
        name="m1_yearly",
        source="m1",
        group="Yearly",
        season_length=1,
        freq=1,
        horizon=6,
        max_series=None,
        min_train_len=8,
    ),
    "m3_monthly": DatasetProfile(
        name="m3_monthly",
        source="m3",
        group="Monthly",
        season_length=12,
        freq="MS",
        horizon=18,
        max_series=None,
        min_train_len=24,
    ),
    "m3_quarterly": DatasetProfile(
        name="m3_quarterly",
        source="m3",
        group="Quarterly",
        season_length=4,
        freq="QS",
        horizon=8,
        max_series=None,
        min_train_len=12,
    ),
    "m3_yearly": DatasetProfile(
        name="m3_yearly",
        source="m3",
        group="Yearly",
        season_length=1,
        freq="YS",
        horizon=6,
        max_series=None,
        min_train_len=12,
    ),
    "m4_monthly_500": DatasetProfile(
        name="m4_monthly_500",
        source="m4",
        group="Monthly",
        season_length=12,
        freq=1,
        horizon=18,
        max_series=500,
        min_train_len=24,
    ),
    "m4_monthly_2k": DatasetProfile(
        name="m4_monthly_2k",
        source="m4",
        group="Monthly",
        season_length=12,
        freq=1,
        horizon=18,
        max_series=2000,
        min_train_len=24,
    ),
    "m4_monthly_5k": DatasetProfile(
        name="m4_monthly_5k",
        source="m4",
        group="Monthly",
        season_length=12,
        freq=1,
        horizon=18,
        max_series=5000,
        min_train_len=24,
    ),
    "m4_monthly_15k": DatasetProfile(
        name="m4_monthly_15k",
        source="m4",
        group="Monthly",
        season_length=12,
        freq=1,
        horizon=18,
        max_series=15000,
        min_train_len=24,
    ),
    "m4_monthly": DatasetProfile(
        name="m4_monthly",
        source="m4",
        group="Monthly",
        season_length=12,
        freq=1,
        horizon=18,
        max_series=None,
        min_train_len=24,
    ),
    "m4_quarterly_5k": DatasetProfile(
        name="m4_quarterly_5k",
        source="m4",
        group="Quarterly",
        season_length=4,
        freq=1,
        horizon=8,
        max_series=5000,
        min_train_len=12,
    ),
    "m4_quarterly_15k": DatasetProfile(
        name="m4_quarterly_15k",
        source="m4",
        group="Quarterly",
        season_length=4,
        freq=1,
        horizon=8,
        max_series=15000,
        min_train_len=12,
    ),
    "m4_quarterly": DatasetProfile(
        name="m4_quarterly",
        source="m4",
        group="Quarterly",
        season_length=4,
        freq=1,
        horizon=8,
        max_series=None,
        min_train_len=12,
    ),
    "m5_1k": DatasetProfile(
        name="m5_1k",
        source="m5",
        group="M5",
        season_length=7,
        freq="D",
        horizon=28,
        max_series=1000,
        min_train_len=28,
    ),
    "m5": DatasetProfile(
        name="m5",
        source="m5",
        group="M5",
        season_length=7,
        freq="D",
        horizon=28,
        max_series=None,
        min_train_len=28,
    ),
    "tourism_small": DatasetProfile(
        name="tourism_small",
        source="hierarchical",
        group="TourismSmall",
        season_length=12,
        freq="MS",
        horizon=12,
        max_series=None,
        min_train_len=24,
    ),
    "tourism_large": DatasetProfile(
        name="tourism_large",
        source="hierarchical",
        group="TourismLarge",
        season_length=12,
        freq="MS",
        horizon=12,
        max_series=None,
        min_train_len=24,
    ),
    "vn1_1k": DatasetProfile(
        name="vn1_1k",
        source="vn1",
        group="Phase0-1",
        season_length=52,
        freq="W-MON",
        horizon=13,
        max_series=1000,
        min_train_len=104,
    ),
    "vn1": DatasetProfile(
        name="vn1",
        source="vn1",
        group="Phase0-1",
        season_length=52,
        freq="W-MON",
        horizon=13,
        max_series=None,
        min_train_len=104,
    ),
}


def get_profile(name: str) -> DatasetProfile:
    if name not in PROFILES:
        valid = ", ".join(sorted(PROFILES))
        raise ValueError(f"Unknown dataset profile {name!r}; expected one of: {valid}")
    return PROFILES[name]


def atomic_json(path: str | Path, payload: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return target


def source_hash() -> str:
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()
