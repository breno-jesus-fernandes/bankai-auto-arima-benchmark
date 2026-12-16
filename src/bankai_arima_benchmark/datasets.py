"""Deterministic loading, splitting, hashing, and caching of Foresight datasets."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import DatasetProfile, atomic_json, get_profile


@dataclass
class PreparedDataset:
    profile: DatasetProfile
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    n_series: int
    n_train_rows: int
    n_test_rows: int
    train_hash: str
    test_hash: str
    max_series_applied: int | None
    seed: int | None


def _hash_df(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(str(len(df)).encode("utf-8"))
    h.update(df["unique_id"].astype(str).str.cat(sep="\n").encode("utf-8"))
    y_arr = np.ascontiguousarray(df["y"].to_numpy(dtype=np.float64))
    h.update(y_arr.tobytes())
    return h.hexdigest()


def _load_raw(profile: DatasetProfile, raw_dir: Path) -> pd.DataFrame:
    raw_dir.mkdir(parents=True, exist_ok=True)
    if profile.source == "m3":
        from datasetsforecast.m3 import M3

        df, *_ = M3.load(directory=str(raw_dir), group=profile.group)
    elif profile.source == "m4":
        from datasetsforecast.m4 import M4

        df, *_ = M4.load(directory=str(raw_dir), group=profile.group)
        df["ds"] = df["ds"].astype(int)
    elif profile.source == "hierarchical":
        from datasetsforecast.hierarchical import HierarchicalData

        df, _, _ = HierarchicalData.load(directory=str(raw_dir), group=profile.group)
        df["ds"] = pd.to_datetime(df["ds"])
    else:
        raise ValueError(f"Unsupported dataset source: {profile.source!r}")
    return df[["unique_id", "ds", "y"]].dropna().copy()


def split_train_test(
    df: pd.DataFrame,
    horizon: int,
    min_train_len: int,
    max_series: int | None = None,
    seed: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministically filter valid series, optionally sample, and split train/test."""
    df = df[["unique_id", "ds", "y"]].dropna().sort_values(["unique_id", "ds"], kind="mergesort")

    # Filter series with enough observations for train + test.
    counts = df.groupby("unique_id", sort=False).size()
    valid_uids = counts[counts >= horizon + min_train_len].index.to_numpy()

    if max_series is not None and len(valid_uids) > max_series:
        if seed is not None:
            rng = np.random.default_rng(seed)
            chosen_idx = np.sort(rng.choice(len(valid_uids), size=max_series, replace=False))
            valid_uids = valid_uids[chosen_idx]
        else:
            valid_uids = valid_uids[:max_series]

    sub = df[df["unique_id"].isin(valid_uids)].copy()
    sub = sub.sort_values(["unique_id", "ds"], kind="mergesort").reset_index(drop=True)

    # Vectorized train/test split: last `horizon` rows per unique_id are test.
    pos_from_end = sub.groupby("unique_id", sort=False).cumcount(ascending=False)
    is_test = pos_from_end < horizon
    train_df = sub.loc[~is_test].reset_index(drop=True)
    test_df = sub.loc[is_test].reset_index(drop=True)
    train_df["y"] = train_df["y"].astype(np.float64)
    test_df["y"] = test_df["y"].astype(np.float64)
    return train_df, test_df


def cache_key(profile_name: str, max_series: int | None, seed: int | None) -> str:
    ms = "full" if max_series is None else f"n{max_series}"
    sd = "first" if seed is None else f"seed{seed}"
    return f"{profile_name}-{ms}-{sd}"


def prepare_dataset(
    profile_name: str,
    cache_dir: str | Path,
    *,
    max_series_override: int | None = None,
    seed: int | None = None,
) -> Path:
    """Prepare and cache a dataset split on disk so every worker loads identical bytes."""
    profile = get_profile(profile_name)
    effective_max = max_series_override if max_series_override is not None else profile.max_series
    root = Path(cache_dir)
    bundle_dir = root / "prepared" / cache_key(profile.name, effective_max, seed)
    manifest_path = bundle_dir / "manifest.json"
    if manifest_path.exists():
        return bundle_dir

    raw_df = _load_raw(profile, root / "raw")
    train_df, test_df = split_train_test(
        raw_df,
        horizon=profile.horizon,
        min_train_len=profile.min_train_len,
        max_series=effective_max,
        seed=seed,
    )
    bundle_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_pickle(bundle_dir / "train.pkl")
    test_df.to_pickle(bundle_dir / "test.pkl")

    meta: dict[str, Any] = {
        "profile": profile.to_dict(),
        "max_series_applied": effective_max,
        "seed": seed,
        "n_series": int(train_df["unique_id"].nunique()),
        "n_train_rows": int(len(train_df)),
        "n_test_rows": int(len(test_df)),
        "train_hash": _hash_df(train_df),
        "test_hash": _hash_df(test_df),
    }
    atomic_json(manifest_path, meta)
    return bundle_dir


def load_prepared(bundle_dir: str | Path) -> PreparedDataset:
    path = Path(bundle_dir)
    meta = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    profile = DatasetProfile(**meta["profile"])
    train_df = pd.read_pickle(path / "train.pkl")
    test_df = pd.read_pickle(path / "test.pkl")
    return PreparedDataset(
        profile=profile,
        train_df=train_df,
        test_df=test_df,
        n_series=int(meta["n_series"]),
        n_train_rows=int(meta["n_train_rows"]),
        n_test_rows=int(meta["n_test_rows"]),
        train_hash=str(meta["train_hash"]),
        test_hash=str(meta["test_hash"]),
        max_series_applied=meta["max_series_applied"],
        seed=meta["seed"],
    )
