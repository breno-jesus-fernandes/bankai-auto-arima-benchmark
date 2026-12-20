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


def _load_m1_tsf(group: str, raw_dir: Path) -> pd.DataFrame:
    """Download and parse Monash M1 Competition .tsf archives from Zenodo."""
    import urllib.request
    import zipfile

    urls = {
        "Monthly": ("4656159", "m1_monthly_dataset.zip"),
        "Quarterly": ("4656154", "m1_quarterly_dataset.zip"),
        "Yearly": ("4656193", "m1_yearly_dataset.zip"),
    }
    if group not in urls:
        raise ValueError(f"Unsupported M1 group: {group!r}")
    record_id, filename = urls[group]
    m1_dir = raw_dir / "m1"
    m1_dir.mkdir(parents=True, exist_ok=True)
    zip_path = m1_dir / filename
    if not zip_path.exists():
        url = f"https://zenodo.org/records/{record_id}/files/{filename}?download=1"
        urllib.request.urlretrieve(url, zip_path)

    uids: list[str] = []
    ds_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    with zipfile.ZipFile(zip_path) as zf:
        tsf_name = next(name for name in zf.namelist() if name.endswith(".tsf"))
        in_data = False
        with zf.open(tsf_name) as fh:
            for raw_line in fh:
                line = raw_line.decode("latin-1").strip()
                if not line or line.startswith("#"):
                    continue
                if not in_data:
                    if line.lower() == "@data":
                        in_data = True
                    continue
                parts = line.split(":")
                if len(parts) < 2:
                    continue
                uid = parts[0].strip()
                raw_vals = parts[-1].split(",")
                vals = np.array(
                    [np.nan if v.strip() in ("", "?") else float(v) for v in raw_vals],
                    dtype=np.float64,
                )
                n = len(vals)
                uids.extend([uid] * n)
                ds_list.append(np.arange(1, n + 1, dtype=np.int64))
                y_list.append(vals)

    return pd.DataFrame(
        {
            "unique_id": uids,
            "ds": np.concatenate(ds_list),
            "y": np.concatenate(y_list),
        }
    )


def _load_m4_csv(raw_dir: Path, group: str) -> pd.DataFrame:
    """Read the official M4 train/test CSVs exactly as ``datasetsforecast.m4.M4.load`` does."""
    path = raw_dir / "m4" / "datasets"
    train_file, test_file = path / f"{group}-train.csv", path / f"{group}-test.csv"
    if not (train_file.exists() and test_file.exists()):
        raise FileNotFoundError(f"M4 {group} CSVs not found under {path}")

    def read_and_melt(file: Path) -> pd.DataFrame:
        frame = pd.read_csv(file)
        frame.columns = ["unique_id"] + list(range(1, frame.shape[1]))
        return pd.melt(frame, id_vars=["unique_id"], var_name="ds", value_name="y").dropna()

    df_train, df_test = read_and_melt(train_file), read_and_melt(test_file)
    len_train = df_train.groupby("unique_id").agg({"ds": "max"}).reset_index()
    len_train.columns = ["unique_id", "len_serie"]
    df_test = df_test.merge(len_train, on=["unique_id"])
    df_test["ds"] = df_test["ds"] + df_test["len_serie"]
    df_test = df_test.drop("len_serie", axis=1)
    return pd.concat([df_train, df_test]).sort_values(["unique_id", "ds"]).reset_index(drop=True)


def _load_raw(profile: DatasetProfile, raw_dir: Path) -> pd.DataFrame:
    raw_dir.mkdir(parents=True, exist_ok=True)
    if profile.source == "m1":
        df = _load_m1_tsf(profile.group, raw_dir)
    elif profile.source == "m3":
        from datasetsforecast.m3 import M3

        df, *_ = M3.load(directory=str(raw_dir), group=profile.group)
    elif profile.source == "m4":
        from datasetsforecast.m4 import M4

        try:
            df, *_ = M4.load(directory=str(raw_dir), group=profile.group)
        except Exception:
            # M4.load also fetches the Naive2 submission archive, which this benchmark
            # never reads. When only that download fails, use the train/test CSVs.
            df = _load_m4_csv(raw_dir, profile.group)
        df["ds"] = df["ds"].astype(int)
    elif profile.source == "m5":
        from datasetsforecast.m5 import M5

        df, _, _ = M5.load(directory=str(raw_dir), cache=True)
        df["ds"] = pd.to_datetime(df["ds"])
        df["unique_id"] = df["unique_id"].astype(str)
    elif profile.source == "hierarchical":
        from datasetsforecast.hierarchical import HierarchicalData

        df, _, _ = HierarchicalData.load(directory=str(raw_dir), group=profile.group)
        df["ds"] = pd.to_datetime(df["ds"])
    elif profile.source == "vn1":
        import urllib.request

        vn1_dir = raw_dir / "vn1"
        vn1_dir.mkdir(parents=True, exist_ok=True)
        p0_path = vn1_dir / "phase0_sales.csv"
        p1_path = vn1_dir / "phase1_sales.csv"
        base_url = "https://raw.githubusercontent.com/jrodenberg0/vn1_fcst/main"
        if not p0_path.exists():
            urllib.request.urlretrieve(f"{base_url}/Phase%200%20-%20Sales.csv", p0_path)
        if not p1_path.exists():
            urllib.request.urlretrieve(f"{base_url}/Phase%201%20-%20Sales.csv", p1_path)
        p0 = pd.read_csv(p0_path)
        p1 = pd.read_csv(p1_path)
        id_cols = ["Client", "Warehouse", "Product"]
        p0["unique_id"] = p0[id_cols].astype(str).agg("_".join, axis=1)
        p1["unique_id"] = p1[id_cols].astype(str).agg("_".join, axis=1)
        p0_dates = [c for c in p0.columns if c not in id_cols + ["unique_id"]]
        p1_dates = [c for c in p1.columns if c not in id_cols + ["unique_id"]]
        combined = pd.concat(
            [
                p0.melt(id_vars=["unique_id"], value_vars=p0_dates, var_name="ds", value_name="y"),
                p1.melt(id_vars=["unique_id"], value_vars=p1_dates, var_name="ds", value_name="y"),
            ],
            ignore_index=True,
        )
        combined["ds"] = pd.to_datetime(combined["ds"])
        df = combined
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
