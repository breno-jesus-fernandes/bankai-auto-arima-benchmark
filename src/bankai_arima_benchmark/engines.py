"""Engine profiles and staged execution for the three AutoARIMA engines.

Every profile pairs an engine (``bankai``, ``statsforecast`` or ``r``) with an
explicit approximation mode so that comparisons are made under algorithmic
equality:

* ``*_exact``  -> ``approximation=False`` (exact MLE during the search)
* ``*_approx`` -> ``approximation=True``  (CSS screening + exact refit)
* ``*_auto``   -> ``approximation=None``  (each library's own length/period rule)

Each run is split into three timed stages so data conversion is never mixed
with the numerical work: ``prep`` (DataFrame -> arrays), ``engine`` (pure
fit + forecast) and ``post`` (arrays -> DataFrame).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Any

PRED_COL = "AutoARIMA"
DEFAULT_LEVELS: tuple[float, ...] = (80.0, 95.0)
DEFAULT_NMODELS = 94


@dataclass(frozen=True)
class EngineProfile:
    name: str
    engine: str  # "bankai" | "statsforecast" | "r"
    approximation: bool | None

    @property
    def mode(self) -> str:
        if self.approximation is None:
            return "auto"
        return "approx" if self.approximation else "exact"

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "mode": self.mode}


def _build_profiles() -> dict[str, EngineProfile]:
    profiles: dict[str, EngineProfile] = {}
    for prefix, engine in (("bankai", "bankai"), ("sf", "statsforecast"), ("r", "r")):
        for mode, approximation in (("exact", False), ("approx", True), ("auto", None)):
            name = f"{prefix}_{mode}"
            profiles[name] = EngineProfile(name=name, engine=engine, approximation=approximation)
    # Legacy names keep each library's out-of-the-box default (bankai: None,
    # statsforecast wrapper: False) so earlier campaigns remain reproducible.
    profiles["bankai"] = EngineProfile(name="bankai", engine="bankai", approximation=None)
    profiles["statsforecast"] = EngineProfile(name="statsforecast", engine="statsforecast", approximation=False)
    return profiles


ENGINE_PROFILES: dict[str, EngineProfile] = _build_profiles()
LEGACY_METHODS = ("bankai", "statsforecast")
ENGINES = ("bankai", "statsforecast", "r")


def get_engine_profile(name: str) -> EngineProfile:
    if name not in ENGINE_PROFILES:
        valid = ", ".join(sorted(ENGINE_PROFILES))
        raise ValueError(f"Unknown engine profile {name!r}; expected one of: {valid}")
    return ENGINE_PROFILES[name]


def matched_profile(name: str, engine: str) -> str | None:
    """Name of the profile of ``engine`` with the same approximation mode as ``name``."""
    profile = get_engine_profile(name)
    if name in LEGACY_METHODS:
        return engine if engine in LEGACY_METHODS else None
    prefix = {"bankai": "bankai", "statsforecast": "sf", "r": "r"}[engine]
    return f"{prefix}_{profile.mode}"


def normalize_levels(levels: Any) -> tuple[float, ...]:
    if levels is None:
        return ()
    out = tuple(sorted({float(v) for v in levels}))
    for value in out:
        if not 0.0 < value < 100.0:
            raise ValueError(f"Prediction interval level must be in (0, 100), got {value}")
    return out


def level_tag(level: float) -> str:
    level = float(level)
    return str(int(level)) if level.is_integer() else str(level)


def interval_columns(level: float, pred_col: str = PRED_COL) -> tuple[str, str]:
    tag = level_tag(level)
    return f"{pred_col}-lo-{tag}", f"{pred_col}-hi-{tag}"


def _timing(prep: float, engine: float, post: float, **extra: float) -> dict[str, float]:
    return {
        "prep_seconds": prep,
        "engine_seconds": engine,
        "post_seconds": post,
        "end_to_end_seconds": prep + engine + post,
        **extra,
    }


def _tiny_frame(season_length: int) -> Any:
    import numpy as np
    import pandas as pd

    n = max(36, 3 * season_length)
    return pd.DataFrame(
        {
            "unique_id": ["warmup"] * n,
            "ds": np.arange(1, n + 1),
            "y": np.linspace(10.0, 30.0, n) + np.sin(np.arange(n)),
        }
    )


def warmup(profile: EngineProfile, season_length: int, levels: tuple[float, ...] = ()) -> float:
    """Explicit, untimed warmup. R warms up inside its own process (see rengine)."""
    if profile.engine == "r":
        return 0.0
    t0 = time.perf_counter()
    tiny = _tiny_frame(season_length)
    level = list(levels) or None
    if profile.engine == "bankai":
        from bankai_auto_arima import AutoARIMA as BankaiAutoARIMA
        from bankai_auto_arima import StatsForecast as BankaiSF

        model = BankaiAutoARIMA(season_length=season_length, approximation=profile.approximation)
        BankaiSF(models=[model], freq=1, n_jobs=1).forecast(df=tiny, h=4, level=level)
    else:
        from statsforecast import StatsForecast as NixtlaSF
        from statsforecast.models import AutoARIMA as NixtlaAutoARIMA

        # Compiles the Numba kernels of both the exact and the CSS code paths.
        model = NixtlaAutoARIMA(season_length=season_length, approximation=profile.approximation)
        NixtlaSF(models=[model], freq=1, n_jobs=1).forecast(df=tiny, h=4, level=level)
    return time.perf_counter() - t0


def _run_bankai(profile, train_df, season_length, freq, horizon, threads, levels, nmodels):
    import numpy as np
    import pandas as pd
    from bankai_auto_arima._native import auto_arima_panel_fit_predict
    from bankai_auto_arima.core import _generate_future_ds, _prepare_panel
    from bankai_auto_arima.models import AutoARIMA as BankaiAutoARIMA

    model = BankaiAutoARIMA(season_length=season_length, approximation=profile.approximation, nmodels=nmodels)

    t0 = time.perf_counter()
    y_flat, indptr, uids, last_ds = _prepare_panel(train_df, "unique_id", "ds", "y")
    uid_rep = np.repeat(uids, horizon)
    ds_future = _generate_future_ds(last_ds, horizon, freq)
    t_prep = time.perf_counter() - t0

    t0 = time.perf_counter()
    out = auto_arima_panel_fit_predict(
        y_flat,
        indptr,
        horizon,
        levels=list(levels),
        return_fitted=False,
        n_jobs=threads,
        **model._rust_kwargs(),
    )
    t_engine = time.perf_counter() - t0

    t0 = time.perf_counter()
    cols: dict[str, Any] = {"unique_id": uid_rep, "ds": ds_future, PRED_COL: out["means"]}
    intervals = out["intervals"]
    for idx, level in enumerate(levels):
        lo, hi = interval_columns(level)
        cols[lo] = intervals[:, 2 * idx]
        cols[hi] = intervals[:, 2 * idx + 1]
    pred_df = pd.DataFrame(cols)
    t_post = time.perf_counter() - t0
    return pred_df, _timing(t_prep, t_engine, t_post), {"backend": "rust+rayon (single process)"}


def _run_statsforecast(profile, train_df, season_length, freq, horizon, threads, levels, nmodels):
    from statsforecast import StatsForecast as NixtlaSF
    from statsforecast.models import AutoARIMA as NixtlaAutoARIMA

    model = NixtlaAutoARIMA(season_length=season_length, approximation=profile.approximation, nmodels=nmodels)
    sf = NixtlaSF(models=[model], freq=freq, n_jobs=threads)
    level = [int(lv) if float(lv).is_integer() else lv for lv in levels] or None

    # Mirrors StatsForecast.forecast() stage by stage (statsforecast 2.x) so the
    # DataFrame <-> array conversions are timed apart from the model fitting.
    t0 = time.perf_counter()
    sf.__dict__.pop("fcst_fitted_values_", None)
    sf._prepare_fit(df=train_df, id_col="unique_id", time_col="ds", target_col="y")
    sf._validate_exog(None)
    sf._validate_sizes_for_prediction_intervals(None)
    sf._set_prediction_intervals(prediction_intervals=None)
    X, parsed_level = sf._parse_X_level(h=horizon, X=None, level=level)
    t_prep = time.perf_counter() - t0

    t0 = time.perf_counter()
    if sf.n_jobs == 1:
        res = sf.ga.forecast(
            models=sf.models,
            h=horizon,
            fallback_model=sf.fallback_model,
            fitted=False,
            X=X,
            level=parsed_level,
            verbose=sf.verbose,
            target_col="y",
        )
    else:
        res = sf._forecast_parallel(h=horizon, fitted=False, X=X, level=parsed_level, target_col="y")
    t_engine = time.perf_counter() - t0

    t0 = time.perf_counter()
    pred_df = sf._make_future_df(h=horizon)
    pred_df[res["cols"]] = res["forecasts"]
    t_post = time.perf_counter() - t0
    meta = {"backend": "numba + multiprocessing" if sf.n_jobs != 1 else "numba (single process)", "n_jobs": sf.n_jobs}
    return pred_df, _timing(t_prep, t_engine, t_post), meta


def _run_r(profile, train_df, season_length, freq, horizon, threads, levels, nmodels, work_dir, do_warmup):
    import numpy as np
    import pandas as pd
    import utilsforecast.processing as ufp

    from . import rengine

    t0 = time.perf_counter()
    uids, last_times, data, indptr, _ = ufp.process_df(train_df, "unique_id", "ds", "y")
    y_flat = np.ascontiguousarray(np.asarray(data, dtype=np.float64).reshape(len(data), -1)[:, 0])
    t_frame = time.perf_counter() - t0

    res = rengine.run_r_auto_arima(
        y_flat,
        indptr,
        season_length=season_length,
        horizon=horizon,
        threads=threads,
        approximation=profile.approximation,
        work_dir=work_dir,
        nmodels=nmodels,
        levels=levels,
        warmup=do_warmup,
    )

    t0 = time.perf_counter()
    pred_df = ufp.make_future_dataframe(uids, pd.Index(last_times, name="ds"), freq, horizon)
    flat = res.values.reshape(-1, res.values.shape[2])
    pred_df[PRED_COL] = flat[:, 0]
    for idx, level in enumerate(levels):
        lo, hi = interval_columns(level)
        pred_df[lo] = flat[:, 1 + 2 * idx]
        pred_df[hi] = flat[:, 2 + 2 * idx]
    t_frame_out = time.perf_counter() - t0

    meta = res.meta
    t_prep = t_frame + res.export_seconds + meta["read_seconds"]
    t_engine = meta["fit_forecast_seconds"]
    t_post = meta["write_seconds"] + res.import_seconds + t_frame_out
    in_r = meta["load_seconds"] + meta["read_seconds"] + meta["warmup_seconds"] + t_engine + meta["write_seconds"]
    timing = _timing(
        t_prep,
        t_engine,
        t_post,
        r_package_load_seconds=meta["load_seconds"],
        r_warmup_seconds=meta["warmup_seconds"],
        r_process_startup_seconds=max(0.0, res.process_seconds - in_r),
        r_process_wall_seconds=res.process_seconds,
    )
    return pred_df, timing, {"backend": meta.get("parallel_backend"), **meta}


def run_engine(
    profile: EngineProfile,
    train_df: Any,
    *,
    season_length: int,
    freq: str | int,
    horizon: int,
    threads: int,
    levels: tuple[float, ...] = DEFAULT_LEVELS,
    nmodels: int = DEFAULT_NMODELS,
    work_dir: str | Path | None = None,
    r_warmup: bool = True,
) -> tuple[Any, dict[str, float], dict[str, Any]]:
    """Run one engine profile; returns ``(pred_df, timing, engine_meta)``."""
    levels = normalize_levels(levels)
    if profile.engine == "bankai":
        return _run_bankai(profile, train_df, season_length, freq, horizon, threads, levels, nmodels)
    if profile.engine == "statsforecast":
        return _run_statsforecast(profile, train_df, season_length, freq, horizon, threads, levels, nmodels)
    if profile.engine == "r":
        if work_dir is None:
            raise ValueError("work_dir is required for the R engine")
        return _run_r(profile, train_df, season_length, freq, horizon, threads, levels, nmodels, work_dir, r_warmup)
    raise ValueError(f"Unsupported engine: {profile.engine!r}")
