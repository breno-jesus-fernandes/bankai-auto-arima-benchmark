"""Panel inference for forecast comparisons with N series >> h horizons.

Contents (all on per-series losses, MASE by default):

* ``tost_paired_mean``     parametric paired TOST (Schuirmann, 1987) plus a
                           trimmed (Yuen) variant and a tail decomposition.
* ``tost_wilcoxon``        non-parametric TOST on the pseudo-median with the
                           Hodges-Lehmann estimator, robust to a few extreme series.
* ``mcb``                  Multiple Comparisons with the Best on Friedman ranks
                           with the Nemenyi critical distance (Koning et al., 2005).
* ``mcs_cross_sectional``  Model Confidence Set (Hansen, Lunde & Nason, 2011)
                           resampling SERIES i.i.d. (block length 1) or whole
                           clusters of series. The order of ``unique_id`` carries
                           no dependence structure, so block bootstraps along
                           the series axis are never used.
* ``mcs_temporal``         MCS with a stationary bootstrap, only for long aligned
                           time axes.

Series-by-series Diebold-Mariano / HLN tests are deliberately absent: with
h <= 18 forecast errors per series their long-run variance is not estimable.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy import stats

DIRECT_WALSH_LIMIT = 2500
MIN_TEMPORAL_LENGTH = 100


def _clean(delta: Any) -> np.ndarray:
    arr = np.asarray(delta, dtype=np.float64).ravel()
    return arr[np.isfinite(arr)]


# --------------------------------------------------------------------------- #
# Walsh averages / Hodges-Lehmann
# --------------------------------------------------------------------------- #
def _walsh_count_le(sorted_d: np.ndarray, x: float) -> int:
    """Number of Walsh averages (d_i + d_j)/2, i <= j, that are <= x."""
    idx = np.searchsorted(sorted_d, 2.0 * x - sorted_d, side="right")
    return int(np.maximum(idx - np.arange(len(sorted_d)), 0).sum())


def walsh_quantile(delta: Any, k: int) -> float:
    """k-th smallest Walsh average (1-based) without materialising all N(N+1)/2 of them."""
    d = np.sort(_clean(delta))
    n = len(d)
    total = n * (n + 1) // 2
    if n == 0 or not 1 <= k <= total:
        raise ValueError("k out of range for the Walsh averages")
    if n <= DIRECT_WALSH_LIMIT:
        i, j = np.triu_indices(n)
        return float(np.partition((d[i] + d[j]) / 2.0, k - 1)[k - 1])
    lo, hi = float(d[0]), float(d[-1])
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if _walsh_count_le(d, mid) >= k:
            hi = mid
        else:
            lo = mid
    return hi


def hodges_lehmann(delta: Any) -> float:
    """Hodges-Lehmann pseudo-median: the median of the Walsh averages."""
    d = _clean(delta)
    n = len(d)
    if n == 0:
        return float("nan")
    total = n * (n + 1) // 2
    if total % 2 == 1:
        return walsh_quantile(d, (total + 1) // 2)
    return 0.5 * (walsh_quantile(d, total // 2) + walsh_quantile(d, total // 2 + 1))


def hodges_lehmann_ci(delta: Any, confidence: float = 0.90) -> tuple[float, float]:
    """Distribution-free CI for the pseudo-median by inverting the signed-rank test."""
    d = _clean(delta)
    n = len(d)
    total = n * (n + 1) // 2
    if n < 2:
        return float("nan"), float("nan")
    z = stats.norm.ppf(0.5 + confidence / 2.0)
    k = int(np.floor(n * (n + 1) / 4.0 - z * np.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)))
    k = min(max(k, 0), total // 2 - 1) if total >= 2 else 0
    return walsh_quantile(d, k + 1), walsh_quantile(d, total - k)


# --------------------------------------------------------------------------- #
# TOST
# --------------------------------------------------------------------------- #
def _tost_t(center: float, se: float, df: float, margin: float, alpha: float) -> dict[str, Any]:
    if not se > 0.0:
        inside = -margin < center < margin
        p_lower = p_upper = 0.0 if inside else 1.0
    else:
        p_lower = float(stats.t.sf((center + margin) / se, df))  # H0: center <= -margin
        p_upper = float(stats.t.cdf((center - margin) / se, df))  # H0: center >= +margin
    half = float(stats.t.ppf(1.0 - alpha, df)) * se if se > 0.0 else 0.0
    p = max(p_lower, p_upper)
    return {
        "estimate": center,
        "se": se,
        "p_lower": p_lower,
        "p_upper": p_upper,
        "p_value": p,
        "ci_low": center - half,
        "ci_high": center + half,
        "equivalent": bool(p < alpha),
    }


def _yuen(d: np.ndarray, trim: float) -> tuple[float, float, float]:
    """Trimmed mean with its Yuen standard error and degrees of freedom."""
    n = len(d)
    g = int(np.floor(trim * n))
    s = np.sort(d)
    kept = s[g : n - g]
    wins = np.clip(s, s[g], s[n - g - 1])
    h = n - 2 * g
    se = float(np.std(wins, ddof=1) * np.sqrt(n - 1) / np.sqrt(h * (h - 1))) if h > 1 else 0.0
    return float(np.mean(kept)), se, float(h - 1)


def tost_paired_mean(
    delta: Any,
    margin: float,
    alpha: float = 0.05,
    trims: Sequence[float] = (0.01, 0.05),
    tail_quantile: float = 0.99,
) -> dict[str, Any]:
    """Paired TOST on the mean of ``delta`` with trimmed variants and a tail decomposition.

    ``delta`` holds one paired difference per series (candidate minus reference).
    Equivalence is declared when both one-sided tests reject at ``alpha``, i.e.
    the ``1 - 2*alpha`` confidence interval lies inside ``(-margin, +margin)``.
    """
    if not margin > 0.0:
        raise ValueError("margin must be positive")
    d = _clean(delta)
    n = len(d)
    if n < 3:
        raise ValueError("at least 3 finite paired differences are required")
    mean = float(np.mean(d))
    out = _tost_t(mean, float(np.std(d, ddof=1) / np.sqrt(n)), n - 1, margin, alpha)
    out.update(n=n, margin=margin, alpha=alpha, confidence=1.0 - 2.0 * alpha)

    trimmed: dict[str, Any] = {}
    for trim in trims:
        if int(np.floor(trim * n)) < 1 or n - 2 * int(np.floor(trim * n)) < 3:
            continue
        center, se, df = _yuen(d, trim)
        trimmed[f"{trim:g}"] = _tost_t(center, se, df, margin, alpha)
    out["trimmed"] = trimmed

    # Tail decomposition: how much of the mean difference comes from the few
    # series with the largest |delta| (e.g. very short I(2) series).
    threshold = float(np.quantile(np.abs(d), tail_quantile))
    tail = np.abs(d) > threshold
    tail_part = float(np.sum(d[tail]) / n)
    worst = int(np.argmax(np.abs(d)))
    out["tail"] = {
        "quantile": tail_quantile,
        "abs_threshold": threshold,
        "n_tail": int(tail.sum()),
        "mean_contribution_tail": tail_part,
        "mean_contribution_core": mean - tail_part,
        "share_of_abs_sum_tail": float(np.sum(np.abs(d[tail])) / np.sum(np.abs(d))) if np.sum(np.abs(d)) > 0 else 0.0,
        "max_abs_delta": float(d[worst]),
        "max_abs_delta_position": worst,
    }
    return out


def tost_wilcoxon(delta: Any, margin: float, alpha: float = 0.05) -> dict[str, Any]:
    """Non-parametric paired TOST on the pseudo-median (two one-sided signed-rank tests).

    Reports the Hodges-Lehmann estimate and its distribution-free ``1 - 2*alpha``
    confidence interval. Ranks bound the influence of any single series, so one
    extreme short series cannot decide the outcome.
    """
    if not margin > 0.0:
        raise ValueError("margin must be positive")
    d = _clean(delta)
    n = len(d)
    if n < 6:
        raise ValueError("at least 6 finite paired differences are required")
    p_lower = float(stats.wilcoxon(d + margin, alternative="greater").pvalue)  # H0: median <= -margin
    p_upper = float(stats.wilcoxon(d - margin, alternative="less").pvalue)  # H0: median >= +margin
    p = max(p_lower, p_upper)
    ci_low, ci_high = hodges_lehmann_ci(d, confidence=1.0 - 2.0 * alpha)
    return {
        "n": n,
        "margin": margin,
        "alpha": alpha,
        "confidence": 1.0 - 2.0 * alpha,
        "hodges_lehmann": hodges_lehmann(d),
        "median": float(np.median(d)),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_lower": p_lower,
        "p_upper": p_upper,
        "p_value": p,
        "equivalent": bool(p < alpha),
    }


# --------------------------------------------------------------------------- #
# MCB
# --------------------------------------------------------------------------- #
def _loss_matrix(losses: Any, names: Sequence[str]) -> np.ndarray:
    arr = np.asarray(losses, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(names):
        raise ValueError("losses must be an (n_units, n_methods) array matching names")
    if arr.shape[1] < 2:
        raise ValueError("at least two methods are required")
    arr = arr[np.isfinite(arr).all(axis=1)]
    if arr.shape[0] < 2:
        raise ValueError("at least two complete rows are required")
    return arr


def mcb(losses: Any, names: Sequence[str], alpha: float = 0.05) -> dict[str, Any]:
    """Multiple Comparisons with the Best on per-series ranks (Koning et al., 2005).

    Each series ranks the methods (1 = lowest loss, ties averaged). A method is
    not significantly worse than the best when its interval
    ``mean_rank +/- CD/2`` overlaps the interval of the best mean rank, where
    ``CD = q_alpha(k, inf)/sqrt(2) * sqrt(k(k+1)/(6N))`` is the Nemenyi distance.
    """
    arr = _loss_matrix(losses, names)
    n, k = arr.shape
    ranks = stats.rankdata(arr, axis=1, method="average")
    mean_ranks = ranks.mean(axis=0)
    q = float(stats.studentized_range.ppf(1.0 - alpha, k, np.inf)) / np.sqrt(2.0)
    cd = q * np.sqrt(k * (k + 1) / (6.0 * n))
    best = int(np.argmin(mean_ranks))
    best_upper = mean_ranks[best] + cd / 2.0
    friedman_p: float | None = None
    if k >= 3:
        if np.ptp(ranks, axis=1).max() == 0.0:
            friedman_p = 1.0  # every series ties every method
        else:
            friedman_p = float(stats.friedmanchisquare(*arr.T).pvalue)
    return {
        "n_series": int(n),
        "n_methods": int(k),
        "alpha": alpha,
        "critical_distance": float(cd),
        "friedman_p_value": friedman_p,
        "best": names[best],
        "mcb_ranks": {name: float(mean_ranks[i]) for i, name in enumerate(names)},
        "intervals": {
            name: [float(mean_ranks[i] - cd / 2.0), float(mean_ranks[i] + cd / 2.0)] for i, name in enumerate(names)
        },
        "not_worse_than_best": [name for i, name in enumerate(names) if mean_ranks[i] - cd / 2.0 <= best_upper],
    }


# --------------------------------------------------------------------------- #
# MCS
# --------------------------------------------------------------------------- #
def _bootstrap_means(arr: np.ndarray, clusters: np.ndarray | None, n_boot: int, seed: int | None) -> np.ndarray:
    """Bootstrap distribution of the column means resampling units (or whole clusters)."""
    rng = np.random.default_rng(seed)
    if clusters is None:
        sums, sizes = arr, np.ones(len(arr))
    else:
        _, inverse = np.unique(clusters, return_inverse=True)
        n_clusters = int(inverse.max()) + 1
        sums = np.zeros((n_clusters, arr.shape[1]))
        np.add.at(sums, inverse, arr)
        sizes = np.bincount(inverse, minlength=n_clusters).astype(np.float64)
    units = len(sums)
    out = np.empty((n_boot, arr.shape[1]))
    chunk = max(1, int(2_000_000 // units))
    prob = np.full(units, 1.0 / units)
    for start in range(0, n_boot, chunk):
        counts = rng.multinomial(units, prob, size=min(chunk, n_boot - start)).astype(np.float64)
        out[start : start + len(counts)] = (counts @ sums) / (counts @ sizes)[:, None]
    return out


def _mcs_tmax(sample_means: np.ndarray, boot_means: np.ndarray, names: Sequence[str], alpha: float) -> dict[str, Any]:
    alive = list(range(len(names)))
    eliminated: list[int] = []
    pvalues: dict[str, float] = {}
    running = 0.0
    while len(alive) > 1:
        mu = sample_means[alive]
        d = mu - mu.mean()
        db = boot_means[:, alive] - boot_means[:, alive].mean(axis=1, keepdims=True)
        sd = np.sqrt(np.mean((db - d) ** 2, axis=0))
        sd = np.where(sd > 0.0, sd, np.inf)
        t = d / sd
        t_boot = np.max((db - d) / sd, axis=1)
        running = max(running, float(np.mean(t_boot >= np.max(t))))
        worst = alive[int(np.argmax(t))]
        pvalues[names[worst]] = running
        eliminated.append(worst)
        alive.remove(worst)
    pvalues[names[alive[0]]] = 1.0
    return {
        "mcs_p_values": pvalues,
        "elimination_order": [names[i] for i in eliminated] + [names[alive[0]]],
        "included": [name for name in names if pvalues[name] >= alpha],
        "excluded": [name for name in names if pvalues[name] < alpha],
    }


def _fast_mcs(
    arr: np.ndarray, names: Sequence[str], alpha: float, n_boot: int, seed: int | None, b: int, bootstrap: str
) -> dict[str, Any]:
    from bankai_fast_mcs import ModelConfidenceSet

    model = ModelConfidenceSet(np.ascontiguousarray(arr), seed=seed, verbose=False)
    model.run(B=n_boot, b=int(b), bootstrap=bootstrap, algorithm="2-pass")
    model.get_mcs(alpha)  # p-values are materialised by this call
    order = [int(i) for i in model.elimination_order]
    p_values = [float(p) for p in model.p_values]
    if len(order) != len(names) or len(p_values) != len(names):
        raise RuntimeError("bankai-fast-mcs returned an incomplete elimination path")
    pvals = {names[i]: p for i, p in zip(order, p_values)}
    return {
        "mcs_p_values": pvals,
        "elimination_order": [names[i] for i in order],
        "included": [name for name in names if pvals[name] >= alpha],
        "excluded": [name for name in names if pvals[name] < alpha],
    }


def mcs_cross_sectional(
    losses: Any,
    names: Sequence[str],
    alpha: float = 0.10,
    n_boot: int = 1000,
    seed: int | None = 0,
    clusters: Any = None,
    backend: str = "auto",
) -> dict[str, Any]:
    """Model Confidence Set over a panel of per-series losses.

    Rows are series. They are resampled i.i.d. (equivalent to block length 1)
    or, when ``clusters`` is given, as whole clusters (e.g. a store or a
    hierarchy branch). There is intentionally no block-length argument: the
    row order (``unique_id``) is arbitrary, so contiguous blocks of series
    would impose a dependence structure that does not exist.

    ``backend="auto"`` uses ``bankai-fast-mcs`` (Barde, 2025) with ``b = 1`` for
    the i.i.d. case and the built-in T-max elimination for cluster resampling.
    """
    arr = np.asarray(losses, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(names):
        raise ValueError("losses must be an (n_units, n_methods) array matching names")
    keep = np.isfinite(arr).all(axis=1)
    cl = None if clusters is None else np.asarray(clusters)[keep]
    arr = _loss_matrix(arr, names)
    if backend not in ("auto", "fast-mcs", "builtin"):
        raise ValueError("backend must be 'auto', 'fast-mcs' or 'builtin'")
    if backend == "fast-mcs" and cl is not None:
        raise ValueError("bankai-fast-mcs resamples rows i.i.d.; use backend='builtin' for cluster resampling")
    use_fast = backend == "fast-mcs" or (backend == "auto" and cl is None)

    if use_fast:
        result = _fast_mcs(arr, names, alpha, n_boot, seed, b=1, bootstrap="block")
        used = "bankai-fast-mcs"
    else:
        result = _mcs_tmax(arr.mean(axis=0), _bootstrap_means(arr, cl, n_boot, seed), names, alpha)
        used = "builtin-tmax"

    result.update(
        alpha=alpha,
        n_boot=n_boot,
        n_units=int(arr.shape[0]),
        resampling="cluster" if cl is not None else "iid_series",
        block_length=1,
        n_clusters=int(len(np.unique(cl))) if cl is not None else None,
        backend=used,
        mean_loss={name: float(arr[:, i].mean()) for i, name in enumerate(names)},
    )
    return result


def mcs_temporal(
    losses: Any,
    names: Sequence[str],
    block_length: int,
    alpha: float = 0.10,
    n_boot: int = 1000,
    seed: int | None = 0,
) -> dict[str, Any]:
    """MCS along a TIME axis (rows are aligned periods) with a stationary bootstrap.

    Only meaningful for long, aligned axes such as rolling-origin losses averaged
    over the cross-section; short forecast horizons are rejected.
    """
    arr = _loss_matrix(losses, names)
    if arr.shape[0] < MIN_TEMPORAL_LENGTH:
        raise ValueError(
            f"temporal MCS needs at least {MIN_TEMPORAL_LENGTH} aligned periods; got {arr.shape[0]}. "
            "Use mcs_cross_sectional for panels of series."
        )
    if block_length < 2:
        raise ValueError("block_length must be >= 2 on a time axis; use mcs_cross_sectional for i.i.d. units")
    return {
        **_fast_mcs(arr, names, alpha, n_boot, seed, b=block_length, bootstrap="stationary"),
        "alpha": alpha,
        "n_boot": n_boot,
        "n_units": int(arr.shape[0]),
        "resampling": "stationary_time",
        "block_length": int(block_length),
        "backend": "bankai-fast-mcs",
    }
