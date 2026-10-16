"""Bootstrap confidence intervals for metric comparisons.

All routines are non-parametric resampling estimators seeded through
``numpy.random.default_rng`` so reported intervals are reproducible.
"""

from __future__ import annotations

import numpy as np

_STATISTICS = ("mean", "median")


def _reduce(values: np.ndarray, statistic: str) -> float:
    if statistic == "mean":
        return float(np.mean(values))
    if statistic == "median":
        return float(np.median(values))
    raise ValueError(f"unsupported statistic {statistic!r}; expected one of {_STATISTICS}")


def _reduce_batch(matrix: np.ndarray, statistic: str) -> np.ndarray:
    if statistic == "mean":
        return np.mean(matrix, axis=1)
    if statistic == "median":
        return np.median(matrix, axis=1)
    raise ValueError(f"unsupported statistic {statistic!r}; expected one of {_STATISTICS}")


def _as_1d(values, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).ravel()
    if array.size == 0:
        raise ValueError(f"{name} must contain at least one value")
    return array


def paired_bootstrap_ci(
    a,
    b,
    *,
    n: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    statistic: str = "mean",
) -> dict:
    """Bootstrap CI for the paired difference ``statistic(a) - statistic(b)``."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    if n < 1:
        raise ValueError("n must be positive")
    sample_a = _as_1d(a, "a")
    sample_b = _as_1d(b, "b")
    if sample_a.size != sample_b.size:
        raise ValueError("paired bootstrap requires equal-length samples")
    size = sample_a.size
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, size, size=(n, size))
    resampled_a = _reduce_batch(sample_a[indices], statistic)
    resampled_b = _reduce_batch(sample_b[indices], statistic)
    diffs = resampled_a - resampled_b
    point = _reduce(sample_a, statistic) - _reduce(sample_b, statistic)
    ci_low = float(np.quantile(diffs, alpha / 2.0))
    ci_high = float(np.quantile(diffs, 1.0 - alpha / 2.0))
    p_value = 2.0 * min(float(np.mean(diffs <= 0.0)), float(np.mean(diffs >= 0.0)))
    return {
        "diff": float(point),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": float(min(max(p_value, 0.0), 1.0)),
        "n": int(size),
    }


def bootstrap_ci(values, *, n: int = 2000, alpha: float = 0.05, seed: int = 0) -> dict:
    """Percentile bootstrap CI for the mean of a single sample."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    if n < 1:
        raise ValueError("n must be positive")
    sample = _as_1d(values, "values")
    size = sample.size
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, size, size=(n, size))
    means = np.mean(sample[indices], axis=1)
    return {
        "value": float(sample.mean()),
        "ci_low": float(np.quantile(means, alpha / 2.0)),
        "ci_high": float(np.quantile(means, 1.0 - alpha / 2.0)),
        "n": int(size),
    }


def compare_models(results_by_model, *, n: int = 2000, seed: int = 0) -> list[dict]:
    """Pairwise paired-bootstrap comparisons across models sharing a test set."""
    names = list(results_by_model)
    samples = {name: _as_1d(results_by_model[name], name) for name in names}
    lengths = {name: sample.size for name, sample in samples.items()}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"all models must share the same number of samples, got {lengths}")
    comparisons: list[dict] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            name_a, name_b = names[i], names[j]
            interval = paired_bootstrap_ci(samples[name_a], samples[name_b], n=n, seed=seed)
            comparisons.append({"model_a": name_a, "model_b": name_b, **interval})
    return comparisons
