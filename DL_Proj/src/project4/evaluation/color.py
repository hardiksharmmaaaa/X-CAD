"""Colour-distribution distances in CIE Lab and HSV.

The metrics operate on per-channel 1-D histograms so that they stay cheap and
interpretable. Hue is treated as circular (the hue circle wraps between the last
and first bin), which is reflected in both histogram construction and distance.
"""

from __future__ import annotations

import numpy as np

from ..utils.color import rgb_to_hsv, rgb_to_lab

_LAB_RANGES = {"L": (0.0, 100.0), "a": (-128.0, 127.0), "b": (-128.0, 127.0)}
_HSV_RANGES = {"H": (0.0, 1.0), "S": (0.0, 1.0), "V": (0.0, 1.0)}


def _to_float_rgb(image) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] not in (1, 3):
        raise ValueError(f"expected an HxWxC image, got shape {array.shape}")
    if array.shape[2] == 1:
        array = np.repeat(array, 3, axis=2)
    array = np.asarray(array)
    if np.issubdtype(array.dtype, np.integer):
        info = np.iinfo(array.dtype)
        array = array.astype(np.float64) / float(info.max)
    else:
        array = array.astype(np.float64)
        if float(np.nanmax(array, initial=0.0)) > 1.0 + 1e-6:
            array = array / 255.0
    return np.clip(array, 0.0, 1.0)


def _image_mask(mask, index: int, shape: tuple[int, int]) -> np.ndarray:
    if mask is None:
        return np.ones(shape, dtype=bool)
    selected = mask[index] if isinstance(mask, (list, tuple)) else mask
    selected = np.asarray(selected, dtype=bool)
    if selected.shape != shape:
        raise ValueError(f"mask shape {selected.shape} does not match image {shape}")
    return selected


def _channel_values(images, space: str, mask) -> dict[str, np.ndarray]:
    space = space.lower()
    if space not in {"lab", "hsv"}:
        raise ValueError(f"space must be 'lab' or 'hsv', got {space!r}")
    bucket_keys = ("L", "a", "b") if space == "lab" else ("H", "S", "V")
    buckets: dict[str, list[np.ndarray]] = {key: [] for key in bucket_keys}
    for index, image in enumerate(images):
        rgb = _to_float_rgb(image)
        converted = rgb_to_lab(rgb) if space == "lab" else rgb_to_hsv(rgb)
        selected = _image_mask(mask, index, rgb.shape[:2])
        for channel, key in enumerate(buckets):
            buckets[key].append(converted[..., channel][selected])
    return {
        key: np.concatenate(values) if values else np.empty(0)
        for key, values in buckets.items()
    }


def channel_histograms(
    images, *, bins: int = 64, space: str = "lab", mask=None
) -> dict[str, np.ndarray]:
    """Normalised per-channel histograms (``L/a/b`` or ``H/S/V``).

    The hue channel is binned on the unit circle: its bins are periodic, so the
    first and last bins are neighbours.
    """
    if bins < 1:
        raise ValueError("bins must be positive")
    space = space.lower()
    ranges = _LAB_RANGES if space == "lab" else _HSV_RANGES
    values = _channel_values(images, space, mask)
    histograms: dict[str, np.ndarray] = {}
    for key, samples in values.items():
        low, high = ranges[key]
        hist, _ = np.histogram(samples, bins=bins, range=(low, high))
        hist = hist.astype(np.float64)
        total = hist.sum()
        histograms[key] = hist / total if total > 0 else hist
    return histograms


def _normalise_histogram(hist) -> np.ndarray:
    array = np.asarray(hist, dtype=np.float64).ravel()
    if np.any(array < 0):
        raise ValueError("histogram entries must be non-negative")
    total = array.sum()
    return array / total if total > 0 else array


def wasserstein_1d(hist_a, hist_b, *, support=None) -> float:
    """Earth-mover (Wasserstein-1) distance between two 1-D histograms.

    ``support`` optionally gives the position of each bin (length ``n`` bin
    centres, or ``n + 1`` bin edges). Without it the bins are unit-spaced.
    """
    a = _normalise_histogram(hist_a)
    b = _normalise_histogram(hist_b)
    if a.shape != b.shape:
        raise ValueError("histograms must have the same number of bins")
    n = a.size
    if n < 2:
        return 0.0
    positions = np.arange(n, dtype=np.float64) if support is None else np.asarray(support, float)
    if positions.size == n + 1:
        positions = 0.5 * (positions[:-1] + positions[1:])
    elif positions.size != n:
        raise ValueError("support must have n or n+1 entries")
    widths = np.diff(positions)
    cdf_a = np.cumsum(a)[:-1]
    cdf_b = np.cumsum(b)[:-1]
    return float(np.sum(np.abs(cdf_a - cdf_b) * widths))


def _circular_wasserstein_1d(hist_a, hist_b) -> float:
    """Wasserstein-1 on the circle via the median-shifted CDF difference."""
    a = _normalise_histogram(hist_a)
    b = _normalise_histogram(hist_b)
    if a.shape != b.shape:
        raise ValueError("histograms must have the same number of bins")
    n = a.size
    if n == 0:
        return 0.0
    diff = np.cumsum(a) - np.cumsum(b)
    shift = np.median(diff)
    return float(np.sum(np.abs(diff - shift)) / n)


def histogram_intersection(hist_a, hist_b) -> float:
    """Overlap of two normalised histograms, in ``[0, 1]``."""
    a = _normalise_histogram(hist_a)
    b = _normalise_histogram(hist_b)
    if a.shape != b.shape:
        raise ValueError("histograms must have the same number of bins")
    return float(np.minimum(a, b).sum())


def _lab_statistics(images) -> tuple[np.ndarray, np.ndarray]:
    arrays = [rgb_to_lab(_to_float_rgb(image)).reshape(-1, 3) for image in images]
    if not arrays:
        return np.zeros(3), np.zeros(3)
    stacked = np.concatenate(arrays, axis=0)
    return stacked.mean(axis=0), stacked.std(axis=0)


def colour_report(real_images, fake_images, *, bins: int = 64) -> dict:
    """Per-channel Lab/HSV distances plus Lab mean/std deltas."""
    real_images = list(real_images)
    fake_images = list(fake_images)
    lab_real = channel_histograms(real_images, bins=bins, space="lab")
    lab_fake = channel_histograms(fake_images, bins=bins, space="lab")
    hsv_real = channel_histograms(real_images, bins=bins, space="hsv")
    hsv_fake = channel_histograms(fake_images, bins=bins, space="hsv")

    report: dict = {}
    circular_channels = {"H"}
    for channels, real, fake in (("lab", lab_real, lab_fake), ("hsv", hsv_real, hsv_fake)):
        for key in real:
            if channels == "hsv" and key in circular_channels:
                distance = _circular_wasserstein_1d(real[key], fake[key])
            else:
                distance = wasserstein_1d(real[key], fake[key])
            report[f"{channels}_{key}"] = {
                "wasserstein": distance,
                "intersection": histogram_intersection(real[key], fake[key]),
            }

    mean_real, std_real = _lab_statistics(real_images)
    mean_fake, std_fake = _lab_statistics(fake_images)
    report["lab_mean_delta"] = float(np.linalg.norm(mean_real - mean_fake))
    report["lab_std_delta"] = float(np.linalg.norm(std_real - std_fake))
    return report
