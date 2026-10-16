"""Structure-preservation metrics: did colourisation keep the source geometry?

Gradient correlation compares Sobel edge magnitude maps, while SSIM is the
standard 11x11 Gaussian-window formula computed with scipy only.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from ..utils.color import luminance

_WINDOW = 11
_SIGMA = 1.5
_C1 = 0.01**2
_C2 = 0.03**2


def _to_float_rgb(image) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    if array.ndim != 3 or array.shape[2] not in (1, 3):
        raise ValueError(f"expected an HxWxC image, got shape {array.shape}")
    if array.shape[2] == 1:
        array = np.repeat(array, 3, axis=2)
    raw = np.asarray(array)
    array = raw[..., :3].astype(np.float64)
    if np.issubdtype(raw.dtype, np.integer):
        array = array / float(np.iinfo(raw.dtype).max)
    elif float(np.nanmax(array, initial=0.0)) > 1.0 + 1e-6:
        array = array / 255.0
    return np.clip(array, 0.0, 1.0)


def _to_float_gray(image) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 3:
        return luminance(_to_float_rgb(array)).astype(np.float64)
    if array.ndim != 2:
        raise ValueError(f"expected a 2-D or HxWx3 image, got shape {array.shape}")
    values = array.astype(np.float64)
    if np.issubdtype(array.dtype, np.integer):
        values = values / float(np.iinfo(array.dtype).max)
    elif float(np.nanmax(values, initial=0.0)) > 1.0 + 1e-6:
        peak = np.nanmax(values)
        if peak > 0:
            values = values / peak
    return np.clip(values, 0.0, 1.0)


def _mask_or_all(mask, shape: tuple[int, int]) -> np.ndarray:
    if mask is None:
        return np.ones(shape, dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != shape:
        raise ValueError(f"mask shape {mask.shape} does not match image {shape}")
    return mask


def _gaussian_kernel(size: int = _WINDOW, sigma: float = _SIGMA) -> np.ndarray:
    axis = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    kernel = np.exp(-(axis**2) / (2.0 * sigma**2))
    return kernel / kernel.sum()


def _gaussian_blur(array: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    blurred = ndimage.convolve1d(array, kernel, axis=0, mode="reflect")
    return ndimage.convolve1d(blurred, kernel, axis=1, mode="reflect")


def edge_map(gray) -> np.ndarray:
    """Normalised Sobel gradient magnitude of a 2-D image, float32 in ``[0, 1]``."""
    values = _to_float_gray(gray)
    grad_x = ndimage.sobel(values, axis=1, mode="reflect")
    grad_y = ndimage.sobel(values, axis=0, mode="reflect")
    magnitude = np.hypot(grad_x, grad_y)
    peak = float(magnitude.max())
    if peak > 1e-12:
        magnitude = magnitude / peak
    return magnitude.astype(np.float32)


def _pearson(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    x = x[mask].astype(np.float64)
    y = y[mask].astype(np.float64)
    if x.size == 0:
        return 0.0
    x = x - x.mean()
    y = y - y.mean()
    denominator = float(np.sqrt(np.sum(x * x) * np.sum(y * y)))
    if denominator <= 1e-12:
        return 1.0 if np.allclose(x, y) else 0.0
    return float(np.sum(x * y) / denominator)


def _ssim_map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    kernel = _gaussian_kernel()
    mu_a = _gaussian_blur(a, kernel)
    mu_b = _gaussian_blur(b, kernel)
    mu_a2, mu_b2, mu_ab = mu_a * mu_a, mu_b * mu_b, mu_a * mu_b
    var_a = _gaussian_blur(a * a, kernel) - mu_a2
    var_b = _gaussian_blur(b * b, kernel) - mu_b2
    cov_ab = _gaussian_blur(a * b, kernel) - mu_ab
    numerator = (2.0 * mu_ab + _C1) * (2.0 * cov_ab + _C2)
    denominator = (mu_a2 + mu_b2 + _C1) * (var_a + var_b + _C2)
    return numerator / denominator


def structure_preservation(source_gray, generated_rgb, *, mask=None) -> dict:
    """Gradient correlation, SSIM, and pixel count for one colourised pair."""
    source = _to_float_gray(source_gray)
    generated = _to_float_gray(generated_rgb)
    if source.shape != generated.shape:
        raise ValueError(f"shape mismatch: {source.shape} vs {generated.shape}")
    selected = _mask_or_all(mask, source.shape)

    correlation = _pearson(edge_map(source), edge_map(generated), selected)
    ssim_map = _ssim_map(source, generated)
    ssim = float(ssim_map[selected].mean()) if selected.any() else 0.0
    return {
        "gradient_correlation": float(correlation),
        "ssim": ssim,
        "n_pixels": int(selected.sum()),
    }


def structure_report(sources, generated_rgbs, *, masks=None) -> dict:
    """Aggregate :func:`structure_preservation` over aligned image lists."""
    sources = list(sources)
    generated_rgbs = list(generated_rgbs)
    if len(sources) != len(generated_rgbs):
        raise ValueError("sources and generated_rgbs must have equal length")
    correlations: list[float] = []
    ssims: list[float] = []
    total_pixels = 0
    for index, (source, generated) in enumerate(zip(sources, generated_rgbs)):
        mask = None
        if masks is not None:
            mask = masks[index] if isinstance(masks, (list, tuple)) else masks
        result = structure_preservation(source, generated, mask=mask)
        correlations.append(result["gradient_correlation"])
        ssims.append(result["ssim"])
        total_pixels += result["n_pixels"]
    return {
        "gradient_correlation": float(np.mean(correlations)) if correlations else 0.0,
        "ssim": float(np.mean(ssims)) if ssims else 0.0,
        "n_pixels": int(total_pixels),
        "count": len(sources),
    }
