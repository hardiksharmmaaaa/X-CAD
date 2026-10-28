"""Extract isolated threat instances from real scanner X-ray images.

The local target-domain images are single objects on a near-white background, so
a robust background subtraction yields a usable alpha mask.  When a hand-made
mask exists it is preferred.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


def _border_colour(rgb: np.ndarray, band: int = 8) -> np.ndarray:
    band = max(1, min(band, min(rgb.shape[:2]) // 4))
    border = np.concatenate(
        [
            rgb[:band].reshape(-1, rgb.shape[2]),
            rgb[-band:].reshape(-1, rgb.shape[2]),
            rgb[:, :band].reshape(-1, rgb.shape[2]),
            rgb[:, -band:].reshape(-1, rgb.shape[2]),
        ],
        axis=0,
    )
    return np.median(border, axis=0)


def foreground_alpha(
    rgb: np.ndarray,
    *,
    tolerance: float = 12.0,
    min_area_frac: float = 0.005,
) -> np.ndarray:
    """Binary 0/255 alpha from background subtraction, largest component only."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3:
        raise ValueError("expected an HxWx3 RGB image")
    background = _border_colour(rgb)
    distance = np.sqrt(((rgb.astype(np.float32) - background) ** 2).sum(axis=2))
    mask = (distance > tolerance).astype(np.uint8) * 255

    if cv2 is not None:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    if mask.any():
        component = _largest_component(mask)
        component = _fill_holes(component)
        if component.sum() / 255 >= min_area_frac * mask.size:
            mask = component
    return mask


def _largest_component(mask: np.ndarray) -> np.ndarray:
    if cv2 is not None:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if count <= 1:
            return mask
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return np.where(labels == best, 255, 0).astype(np.uint8)
    from scipy import ndimage

    labels, count = ndimage.label(mask > 0)
    if count <= 1:
        return mask
    sizes = ndimage.sum(np.ones_like(labels), labels, range(1, count + 1))
    best = 1 + int(np.argmax(sizes))
    return np.where(labels == best, 255, 0).astype(np.uint8)


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    from scipy import ndimage

    return np.where(ndimage.binary_fill_holes(mask > 0), 255, 0).astype(np.uint8)


def load_target_instance(
    path,
    *,
    mask_path=None,
    tolerance: float = 12.0,
    min_area_frac: float = 0.005,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(rgb_uint8, alpha_uint8)`` for one target-domain image."""
    from ..utils.io import load_image

    rgb = load_image(path, mode="RGB")
    if mask_path and Path(mask_path).exists():
        mask = load_image(mask_path, mode="L")
        alpha = (mask > 127).astype(np.uint8) * 255
        if alpha.any():
            return rgb, alpha
    return rgb, foreground_alpha(rgb, tolerance=tolerance, min_area_frac=min_area_frac)
