"""Crop standardisation shared by the source and target builders.

Approach (mirrors ``threat_colorization/src/threat_colorization/data.py``):
1. tight bounding box of the mask/alpha,
2. isotropic resize so the box fits inside a square,
3. centre the box on a square canvas,
4. resize to the final ``size x size``.

Pixel-accurate masks are resized with nearest/area so they remain binary.
"""

from __future__ import annotations

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


def tight_bbox(mask: np.ndarray, *, margin_frac: float = 0.0) -> tuple[int, int, int, int]:
    """Return ``(x0, y0, x1, y1)`` of the mask's true extent (x1/y1 exclusive)."""
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError("mask must be 2-D")
    binary = mask > 0
    ys, xs = np.where(binary)
    if xs.size == 0:
        raise ValueError("mask is empty; cannot derive a bounding box")
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    if margin_frac > 0:
        width, height = x1 - x0, y1 - y0
        pad_x = int(round(width * margin_frac))
        pad_y = int(round(height * margin_frac))
        x0, x1 = x0 - pad_x, x1 + pad_x
        y0, y1 = y0 - pad_y, y1 + pad_y
    return x0, y0, x1, y1


def _resize(array: np.ndarray, size_wh: tuple[int, int], is_mask: bool) -> np.ndarray:
    w, h = size_wh
    if w < 1 or h < 1:
        raise ValueError("resize target must be positive")
    if (array.shape[1], array.shape[0]) == (w, h):
        return array
    if cv2 is not None:
        interpolation = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
        return cv2.resize(array, (w, h), interpolation=interpolation)
    from PIL import Image

    image = Image.fromarray(array)
    image = image.resize((w, h), Image.NEAREST if is_mask else Image.BILINEAR)
    return np.array(image)


def square_pad(
    image: np.ndarray,
    mask: np.ndarray | None,
    *,
    size: int = 256,
    margin_frac: float = 0.12,
    fill_image: float | int | tuple = 0,
    bbox: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Crop to the mask bbox, aspect-fit, centre on a square, resize to ``size``.

    Returns ``(image, mask, meta)`` where ``meta`` records the source bbox and the
    transform used, so composition can invert the geometry later.
    """
    image = np.asarray(image)
    x0, y0, x1, y1 = bbox if bbox is not None else tight_bbox(mask, margin_frac=margin_frac)
    height, width = image.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(width, x1), min(height, y1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("empty crop after clamping to image bounds")

    crop = image[y0:y1, x0:x1]
    crop_mask = mask[y0:y1, x0:x1] if mask is not None else None
    ch, cw = crop.shape[:2]

    scale = min(size / cw, size / ch)
    new_w = max(1, int(round(cw * scale)))
    new_h = max(1, int(round(ch * scale)))
    crop_resized = _resize(crop, (new_w, new_h), is_mask=False)
    mask_resized = (
        _resize(crop_mask, (new_w, new_h), is_mask=True) if crop_mask is not None else None
    )

    if crop_resized.ndim == 2:
        canvas = np.full((size, size), fill_image, dtype=crop_resized.dtype)
    else:
        canvas = np.zeros((size, size, crop_resized.shape[2]), dtype=crop_resized.dtype)
        canvas[...] = fill_image
    mask_canvas = (
        np.zeros((size, size), dtype=mask_resized.dtype) if mask_resized is not None else None
    )

    off_x = (size - new_w) // 2
    off_y = (size - new_h) // 2
    canvas[off_y : off_y + new_h, off_x : off_x + new_w] = crop_resized
    if mask_canvas is not None and mask_resized is not None:
        mask_canvas[off_y : off_y + new_h, off_x : off_x + new_w] = mask_resized

    meta = {
        "bbox_xyxy": [int(x0), int(y0), int(x1), int(y1)],
        "source_wh": [int(width), int(height)],
        "crop_wh": [int(cw), int(ch)],
        "scale": float(scale),
        "paste_xywh": [int(off_x), int(off_y), int(new_w), int(new_h)],
        "out_size": int(size),
        "margin_frac": float(margin_frac),
    }
    return canvas, mask_canvas, meta
