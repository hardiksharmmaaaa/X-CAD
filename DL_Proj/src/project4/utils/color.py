"""Colour-space conversions: sRGB <-> CIE Lab, HSV, luminance.

Self-contained (numpy only), matching the Lab convention already used in this
repository (see `threat_colorization/src/threat_colorization/color_space.py`).
"""

from __future__ import annotations

import numpy as np

# sRGB (D65) -> XYZ
_RGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
_XYZ_TO_RGB = np.linalg.inv(_RGB_TO_XYZ)
_WHITE = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)
_EPS = 216 / 24389
_KAPPA = 24389 / 27


def _to_linear(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=np.float64)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _from_linear(linear: np.ndarray) -> np.ndarray:
    linear = np.asarray(linear, dtype=np.float64)
    return np.where(linear <= 0.0031308, linear * 12.92, 1.055 * np.power(linear, 1 / 2.4) - 0.055)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB in [0,1] -> CIE Lab (float32). Accepts (...,3)."""
    rgb = np.asarray(rgb, dtype=np.float64)
    linear = _to_linear(rgb)
    xyz = linear @ _RGB_TO_XYZ.T
    xyz = xyz / _WHITE
    f = np.where(xyz > _EPS, np.cbrt(xyz), (_KAPPA * xyz + 16) / 116)
    lab = np.empty_like(xyz)
    lab[..., 0] = 116 * f[..., 1] - 16
    lab[..., 1] = 500 * (f[..., 0] - f[..., 1])
    lab[..., 2] = 200 * (f[..., 1] - f[..., 2])
    return lab.astype(np.float32)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """CIE Lab -> sRGB in [0,1] (float32). Accepts (...,3)."""
    lab = np.asarray(lab, dtype=np.float64)
    fy = (lab[..., 0] + 16) / 116
    fx = fy + lab[..., 1] / 500
    fz = fy - lab[..., 2] / 200
    xyz = np.stack([fx, fy, fz], axis=-1)
    xyz = np.where(xyz**3 > _EPS, xyz**3, (116 * xyz - 16) / _KAPPA)
    xyz = xyz * _WHITE
    linear = xyz @ _XYZ_TO_RGB.T
    return np.clip(_from_linear(linear), 0.0, 1.0).astype(np.float32)


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """sRGB in [0,1] -> HSV with H in [0,1). Vectorised, numpy only."""
    rgb = np.asarray(rgb, dtype=np.float64)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maxc = np.max(rgb, axis=-1)
    minc = np.min(rgb, axis=-1)
    delta = maxc - minc
    hue = np.zeros_like(maxc)
    nonzero = delta > 1e-12
    with np.errstate(invalid="ignore", divide="ignore"):
        red = (maxc == r) & nonzero
        green = (maxc == g) & nonzero
        blue = (maxc == b) & nonzero
        hue[red] = ((g - b)[red] / delta[red]) % 6
        hue[green] = ((b - r)[green] / delta[green]) + 2
        hue[blue] = ((r - g)[blue] / delta[blue]) + 4
    hue = hue / 6.0
    sat = np.where(maxc > 1e-12, delta / np.maximum(maxc, 1e-12), 0.0)
    return np.stack([hue, sat, maxc], axis=-1).astype(np.float32)


def luminance(rgb: np.ndarray) -> np.ndarray:
    """Rec.709 luminance of sRGB in [0,1]."""
    rgb = np.asarray(rgb, dtype=np.float64)
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)


def circular_hue_distance(h1: np.ndarray, h2: np.ndarray) -> np.ndarray:
    """Smallest circular distance on the hue circle, in [0, 0.5]."""
    d = np.abs(np.asarray(h1) - np.asarray(h2))
    return np.minimum(d, 1.0 - d)
