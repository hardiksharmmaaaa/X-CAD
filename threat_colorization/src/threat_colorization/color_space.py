"""Image loading, hashing, and CIE Lab conversion used by the training pipeline."""

import hashlib

import numpy as np
from PIL import Image

RGB_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
WHITE = np.array([0.95047, 1.0, 1.08883])


def rgb_to_lab(rgb):
    """Convert an sRGB uint8 HWC image to CIE Lab float32 (D65 white)."""
    value = np.asarray(rgb, dtype=np.float64) / 255.0
    linear = np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)
    xyz = (linear @ RGB_XYZ.T) / WHITE
    delta = 6 / 29
    transformed = np.where(
        xyz > delta**3,
        np.cbrt(xyz),
        xyz / (3 * delta**2) + 4 / 29,
    )
    return np.stack(
        (
            116 * transformed[..., 1] - 16,
            500 * (transformed[..., 0] - transformed[..., 1]),
            200 * (transformed[..., 1] - transformed[..., 2]),
        ),
        axis=-1,
    ).astype(np.float32)


def lab_to_rgb(lab):
    """Convert CIE Lab values to clipped sRGB float32 values in [0, 1]."""
    lab = np.asarray(lab, dtype=np.float64)
    fy = (lab[..., 0] + 16) / 116
    transformed = np.stack(
        (fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200), axis=-1
    )
    delta = 6 / 29
    xyz = np.where(
        transformed > delta,
        transformed**3,
        3 * delta**2 * (transformed - 4 / 29),
    ) * WHITE
    linear = xyz @ np.linalg.inv(RGB_XYZ).T
    srgb = np.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * np.maximum(linear, 0) ** (1 / 2.4) - 0.055,
    )
    return np.clip(srgb, 0, 1).astype(np.float32)


def read_image(path, color_target=False):
    """Read a single-frame 8-bit grayscale/RGB image as RGB."""
    with Image.open(path) as image:
        if getattr(image, "n_frames", 1) != 1 or image.mode not in ("L", "RGB"):
            raise ValueError(f"{path}: expected a single 8-bit L/RGB image without transparency.")
        if image.getexif().get(274, 1) != 1:
            raise ValueError(f"{path}: normalize EXIF orientation before indexing.")
        rgb = np.asarray(image.convert("RGB")).copy()
    if color_target and np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(
        rgb[..., 1], rgb[..., 2]
    ):
        raise ValueError(f"{path}: grayscale target has no colors to learn.")
    return rgb


def pixel_hash(rgb):
    """Hash decoded pixels, including the array shape."""
    digest = hashlib.sha256(str(rgb.shape).encode("ascii"))
    digest.update(rgb.tobytes())
    return digest.hexdigest()
