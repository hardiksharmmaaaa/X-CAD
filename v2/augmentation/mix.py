import random
import numpy as np
from PIL import Image


def _rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0] / 255.0, rgb[..., 1] / 255.0, rgb[..., 2] / 255.0
    mx, mn = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
    diff = mx - mn

    h = np.zeros_like(mx)
    s = np.zeros_like(mx)
    v = mx

    mask = diff > 1e-6
    rc = np.where(mask, (mx - r) / diff, 0)
    gc = np.where(mask, (mx - g) / diff, 0)
    bc = np.where(mask, (mx - b) / diff, 0)

    h = np.where(
        (r == mx) & mask, (60 * (bc - gc)) % 360,
        np.where(
            (g == mx) & mask, 60 * (2 + rc - bc),
            np.where((b == mx) & mask, 60 * (4 + gc - rc), h)
        )
    )
    s = np.where(mask, diff / mx, 0)

    return np.stack([h, s, v], axis=-1)


def _hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    h = h / 60.0
    hi = np.floor(h).astype(np.int32) % 6
    f = h - np.floor(h)

    p = v * (1 - s)
    q = v * (1 - f * s)
    t = v * (1 - (1 - f) * s)

    r = np.where(hi == 0, v, np.where(hi == 1, q, np.where(hi == 2, p, np.where(hi == 3, p, np.where(hi == 4, t, v)))))
    g = np.where(hi == 0, t, np.where(hi == 1, v, np.where(hi == 2, v, np.where(hi == 3, q, np.where(hi == 4, p, p)))))
    b = np.where(hi == 0, p, np.where(hi == 1, p, np.where(hi == 2, t, np.where(hi == 3, v, np.where(hi == 4, v, q)))))

    return np.stack([r, g, b], axis=-1) * 255


MATERIAL_RANGES = {
    "organic": {"hue": (10, 40), "sat": (0.3, 0.7)},
    "inorganic": {"hue": (90, 150), "sat": (0.2, 0.6)},
    "metal": {"hue": (180, 260), "sat": (0.1, 0.4)},
    "dense_metal": {"hue": (0, 10), "sat": (0.0, 0.2)},
}


def _classify_material_pixels(hsv: np.ndarray) -> dict:
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    materials = {}
    for name, ranges in MATERIAL_RANGES.items():
        hmin, hmax = ranges["hue"]
        smin, smax = ranges["sat"]
        if hmin > hmax:
            mask = (h >= hmin) | (h <= hmax)
        else:
            mask = (h >= hmin) & (h <= hmax)
        mask = mask & (s >= smin) & (s <= smax)
        materials[name] = mask
    return materials


def apply_mix_augmentation(image: Image.Image, strength: float = 1.0) -> Image.Image:
    img = np.array(image.convert("RGB")).astype(np.float32)
    hsv = _rgb_to_hsv(img)

    materials = _classify_material_pixels(hsv)

    h_shift = np.random.uniform(-15, 15) * strength
    s_scale = np.random.uniform(0.8, 1.2) * strength

    perturbation = np.zeros_like(hsv)
    perturbation[..., 0] = h_shift
    perturbation[..., 1] = hsv[..., 1] * s_scale

    for mat_name, mask in materials.items():
        if mask.any():
            mat_h_shift = h_shift * np.random.uniform(0.5, 1.5)
            hsv[..., 0] = np.where(mask, (hsv[..., 0] + mat_h_shift) % 360, hsv[..., 0])
            mat_s_scale = s_scale * np.random.uniform(0.7, 1.3)
            hsv[..., 1] = np.where(mask, np.clip(hsv[..., 1] * mat_s_scale, 0, 1), hsv[..., 1])

    thresh_v = 180
    dense_metal_mask = hsv[..., 2] < thresh_v / 255.0
    hsv[..., 2] = np.where(dense_metal_mask, np.clip(hsv[..., 2] * np.random.uniform(0.9, 1.1), 0, 1), hsv[..., 2])

    result = _hsv_to_rgb(hsv)
    result = np.clip(result, 0, 255).astype(np.uint8)
    return Image.fromarray(result)


class MIXAugmentation:
    def __init__(self, probability: float = 0.5, strength_range: tuple = (0.3, 1.0)):
        self.probability = probability
        self.strength_range = strength_range

    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() > self.probability:
            return image
        strength = random.uniform(*self.strength_range)
        return apply_mix_augmentation(image, strength)

    def apply_batch(self, images: list) -> list:
        return [self(img) for img in images]
