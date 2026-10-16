"""Compose generated threats onto benign backgrounds to build detection data.

Two modes:

* ``isolated`` -- keep each generated threat on its own neutral background and
  emit the threat's tight box (simple, and enough for the D0 vs D1 study).
* ``scene`` -- paste generated threats onto a procedurally generated benign
  baggage-like background, producing multi-object scenes.

The threat's alpha comes from the projection mask carried through generation, so
the paste and the box are geometrically consistent.
"""

from __future__ import annotations

import numpy as np

from ..utils.io import load_image, save_image, save_json
from ..utils.logging import get_logger

LOGGER = get_logger("compose")

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


def _resize(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    w, h = size
    if (image.shape[1], image.shape[0]) == (w, h):
        return image
    if cv2 is not None:
        interpolation = cv2.INTER_NEAREST if image.ndim == 2 else cv2.INTER_AREA
        return cv2.resize(image, (w, h), interpolation=interpolation)
    from PIL import Image

    return np.array(Image.fromarray(image).resize((w, h)))


def tight_box(alpha: np.ndarray) -> list[float] | None:
    ys, xs = np.where(np.asarray(alpha) > 0)
    if xs.size == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max()) + 1.0, float(ys.max()) + 1.0]


def procedural_background(canvas: int, rng: np.random.Generator) -> np.ndarray:
    """A benign X-ray-like background: soft blobs with plausible attenuation tones."""
    width = height = canvas
    base = rng.integers(40, 90)
    canvas_img = np.full((height, width, 3), base, dtype=np.float32)
    canvas_img += rng.normal(0, 6, canvas_img.shape).astype(np.float32)
    palette = [
        (200, 170, 120), (120, 200, 190), (90, 110, 200), (210, 120, 110),
        (170, 210, 110), (140, 140, 220),
    ]
    for _ in range(int(rng.integers(4, 9))):
        colour = np.array(palette[int(rng.integers(len(palette)))], dtype=np.float32)
        centre = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        axes = (int(rng.integers(canvas // 12, canvas // 4)), int(rng.integers(canvas // 12, canvas // 4)))
        angle = float(rng.uniform(0, 180))
        layer = np.zeros((height, width), dtype=np.uint8)
        if cv2 is not None:
            cv2.ellipse(layer, centre, axes, angle, 0, 360, 255, -1)
            layer = cv2.GaussianBlur(layer, (0, 0), sigmaX=canvas / 60.0)
        else:  # pragma: no cover
            yy, xx = np.mgrid[0:height, 0:width]
            layer = (
                ((xx - centre[0]) / max(1, axes[0])) ** 2 + ((yy - centre[1]) / max(1, axes[1])) ** 2 <= 1
            ).astype(np.uint8) * 255
        weight = (layer.astype(np.float32) / 255.0)[..., None] * 0.8
        canvas_img = canvas_img * (1 - weight) + colour * weight
    return np.clip(canvas_img, 0, 255).astype(np.uint8)


def paste_threat(
    threat_rgb: np.ndarray,
    alpha: np.ndarray,
    background: np.ndarray,
    *,
    scale: float,
    rng: np.random.Generator,
    feather: bool = True,
) -> tuple[np.ndarray, list[float] | None]:
    canvas = background.shape[0]
    side = max(8, int(round(canvas * scale)))
    threat = _resize(threat_rgb, (side, side))
    mask = _resize(alpha, (side, side))
    mask_f = (mask > 0).astype(np.float32)
    if feather and cv2 is not None:
        mask_f = cv2.GaussianBlur(mask_f, (0, 0), sigmaX=max(1.0, side / 64.0))

    max_x = max(0, canvas - side)
    max_y = max(0, canvas - side)
    x = int(rng.integers(0, max_x + 1))
    y = int(rng.integers(0, max_y + 1))

    out = background.astype(np.float32).copy()
    region = out[y : y + side, x : x + side]
    a = mask_f[..., None]
    region[:] = region * (1 - a) + threat.astype(np.float32) * a

    ys, xs = np.where(mask_f > 0.2)
    if xs.size == 0:
        return np.clip(out, 0, 255).astype(np.uint8), None
    box = [x + float(xs.min()), y + float(ys.min()), x + float(xs.max()) + 1, y + float(ys.max()) + 1]
    return np.clip(out, 0, 255).astype(np.uint8), box


def compose_manifest(
    generated_records: list[dict],
    out_dir,
    *,
    mode: str = "scene",
    background: str = "procedural",
    canvas: int = 512,
    scale_range=(0.15, 0.35),
    count: int = 0,
    seed: int = 42,
) -> dict:
    """Compose every generated record; write images and a detection manifest."""
    from pathlib import Path

    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    for index, record in enumerate(generated_records):
        rgb = load_image(record["path"], mode="RGB")
        mask_path = record.get("mask_path")
        alpha = (
            load_image(mask_path, mode="L")
            if mask_path
            else (np.asarray(rgb).max(axis=2) > 16).astype(np.uint8) * 255
        )
        repeats = count if count > 0 else 1
        for repeat in range(repeats):
            uid = f"{record['id']}_{repeat:03d}" if repeats > 1 else record["id"]
            if mode == "isolated":
                out = rgb
                box = tight_box(alpha)
                if box is None:
                    continue
            else:
                if background == "neutral":
                    base = np.full((canvas, canvas, 3), 40, dtype=np.uint8)
                else:
                    base = procedural_background(canvas, rng)
                scale = float(rng.uniform(*scale_range))
                out, box = paste_threat(rgb, alpha, base, scale=scale, rng=rng)
                if box is None:
                    continue
            image_path = images_dir / f"{uid}.png"
            save_image(out, image_path)
            records.append(
                {
                    "id": uid,
                    "path": str(image_path),
                    "mask_path": None,
                    "domain": "synthetic",
                    "group_id": record.get("group_id", record["id"]),
                    "split": record.get("split", "train"),
                    "kind": f"composed_{mode}",
                    "boxes": [box],
                    "labels": [1],
                    "source_id": record["id"],
                }
            )
    save_json(records, out_dir / "detection_manifest.json")
    LOGGER.info("composed %d image(s) into %s (%s/%s)", len(records), out_dir, mode, background)
    return {"n": len(records), "records": records, "manifest": str(out_dir / "detection_manifest.json")}
