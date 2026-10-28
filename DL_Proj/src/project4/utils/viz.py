"""Image-grid visualisation helpers (PIL only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .io import ensure_dir


def _to_pil(array: np.ndarray) -> Image.Image:
    array = np.asarray(array)
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    if array.ndim == 2:
        return Image.fromarray(array, mode="L").convert("RGB")
    return Image.fromarray(array[:, :, :3], mode="RGB")


def make_grid(images, labels=None, cols: int = 4, cell: int = 256, pad: int = 8,
              background: str = "white", title: str | None = None) -> np.ndarray:
    images = list(images)
    cols = max(1, min(cols, len(images) or 1))
    rows = int(np.ceil(len(images) / cols))
    header = 28 if title else 0
    band = 18 if labels else 0
    width = cols * (cell + pad) + pad
    height = header + rows * (cell + band + pad) + pad
    canvas = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.text((pad, 8), title, fill="black")
    for index, image in enumerate(images):
        row, col = divmod(index, cols)
        tile = _to_pil(image).resize((cell, cell), Image.BILINEAR)
        x = pad + col * (cell + pad)
        y = header + pad + row * (cell + band + pad)
        canvas.paste(tile, (x, y))
        if labels and index < len(labels):
            draw.text((x + 4, y + cell + 2), str(labels[index]), fill="black")
    return np.array(canvas)


def save_grid(images, path, labels=None, cols: int = 4, cell: int = 256,
              title: str | None = None) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    Image.fromarray(make_grid(images, labels=labels, cols=cols, cell=cell, title=title)).save(path)
    return path
