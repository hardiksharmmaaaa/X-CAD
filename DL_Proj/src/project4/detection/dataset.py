"""Single-class detection dataset.

Each image is an X-ray patch that contains exactly one threat object, so the
ground-truth box is the tight bounding box of a binary alpha/mask (or an
explicit ``boxes`` list on the record).  Labels are always ``1`` because
``0`` is reserved for the background class of the detector head.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..utils.io import load_image


def boxes_from_mask(mask, *, min_area: int = 16) -> list[list[float]]:
    """Return ``[[x0, y0, x1, y1]]`` for the tight bbox of a binary mask.

    ``x1``/``y1`` are exclusive (pixel-max + 1).  An empty mask, or one whose
    foreground is smaller than ``min_area`` pixels, yields ``[]``.
    """

    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError("mask must be 2-D")
    binary = mask > 0
    if int(binary.sum()) < int(min_area):
        return []
    ys, xs = np.where(binary)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    return [[float(x0), float(y0), float(x1), float(y1)]]


def _flip_boxes_horizontal(boxes: np.ndarray, size: int) -> np.ndarray:
    """Mirror ``[x0, y0, x1, y1]`` boxes across the vertical axis of a square."""

    flipped = boxes.copy()
    flipped[:, 0] = float(size) - boxes[:, 2]
    flipped[:, 2] = float(size) - boxes[:, 0]
    return np.clip(flipped, 0.0, float(size))


class DetectionDataset(Dataset):
    """Yields ``(image, target)`` pairs for a single-class detector.

    ``records`` follow the manifest schema and must provide ``path`` plus either
    a ``boxes`` list of ``[x0, y0, x1, y1]`` or a ``mask_path`` from which the
    boxes are derived.  Images are resized with bilinear interpolation to
    ``size x size`` and boxes are scaled to match.
    """

    def __init__(self, records, *, size: int = 512, train: bool = True, class_names=("threat",)):
        self.records = list(records)
        self.size = int(size)
        self.train = bool(train)
        self.classes = ["__background__", *class_names]
        self.num_classes = 2
        self._label_cache: dict[int, np.ndarray] = {}
        for index, record in enumerate(self.records):
            if record.get("boxes") is not None:
                self._label_cache[index] = self._as_boxes(record["boxes"])

    @staticmethod
    def _as_boxes(boxes) -> np.ndarray:
        array = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        return array

    def _label_for(self, index: int) -> np.ndarray:
        if index not in self._label_cache:
            record = self.records[index]
            mask_path = record.get("mask_path")
            if not mask_path:
                raise ValueError(
                    f"record {record.get('id')!r} has neither 'boxes' nor 'mask_path'"
                )
            mask = load_image(mask_path, mode="L")
            self._label_cache[index] = self._as_boxes(boxes_from_mask(mask))
        return self._label_cache[index]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        image = load_image(record["path"], mode="RGB")
        height, width = image.shape[:2]
        image = cv2.resize(image, (self.size, self.size), interpolation=cv2.INTER_LINEAR)

        boxes = self._label_for(index).copy()
        if boxes.size:
            scale = np.array(
                [self.size / width, self.size / height, self.size / width, self.size / height],
                dtype=np.float32,
            )
            boxes = boxes * scale

        if self.train and np.random.random() < 0.5:
            image = image[:, ::-1]
            if boxes.size:
                boxes = _flip_boxes_horizontal(boxes, self.size)

        image = np.ascontiguousarray(image)
        tensor = torch.from_numpy(image).permute(2, 0, 1).float().div_(255.0)

        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32),
            "labels": torch.ones((boxes.shape[0],), dtype=torch.int64),
            "image_id": int(index),
            "area": torch.as_tensor(areas, dtype=torch.float32),
            "id": str(record["id"]),
        }
        return tensor, target


def detection_collate(batch) -> tuple[list[torch.Tensor], list[dict]]:
    """Collate detection samples into a list of images and a list of targets."""

    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    return images, targets
