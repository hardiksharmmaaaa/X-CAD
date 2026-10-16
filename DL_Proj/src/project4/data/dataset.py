"""Torch datasets for unpaired image-to-image translation."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from ..utils.io import load_image


def to_tensor(array: np.ndarray, *, channels: int) -> torch.Tensor:
    array = np.asarray(array)
    if channels == 1 and array.ndim == 3:
        array = array[..., 0]
    tensor = torch.from_numpy(np.ascontiguousarray(array)).float().div_(127.5).sub_(1.0)
    if channels == 1:
        tensor = tensor.unsqueeze(0)
    else:
        tensor = tensor.permute(2, 0, 1)
    return tensor


def _load_gray(path, size):
    image = load_image(path, mode="L")
    if image.shape[0] != size or image.shape[1] != size:
        import cv2

        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    return image


def _load_rgb(path, size):
    image = load_image(path, mode="RGB")
    if image.shape[0] != size or image.shape[1] != size:
        import cv2

        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    return image


class UnpairedTranslationDataset(Dataset):
    """Yields one source and one independently sampled target per item."""

    def __init__(self, source_records, target_records, *, size=256, augment=True, seed=0):
        if not source_records:
            raise ValueError("source_records is empty")
        if not target_records:
            raise ValueError("target_records is empty")
        self.source = list(source_records)
        self.target = list(target_records)
        self.size = size
        self.augment = augment
        self._rng = np.random.default_rng(seed)
        self.length = max(len(self.source), len(self.target))

    def __len__(self):
        return self.length

    def _augment(self, a, b):
        if self._rng.random() < 0.5:
            a = a[:, ::-1]
            b = b[:, ::-1]
        return np.ascontiguousarray(a), np.ascontiguousarray(b)

    def __getitem__(self, index):
        source = self.source[index % len(self.source)]
        target = self.target[int(self._rng.integers(len(self.target)))]
        a = _load_gray(source["path"], self.size)
        b = _load_rgb(target["path"], self.size)
        if self.augment:
            a, b = self._augment(a, b)
        return {
            "A": to_tensor(a, channels=1),
            "B": to_tensor(b, channels=3),
            "A_id": source["id"],
            "B_id": target["id"],
        }


def unpaired_collate(batch):
    return {
        "A": torch.stack([item["A"] for item in batch]),
        "B": torch.stack([item["B"] for item in batch]),
        "A_id": [item["A_id"] for item in batch],
        "B_id": [item["B_id"] for item in batch],
    }


class GrayImageDataset(Dataset):
    """Deterministic single-domain dataset used for generation/evaluation."""

    def __init__(self, records, *, size=256):
        self.records = list(records)
        self.size = size

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image = _load_gray(record["path"], self.size)
        return {
            "A": to_tensor(image, channels=1),
            "id": record["id"],
            "path": record["path"],
        }
