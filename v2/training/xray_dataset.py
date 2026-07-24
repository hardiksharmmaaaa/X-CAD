import os
import json
import random
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset


class XRayDataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        image_size: int = 1024,
        load_annotations: bool = False,
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.image_size = image_size
        self.load_annotations = load_annotations

        image_extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
        self.image_paths = sorted([
            p for p in self.data_dir.rglob("*")
            if p.suffix.lower() in image_extensions
        ])
        if len(self.image_paths) == 0:
            raise ValueError(f"No images found in {data_dir}")

        if load_annotations:
            self.annotations = self._load_annotations()
        else:
            self.annotations = None

    def _load_annotations(self):
        annot_dir = self.data_dir / "annotations"
        annotations = {}
        if annot_dir.exists():
            for annot_file in annot_dir.glob("*.json"):
                with open(annot_file) as f:
                    data = json.load(f)
                    annotations[annot_file.stem] = data
        return annotations

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        image = image.resize((self.image_size, self.image_size), Image.LANCZOS)
        pixel_values = torch.from_numpy(
            (np.array(image).astype(np.float32) / 127.5 - 1.0)
        ).permute(2, 0, 1)

        result = {"pixel_values": pixel_values, "image_path": str(img_path)}

        if self.annotations and img_path.stem in self.annotations:
            result["annotations"] = self.annotations[img_path.stem]

        return result


import numpy as np
