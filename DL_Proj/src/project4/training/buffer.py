"""Image replay buffer (Shrivastava et al.) used to stabilise discriminator training."""

from __future__ import annotations

import random

import torch


class ImagePool:
    def __init__(self, pool_size: int = 50):
        self.pool_size = int(pool_size)
        self.images: list[torch.Tensor] = []

    def query(self, images: torch.Tensor) -> torch.Tensor:
        if self.pool_size <= 0:
            return images
        result = []
        for image in images:
            image = image.unsqueeze(0)
            if len(self.images) < self.pool_size:
                self.images.append(image)
                result.append(image)
            elif random.random() > 0.5:
                index = random.randint(0, self.pool_size - 1)
                result.append(self.images[index].clone())
                self.images[index] = image
            else:
                result.append(image)
        return torch.cat(result, dim=0)
