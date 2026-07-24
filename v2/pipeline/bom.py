import random
import numpy as np
from PIL import Image, ImageFilter


class BackgroundOcclusionModeling:
    def __init__(self, occlusion_probability: float = 0.5, fusion_alpha: float = 0.7):
        self.occlusion_probability = occlusion_probability
        self.fusion_alpha = fusion_alpha

    def _find_occluder(self, bg: Image.Image, threat_box: list[int]) -> tuple:
        bx1, by1, bx2, by2 = threat_box
        bw, bh = bx2 - bx1, by2 - by1
        candidates = []

        for _ in range(20):
            ox1 = random.randint(0, bg.width - bw // 2)
            oy1 = random.randint(0, bg.height - bh // 2)
            ox2 = min(ox1 + bw, bg.width)
            oy2 = min(oy1 + bh, bg.height)
            iou = self._compute_overlap(bx1, by1, bx2, by2, ox1, oy1, ox2, oy2)
            if 0.2 <= iou <= 0.7:
                candidates.append((ox1, oy1, ox2, oy2))
            if len(candidates) >= 3:
                break

        if not candidates:
            for _ in range(10):
                ox1 = random.randint(max(0, bx1 - bw // 2), min(bg.width - bw // 4, bx1 + bw // 2))
                oy1 = random.randint(max(0, by1 - bh // 2), min(bg.height - bh // 4, by1 + bh // 2))
                ox2 = min(ox1 + bw, bg.width)
                oy2 = min(oy1 + bh, bg.height)
                if ox2 > ox1 and oy2 > oy1:
                    candidates.append((ox1, oy1, ox2, oy2))
                    break

        if not candidates:
            return None

        return random.choice(candidates)

    def _compute_overlap(self, ax1, ay1, ax2, ay2, bx1, by1, bx2, by2):
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        inter = (ix2 - ix1) * (iy2 - iy1)
        area_a = (ax2 - ax1) * (ay2 - ay1)
        if area_a == 0:
            return 0.0
        return inter / area_a

    def apply(self, image: Image.Image, threat_box: list[int], bg_image: Image.Image) -> Image.Image:
        if random.random() > self.occlusion_probability:
            return image

        occluder_bbox = self._find_occluder(bg_image, threat_box)
        if occluder_bbox is None:
            return image

        ox1, oy1, ox2, oy2 = occluder_bbox
        occluder_patch = bg_image.crop((ox1, oy1, ox2, oy2))
        occluder_patch = occluder_patch.filter(ImageFilter.GaussianBlur(radius=3))

        result = image.copy()
        result.paste(occluder_patch, (ox1, oy1), occluder_patch if occluder_patch.mode == "RGBA" else None)

        return result
