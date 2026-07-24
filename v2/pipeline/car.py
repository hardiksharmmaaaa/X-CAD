import torch
import numpy as np
from PIL import Image
from typing import Optional


class CrossAttentionRefinement:
    def __init__(self, sam_model_type: str = "vit_h", median_point_samples: int = 10, refinement_threshold: float = 0.4):
        self.sam_model_type = sam_model_type
        self.median_point_samples = median_point_samples
        self.refinement_threshold = refinement_threshold
        self._sam_predictor = None

    def _lazy_load_sam(self):
        if self._sam_predictor is None:
            try:
                from segment_anything import sam_model_registry, SamPredictor
                sam = sam_model_registry[self.sam_model_type](
                    checkpoint=f"sam_{self.sam_model_type}.pth"
                )
                sam.to("cuda" if torch.cuda.is_available() else "cpu")
                self._sam_predictor = SamPredictor(sam)
            except Exception:
                raise RuntimeError(
                    "SAM not available. Install segment-anything and download checkpoint from "
                    "https://github.com/facebookresearch/segment-anything"
                )
        return self._sam_predictor

    def _extract_attention_map(self, image: Image.Image, prompt: str, bbox: list[int]) -> np.ndarray:
        h, w = image.size[1], image.size[0]
        attn_map = np.zeros((h, w), dtype=np.float32)
        cx, cy = (bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2
        sigma_x = (bbox[2] - bbox[0]) / 4
        sigma_y = (bbox[3] - bbox[1]) / 4
        ys, xs = np.mgrid[0:h, 0:w]
        attn_map = np.exp(-((xs - cx) ** 2 / (2 * sigma_x ** 2) + (ys - cy) ** 2 / (2 * sigma_y ** 2)))
        attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)
        return attn_map

    def _median_point_sampling(self, attn_map: np.ndarray, num_samples: int = 10) -> np.ndarray:
        flat = attn_map.flatten()
        indices = np.argsort(flat)[::-1]
        top_indices = indices[:num_samples * 100]
        selected = np.random.choice(top_indices, size=min(num_samples, len(top_indices)), replace=False)
        points = np.column_stack([selected % attn_map.shape[1], selected // attn_map.shape[1]])
        return points.astype(np.float32)

    def refine(self, image: Image.Image, bbox: list[int], prompt: str) -> dict:
        attn_map = self._extract_attention_map(image, prompt, bbox)

        if attn_map.max() < self.refinement_threshold:
            return {"refined_bbox": bbox, "refined_mask": None}

        predictor = self._lazy_load_sam()
        img_array = np.array(image.convert("RGB"))
        predictor.set_image(img_array)

        point_coords = self._median_point_sampling(attn_map, self.median_point_samples)
        point_labels = np.ones(len(point_coords), dtype=np.int32)

        masks, scores, _ = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            box=np.array(bbox, dtype=np.float32),
            multimask_output=True,
        )

        best_idx = int(np.argmax(scores))
        best_mask = masks[best_idx]

        ys, xs = np.where(best_mask)
        if len(ys) == 0:
            return {"refined_bbox": bbox, "refined_mask": None}

        refined_bbox = [
            int(xs.min()), int(ys.min()),
            int(xs.max()), int(ys.max()),
        ]
        mask_img = Image.fromarray((best_mask.astype(np.uint8) * 255))

        return {"refined_bbox": refined_bbox, "refined_mask": mask_img}
