"""project4.detection - single-class threat detector, training, and COCO-style AP.

The detector is a torchvision Faster R-CNN R50-FPN with a fresh two-way head
(background + one ``threat`` class).  Ground-truth boxes come from the tight
bounding box of each binary mask, and AP is computed without ``pycocotools``.
"""

from __future__ import annotations

from .dataset import DetectionDataset, boxes_from_mask, detection_collate
from .evaluate import (
    average_precision,
    box_matches,
    evaluate_detector,
    evaluate_predictions,
    iou_matrix,
)
from .model import build_detector, load_detector, predict, train_detector

__all__ = [
    "DetectionDataset",
    "average_precision",
    "box_matches",
    "boxes_from_mask",
    "build_detector",
    "detection_collate",
    "evaluate_detector",
    "evaluate_predictions",
    "iou_matrix",
    "load_detector",
    "predict",
    "train_detector",
]
