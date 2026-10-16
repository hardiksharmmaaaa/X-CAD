"""Hand-rolled COCO-style detection metrics (no ``pycocotools`` dependency).

Implements pairwise IoU, greedy highest-score matching, all-point interpolated
average precision, and a small ``evaluate_predictions`` / ``evaluate_detector``
front end.  The single class makes the metric unambiguous: label 1 is the only
foreground class, and every unmatched prediction is a false positive.
"""

from __future__ import annotations

import numpy as np

from ..utils.logging import get_logger

LOGGER = get_logger("detection")


def _as_boxes(boxes) -> np.ndarray:
    return np.asarray(boxes, dtype=np.float64).reshape(-1, 4)


def iou_matrix(boxes_a, boxes_b) -> np.ndarray:
    """Return the ``(Na, Nb)`` matrix of IoU values between two box sets."""

    a = _as_boxes(boxes_a)
    b = _as_boxes(boxes_b)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)

    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0.0, None) * np.clip(y1 - y0, 0.0, None)

    area_a = np.clip(a[:, 2] - a[:, 0], 0.0, None) * np.clip(a[:, 3] - a[:, 1], 0.0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0.0, None) * np.clip(b[:, 3] - b[:, 1], 0.0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def box_matches(
    pred_boxes,
    pred_scores,
    gt_boxes,
    *,
    iou_threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Greedy highest-score matching of predictions to ground-truth boxes.

    Returns ``(tp_flags, scores_sorted, n_gt)`` where ``tp_flags`` is ordered by
    descending prediction score.  A ground-truth box can be matched at most once,
    so duplicate predictions of the same object count as false positives.
    """

    pred_boxes = _as_boxes(pred_boxes)
    pred_scores = np.asarray(pred_scores, dtype=np.float64).reshape(-1)
    gt_boxes = _as_boxes(gt_boxes)
    n_gt = int(gt_boxes.shape[0])

    if pred_boxes.shape[0] == 0:
        return np.zeros((0,), dtype=bool), np.zeros((0,), dtype=np.float64), n_gt
    if pred_scores.shape[0] != pred_boxes.shape[0]:
        raise ValueError("pred_boxes and pred_scores must have the same length")

    order = np.argsort(-pred_scores, kind="stable")
    pred_boxes = pred_boxes[order]
    scores = pred_scores[order]

    matched = np.zeros(n_gt, dtype=bool)
    tp = np.zeros(pred_boxes.shape[0], dtype=bool)
    if n_gt == 0:
        return tp, scores, n_gt

    ious = iou_matrix(pred_boxes, gt_boxes)
    for i in range(pred_boxes.shape[0]):
        best_iou = -1.0
        best_j = -1
        for j in range(n_gt):
            if matched[j]:
                continue
            if ious[i, j] > best_iou:
                best_iou = float(ious[i, j])
                best_j = j
        if best_j >= 0 and best_iou >= iou_threshold:
            matched[best_j] = True
            tp[i] = True
    return tp, scores, n_gt


def average_precision(tp_flags, scores, n_gt: int) -> float:
    """All-point interpolated average precision; ``nan`` when there is no GT."""

    if n_gt == 0:
        return float("nan")

    tp = np.asarray(tp_flags, dtype=bool).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if tp.shape[0] == 0:
        return 0.0

    order = np.argsort(-scores, kind="stable")
    tp = tp[order]

    tp_cum = np.cumsum(tp).astype(np.float64)
    fp_cum = np.cumsum(~tp).astype(np.float64)
    recall = tp_cum / float(n_gt)
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1.0)

    # Make precision monotonically decreasing (precision envelope).
    precision = np.maximum.accumulate(precision[::-1])[::-1]

    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(mpre.shape[0] - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])

    steps = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[steps + 1] - mrec[steps]) * mpre[steps + 1]))


def _accumulate(predictions, ground_truths, iou_threshold: float, score_threshold: float):
    """Collect TP flags / scores across images plus TP/FP/GT totals."""

    all_tp: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    total_gt = 0
    tp_total = 0
    pred_total = 0
    for pred, gt in zip(predictions, ground_truths):
        gt_boxes = _as_boxes(gt.get("boxes", []))
        pred_boxes = _as_boxes(pred.get("boxes", []))
        pred_scores = np.asarray(pred.get("scores", []), dtype=np.float64).reshape(-1)
        keep = pred_scores >= score_threshold
        pred_boxes, pred_scores = pred_boxes[keep], pred_scores[keep]

        tp, scores, n_gt = box_matches(
            pred_boxes, pred_scores, gt_boxes, iou_threshold=iou_threshold
        )
        all_tp.append(tp)
        all_scores.append(scores)
        total_gt += n_gt
        tp_total += int(tp.sum())
        pred_total += int(tp.shape[0])

    if all_tp:
        tp_flags = np.concatenate(all_tp)
        scores = np.concatenate(all_scores)
    else:
        tp_flags = np.zeros((0,), dtype=bool)
        scores = np.zeros((0,), dtype=np.float64)
    return tp_flags, scores, total_gt, tp_total, pred_total


def evaluate_predictions(
    predictions,
    ground_truths,
    *,
    iou_thresholds=(0.5, 0.75),
    score_threshold: float = 0.05,
) -> dict:
    """Compute AP/AP50/AP75 plus precision and recall over aligned image lists.

    ``predictions[i]`` is ``{"boxes": (N, 4), "scores": (N,)}`` and
    ``ground_truths[i]`` is ``{"boxes": (M, 4)}`` for the same image ``i``.
    """

    if len(predictions) != len(ground_truths):
        raise ValueError("predictions and ground_truths must be aligned per image")

    thresholds = tuple(float(t) for t in iou_thresholds)
    aps: dict[float, float] = {}
    for threshold in thresholds:
        tp_flags, scores, n_gt, _, _ = _accumulate(
            predictions, ground_truths, threshold, score_threshold
        )
        aps[threshold] = average_precision(tp_flags, scores, n_gt)

    values = list(aps.values())
    map_value = float(np.nanmean(values)) if any(not np.isnan(v) for v in values) else float("nan")

    primary = thresholds[0] if thresholds else 0.5
    tp_flags, scores, n_gt, tp_total, pred_total = _accumulate(
        predictions, ground_truths, primary, score_threshold
    )
    precision = tp_total / pred_total if pred_total else 0.0
    recall = tp_total / n_gt if n_gt else 0.0

    return {
        "ap50": float(aps.get(0.5, float("nan"))),
        "ap75": float(aps.get(0.75, float("nan"))),
        "map": map_value,
        "precision": float(precision),
        "recall": float(recall),
        "n_images": int(len(predictions)),
        "n_gt": int(n_gt),
        "n_pred": int(pred_total),
    }


def evaluate_detector(
    model,
    records,
    *,
    size: int = 512,
    device: str = "cuda",
    score_threshold: float = 0.05,
    iou_thresholds=(0.5, 0.75),
    max_images: int = 0,
) -> dict:
    """Run ``predict`` over a ``DetectionDataset`` and score the result."""

    from .dataset import DetectionDataset
    from .model import predict

    records = list(records)
    if max_images > 0:
        records = records[:max_images]
    dataset = DetectionDataset(records, size=size, train=False)

    predictions = []
    ground_truths = []
    for index in range(len(dataset)):
        image, target = dataset[index]
        result = predict(model, image, score_threshold=score_threshold, device=device)
        predictions.append({"boxes": result["boxes"], "scores": result["scores"]})
        ground_truths.append({"boxes": target["boxes"].numpy()})

    return evaluate_predictions(
        predictions,
        ground_truths,
        iou_thresholds=iou_thresholds,
        score_threshold=score_threshold,
    )
