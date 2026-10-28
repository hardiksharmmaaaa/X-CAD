"""Fast, CPU-only tests for the detection dataset, model API, and COCO-style AP.

No network access and no real data: every image/mask is synthesised in a
``tmp_path``.  ``build_detector`` is only exercised with ``pretrained=False``.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from project4.detection import (  # noqa: F401 - import exercises the package __init__
    DetectionDataset,
    average_precision,
    box_matches,
    boxes_from_mask,
    detection_collate,
    evaluate_predictions,
    iou_matrix,
)
from project4.detection.model import num_classes_of


@pytest.fixture
def tmp_path():
    """Windows-safe stand-in for pytest's ``tmp_path``.

    On this machine pytest's shared ``pytest-of-*`` base directory can be
    non-scannable (``WinError 5: Access is denied``), which breaks the built-in
    fixture during setup.  An isolated directory avoids the shared root entirely.
    """

    directory = Path(tempfile.mkdtemp(prefix="detection_test_"))
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def _write_case(root, name, *, h=64, w=80, box=(15, 10, 35, 20)):
    """Write a synthetic RGB image and binary mask; return their paths."""

    root = Path(root)
    yy, xx = np.mgrid[0:h, 0:w]
    image = np.zeros((h, w, 3), dtype=np.uint8)
    image[..., 0] = (xx * 3 % 256).astype(np.uint8)
    image[..., 1] = (yy * 5 % 256).astype(np.uint8)
    image[..., 2] = 128

    mask = np.zeros((h, w), dtype=np.uint8)
    x0, y0, x1, y1 = box
    image[y0:y1, x0:x1] = 255
    mask[y0:y1, x0:x1] = 255

    image_path = root / f"{name}.png"
    mask_path = root / f"{name}_mask.png"
    Image.fromarray(image, mode="RGB").save(image_path)
    Image.fromarray(mask, mode="L").save(mask_path)
    return image_path, mask_path


def _record(rid, image_path, mask_path=None, boxes=None):
    record = {
        "id": rid,
        "domain": "source",
        "path": str(image_path),
        "mask_path": str(mask_path) if mask_path else None,
        "group_id": rid,
        "split": "train",
        "kind": "threat",
    }
    if boxes is not None:
        record["boxes"] = boxes
    return record


# --- boxes_from_mask -------------------------------------------------------


def test_boxes_from_mask_returns_exact_tight_box():
    mask = np.zeros((50, 60), dtype=np.uint8)
    mask[10:20, 15:35] = 255  # rows 10..19, cols 15..34
    assert boxes_from_mask(mask) == [[15.0, 10.0, 35.0, 20.0]]


def test_boxes_from_mask_all_zero_is_empty():
    assert boxes_from_mask(np.zeros((32, 32), dtype=np.uint8)) == []


def test_boxes_from_mask_min_area_filter():
    tiny = np.zeros((16, 16), dtype=np.uint8)
    tiny[5:7, 5:7] = 255  # 4 pixels < 16
    assert boxes_from_mask(tiny) == []


# --- DetectionDataset ------------------------------------------------------


def test_dataset_scales_boxes_and_tensors(tmp_path):
    image_path, mask_path = _write_case(tmp_path, "one", box=(15, 10, 35, 20))
    dataset = DetectionDataset([_record("r0", image_path, mask_path)], size=128, train=False)
    image, target = dataset[0]

    assert image.shape == (3, 128, 128)
    assert image.dtype == torch.float32
    assert float(image.min()) >= 0.0 and float(image.max()) <= 1.0

    assert target["boxes"].shape == (1, 4)
    assert target["labels"].tolist() == [1]
    assert target["id"] == "r0"
    assert isinstance(target["image_id"], int)

    scale_x = 128 / 80
    scale_y = 128 / 64
    expected = [15 * scale_x, 10 * scale_y, 35 * scale_x, 20 * scale_y]
    np.testing.assert_allclose(target["boxes"][0].numpy(), expected, atol=1e-4)
    assert target["area"][0].item() == pytest.approx((35 - 15) * scale_x * (20 - 10) * scale_y)

    assert dataset.classes == ["__background__", "threat"]
    assert dataset.num_classes == 2
    assert len(dataset) == 1


def test_dataset_prefers_explicit_boxes(tmp_path):
    image_path, mask_path = _write_case(tmp_path, "two", box=(15, 10, 35, 20))
    record = _record("r1", image_path, mask_path, boxes=[[0.0, 0.0, 10.0, 10.0]])
    dataset = DetectionDataset([record], size=64, train=False)
    _, target = dataset[0]
    # 64/80 in x, 64/64 in y.
    np.testing.assert_allclose(
        target["boxes"][0].numpy(), [0.0, 0.0, 8.0, 10.0], atol=1e-4
    )


def test_dataset_flip_augmentation_mirrors_boxes(tmp_path):
    image_path, mask_path = _write_case(tmp_path, "three", box=(15, 10, 35, 20))
    dataset = DetectionDataset([_record("r2", image_path, mask_path)], size=128, train=True)
    np.random.seed(1)  # first np.random.random() ~= 0.417 < 0.5 -> flips
    _, target = dataset[0]
    # Box scales to [24.0, 20.0, 56.0, 40.0] then mirrors to [72.0, 20.0, 104.0, 40.0].
    np.testing.assert_allclose(target["boxes"][0].numpy(), [72.0, 20.0, 104.0, 40.0], atol=1e-4)


def test_dataset_missing_boxes_and_mask_raises(tmp_path):
    image_path, _ = _write_case(tmp_path, "four")
    dataset = DetectionDataset([_record("r3", image_path)], size=64, train=False)
    with pytest.raises(ValueError, match="boxes"):
        _ = dataset[0]


def test_detection_collate_shapes(tmp_path):
    image_path, mask_path = _write_case(tmp_path, "five", box=(15, 10, 35, 20))
    dataset = DetectionDataset([_record("r4", image_path, mask_path)], size=64, train=False)
    images, targets = detection_collate([dataset[0], dataset[0]])
    assert len(images) == 2 and len(targets) == 2
    assert images[0].shape == (3, 64, 64)
    assert targets[1]["boxes"].shape == (1, 4)


# --- IoU / matching / AP ---------------------------------------------------


def test_iou_matrix_known_values():
    a = [[0.0, 0.0, 10.0, 10.0]]
    b = [[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0], [5.0, 5.0, 15.0, 15.0]]
    matrix = iou_matrix(a, b)
    assert matrix.shape == (1, 3)
    assert matrix[0, 0] == pytest.approx(1.0)
    assert matrix[0, 1] == pytest.approx(0.0)
    assert matrix[0, 2] == pytest.approx(25.0 / 175.0)


def test_iou_matrix_empty_inputs():
    assert iou_matrix([], [[0, 0, 1, 1]]).shape == (0, 1)
    assert iou_matrix([[0, 0, 1, 1]], []).shape == (1, 0)


def test_box_matches_greedy_highest_score():
    gt = [[0.0, 0.0, 10.0, 10.0]]
    preds = [[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0]]
    scores = [0.4, 0.9]  # second prediction has the higher score
    tp, sorted_scores, n_gt = box_matches(preds, scores, gt, iou_threshold=0.5)
    assert n_gt == 1
    assert tp.tolist() == [True, False]
    np.testing.assert_allclose(sorted_scores, [0.9, 0.4])
    assert tp.sum() == 1


def test_average_precision_perfect_single_gt():
    # 1 GT, a true positive plus a false positive -> AP 1.0.
    tp = np.array([True, False])
    assert average_precision(tp, np.array([0.9, 0.5]), 1) == pytest.approx(1.0)


def test_average_precision_partial_two_gt():
    # 2 GT but only one matched -> recall caps at 0.5, AP 0.5.
    tp = np.array([True, False])
    assert average_precision(tp, np.array([0.9, 0.8]), 2) == pytest.approx(0.5)


def test_average_precision_all_missed_is_zero():
    assert average_precision(np.array([False, False]), np.array([0.9, 0.8]), 1) == 0.0


def test_average_precision_no_gt_is_nan():
    assert np.isnan(average_precision(np.array([True]), np.array([0.9]), 0))


# --- evaluate_predictions --------------------------------------------------


def test_evaluate_predictions_keys_and_ranges():
    gt = [{"boxes": np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=float)}]
    pred = [
        {
            "boxes": np.array([[0, 0, 10, 10], [20, 20, 30, 30], [50, 50, 60, 60]], dtype=float),
            "scores": np.array([0.9, 0.8, 0.7]),
        }
    ]
    result = evaluate_predictions(pred, gt, iou_thresholds=(0.5, 0.75), score_threshold=0.05)

    assert {"ap50", "ap75", "map", "precision", "recall", "n_images", "n_gt", "n_pred"} <= set(
        result
    )
    assert result["ap50"] == pytest.approx(1.0)
    assert result["ap75"] == pytest.approx(1.0)
    assert result["map"] == pytest.approx(1.0)
    assert result["n_images"] == 1
    assert result["n_gt"] == 2
    assert result["n_pred"] == 3
    assert result["precision"] == pytest.approx(2.0 / 3.0)
    assert result["recall"] == pytest.approx(1.0)
    assert 0.0 <= result["precision"] <= 1.0
    assert 0.0 <= result["recall"] <= 1.0


def test_evaluate_predictions_no_match_is_zero():
    gt = [{"boxes": np.array([[0, 0, 10, 10]], dtype=float)}]
    pred = [{"boxes": np.array([[100, 100, 110, 110]], dtype=float), "scores": np.array([0.9])}]
    result = evaluate_predictions(pred, gt, score_threshold=0.05)
    assert result["ap50"] == 0.0
    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["n_gt"] == 1
    assert result["n_pred"] == 1


def test_evaluate_predictions_score_threshold_filters():
    gt = [{"boxes": np.array([[0, 0, 10, 10]], dtype=float)}]
    pred = [{"boxes": np.array([[0, 0, 10, 10]], dtype=float), "scores": np.array([0.01])}]
    result = evaluate_predictions(pred, gt, score_threshold=0.05)
    assert result["n_pred"] == 0
    assert result["recall"] == 0.0


def test_evaluate_predictions_requires_alignment():
    with pytest.raises(ValueError, match="aligned"):
        evaluate_predictions([], [{"boxes": np.zeros((0, 4))}])


# --- model construction (CPU, no download) ---------------------------------


def test_build_detector_cpu_without_pretrained():
    from project4.detection import build_detector

    model = build_detector(
        num_classes=2, pretrained=False, min_size=64, max_size=64, device="cpu"
    )
    assert num_classes_of(model) == 2
    assert next(model.parameters()).device.type == "cpu"
