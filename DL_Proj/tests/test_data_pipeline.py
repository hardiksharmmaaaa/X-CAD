"""Tests for the data pipeline: crops, masks, manifests and splitting."""

from __future__ import annotations

import numpy as np
import pytest

from project4.data.crops import square_pad, tight_bbox
from project4.data.ct import _normalise, foreground_mask
from project4.data.manifests import (
    assign_splits,
    assert_no_leakage,
    make_record,
    summarize,
    validate,
)


def test_normalise_squeezes_singleton_channel():
    array = np.zeros((4, 8, 8, 1), dtype=np.float32)
    assert _normalise(array).shape == (4, 8, 8)
    assert _normalise(np.zeros((8, 8), dtype=np.float32)).shape == (1, 8, 8)


def test_foreground_mask_separates_object_from_air():
    volume = np.zeros((16, 32, 32), dtype=np.float32)
    volume[:, 8:24, 8:24] = 5.0  # a bright block in air (~0)
    mask, threshold = foreground_mask(volume, rel_eps=0.1)
    assert 0.0 < threshold < 5.0
    assert mask[:, 12, 12].all()
    assert not mask[:, 0, 0].any()


def test_tight_bbox_is_exact_and_margin_grows_box():
    mask = np.zeros((20, 30), dtype=np.uint8)
    mask[5:15, 10:25] = 255
    assert tight_bbox(mask) == (10, 5, 25, 15)
    x0, y0, x1, y1 = tight_bbox(mask, margin_frac=0.1)
    assert x0 < 10 and y0 < 5 and x1 > 25 and y1 > 15


def test_tight_bbox_rejects_empty_mask():
    with pytest.raises(ValueError):
        tight_bbox(np.zeros((5, 5), dtype=np.uint8))


def test_square_pad_outputs_square_binary_mask():
    image = np.random.randint(0, 255, (40, 60), dtype=np.uint8)
    mask = np.zeros((40, 60), dtype=np.uint8)
    mask[10:30, 20:40] = 255
    crop, crop_mask, meta = square_pad(image, mask, size=64, margin_frac=0.1)
    assert crop.shape == (64, 64)
    assert crop_mask.shape == (64, 64)
    assert set(np.unique(crop_mask)).issubset({0, 255})
    assert crop_mask.any()
    assert meta["out_size"] == 64
    assert meta["paste_xywh"][2] <= 64 and meta["paste_xywh"][3] <= 64


def test_grouped_split_has_no_leakage_and_covers_all_rows():
    records = [
        make_record(record_id=f"id{i}", domain="source", path=f"p{i}.png", group_id=f"g{i}")
        for i in range(9)
    ]
    splits = assign_splits(records, strategy="grouped", ratios=(0.6, 0.2, 0.2), seed=0)
    assert_no_leakage(splits, key="group_id")
    assert len(splits) == 9
    assert {r["split"] for r in splits} == {"train", "val", "test"}


def test_random_split_keeps_every_row():
    records = [
        make_record(record_id=f"id{i}", domain="target", path=f"p{i}.png", group_id="g")
        for i in range(10)
    ]
    splits = assign_splits(records, strategy="random", ratios=(0.7, 0.15, 0.15), seed=1)
    assert len(splits) == 10
    assert all(r["split"] in {"train", "val", "test"} for r in splits)


def test_validate_detects_duplicate_ids():
    records = [
        make_record(record_id="dup", domain="source", path="a.png", group_id="g"),
        make_record(record_id="dup", domain="source", path="b.png", group_id="g"),
    ]
    with pytest.raises(ValueError):
        validate(records)


def test_summarize_counts_by_domain_and_split():
    records = [
        make_record(record_id="a", domain="source", path="a", group_id="g1", split="train"),
        make_record(record_id="b", domain="source", path="b", group_id="g2", split="test"),
        make_record(record_id="c", domain="target", path="c", group_id="g3", split="train"),
    ]
    summary = summarize(records)
    assert summary["source"] == {"train": 1, "test": 1}
    assert summary["target"] == {"train": 1}
