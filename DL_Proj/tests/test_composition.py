"""Tests for threat composition into detection-ready images."""

from __future__ import annotations

import numpy as np

from project4.composition import compose_manifest, paste_threat, procedural_background, tight_box
from project4.utils.io import load_image, save_image


def test_tight_box_of_empty_alpha_is_none():
    assert tight_box(np.zeros((8, 8), dtype=np.uint8)) is None


def test_tight_box_is_exclusive_and_exact():
    alpha = np.zeros((10, 10), dtype=np.uint8)
    alpha[2:7, 3:9] = 255
    assert tight_box(alpha) == [3.0, 2.0, 9.0, 7.0]


def test_procedural_background_is_uint8_and_correct_size():
    rng = np.random.default_rng(0)
    background = procedural_background(128, rng)
    assert background.shape == (128, 128, 3)
    assert background.dtype == np.uint8


def test_paste_threat_keeps_box_inside_canvas():
    rng = np.random.default_rng(1)
    threat = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    alpha = np.zeros((64, 64), dtype=np.uint8)
    alpha[10:50, 10:50] = 255
    background = procedural_background(256, rng)
    out, box = paste_threat(threat, alpha, background, scale=0.5, rng=rng)
    assert out.shape == (256, 256, 3)
    assert box is not None
    x0, y0, x1, y1 = box
    assert 0 <= x0 < x1 <= 256 and 0 <= y0 < y1 <= 256


def test_compose_manifest_isolated_mode(tmp_path):
    threat = (np.random.default_rng(2).random((32, 32, 3)) * 255).astype(np.uint8)
    alpha = np.zeros((32, 32), dtype=np.uint8)
    alpha[4:28, 6:26] = 255
    threat_path = tmp_path / "threat.png"
    mask_path = tmp_path / "threat_mask.png"
    save_image(threat, threat_path)
    save_image(alpha, mask_path)

    records = [
        {
            "id": "gen_0",
            "path": str(threat_path),
            "mask_path": str(mask_path),
            "group_id": "source:thing",
            "split": "train",
        }
    ]
    result = compose_manifest(records, tmp_path / "out", mode="isolated", seed=0)
    assert result["n"] == 1
    record = result["records"][0]
    assert load_image(record["path"], mode="RGB").shape == (32, 32, 3)
    x0, y0, x1, y1 = record["boxes"][0]
    assert (x0, y0, x1, y1) == (6.0, 4.0, 26.0, 28.0)
