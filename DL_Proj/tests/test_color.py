"""Tests for colour conversions (round-trip, hue wraparound)."""

from __future__ import annotations

import numpy as np

from project4.utils.color import (
    circular_hue_distance,
    lab_to_rgb,
    luminance,
    rgb_to_hsv,
    rgb_to_lab,
)


def test_lab_round_trip_is_close():
    rng = np.random.default_rng(0)
    rgb = rng.random((16, 16, 3)).astype(np.float32)
    recovered = lab_to_rgb(rgb_to_lab(rgb))
    assert np.abs(recovered - rgb).max() < 2e-3


def test_luminance_bounds_and_ordering():
    rgb = np.array([[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]], dtype=np.float32)
    values = luminance(rgb)
    assert values[0, 0] == 0.0
    assert abs(values[0, 1] - 1.0) < 1e-6


def test_hsv_hue_is_in_range_and_wraps():
    rgb = np.array([[[1.0, 0.0, 0.0], [1.0, 0.0, 1.0]]], dtype=np.float32)  # red, magenta
    hsv = rgb_to_hsv(rgb)
    assert 0.0 <= hsv[..., 0].min() and hsv[..., 0].max() < 1.0
    # red (~0) and magenta (~0.83) are close across the wraparound
    assert circular_hue_distance(hsv[0, 0, 0], hsv[0, 1, 0]) < 0.25
