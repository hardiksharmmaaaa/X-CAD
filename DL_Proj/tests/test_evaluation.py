"""Fast, offline tests for the evaluation metrics (no network, no real data)."""

from __future__ import annotations

import colorsys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from project4.evaluation import (
    FeatureExtractor,
    bootstrap_ci,
    channel_histograms,
    colour_report,
    compare_models,
    edge_map,
    extract_features,
    frechet_distance,
    histogram_intersection,
    kid,
    paired_bootstrap_ci,
    structure_preservation,
    structure_report,
    wasserstein_1d,
)
from project4.utils.io import save_image


def _solid_rgb(
    hue: float, size: int = 32, saturation: float = 1.0, value: float = 1.0
) -> np.ndarray:
    r, g, b = colorsys.hsv_to_rgb(hue, saturation, value)
    image = np.zeros((size, size, 3), dtype=np.uint8)
    image[..., 0] = round(r * 255)
    image[..., 1] = round(g * 255)
    image[..., 2] = round(b * 255)
    return image


def _texture(seed: int = 0, size: int = 32) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    ramp = (xx + yy) / (2.0 * size - 2.0)
    return np.clip(0.6 * ramp + 0.4 * rng.random((size, size)), 0.0, 1.0)


# --------------------------------------------------------------------------- FID / KID
def test_frechet_zero_for_identical_features() -> None:
    rng = np.random.default_rng(0)
    features = rng.normal(size=(64, 16))
    assert frechet_distance(features, features) == pytest.approx(0.0, abs=1e-8)


def test_frechet_matches_mean_shift_and_is_finite_when_singular() -> None:
    rng = np.random.default_rng(1)
    shift = np.linspace(-1.0, 1.0, 16)
    expected = float(shift @ shift)

    full_rank = rng.normal(size=(64, 16))
    assert frechet_distance(full_rank, full_rank + shift) == pytest.approx(expected, rel=1e-6)

    # D > N makes the covariance singular; the estimate must stay finite and correct.
    singular = rng.normal(size=(8, 32))
    singular_shift = np.linspace(-1.0, 1.0, 32)
    value = frechet_distance(singular, singular + singular_shift)
    assert np.isfinite(value)
    assert value == pytest.approx(float(singular_shift @ singular_shift), rel=1e-6)


def test_kid_identical_is_near_zero_and_shifted_is_larger() -> None:
    rng = np.random.default_rng(2)
    features = rng.normal(size=(128, 16))
    identical_mean, identical_std = kid(features, features, subsets=40, seed=0)
    shifted_mean, shifted_std = kid(features, features + 2.0, subsets=40, seed=0)

    assert np.isfinite(identical_mean) and np.isfinite(identical_std)
    assert np.isfinite(shifted_mean) and np.isfinite(shifted_std)
    assert abs(identical_mean) < 0.25
    assert shifted_mean > identical_mean + 1.0


# ------------------------------------------------------------------------------ colour
def test_wasserstein_identical_is_zero_and_grows_with_shift() -> None:
    hist = np.zeros(16)
    hist[3] = 1.0
    assert wasserstein_1d(hist, hist) == pytest.approx(0.0)

    near = np.zeros(16)
    near[4] = 1.0
    far = np.zeros(16)
    far[9] = 1.0
    assert 0.0 < wasserstein_1d(hist, near) < wasserstein_1d(hist, far)


def test_wasserstein_acknowledges_bin_positions() -> None:
    hist = np.zeros(4)
    hist[0] = 1.0
    moved = np.zeros(4)
    moved[1] = 1.0
    unit = wasserstein_1d(hist, moved)
    scaled = wasserstein_1d(hist, moved, support=np.array([0.0, 0.25, 0.5, 0.75]))
    assert unit == pytest.approx(1.0)
    assert scaled == pytest.approx(0.25)


def test_histogram_intersection_bounds() -> None:
    hist = np.array([0.25, 0.25, 0.25, 0.25])
    shifted = np.array([0.0, 0.5, 0.5, 0.0])
    assert histogram_intersection(hist, hist) == pytest.approx(1.0)
    assert 0.0 < histogram_intersection(hist, shifted) < 1.0
    assert histogram_intersection(hist, np.array([1.0, 0.0, 0.0, 0.0])) == pytest.approx(0.25)


def test_channel_histograms_normalised_and_labelled() -> None:
    rgb_images = [
        np.repeat((_texture(seed=i) * 255).astype(np.uint8)[..., None], 3, axis=2)
        for i in range(3)
    ]

    lab = channel_histograms(rgb_images, bins=32, space="lab")
    hsv = channel_histograms(rgb_images, bins=32, space="hsv")
    assert set(lab) == {"L", "a", "b"}
    assert set(hsv) == {"H", "S", "V"}
    for histogram in list(lab.values()) + list(hsv.values()):
        assert histogram.ndim == 1
        assert histogram.sum() == pytest.approx(1.0)


def test_hue_histogram_is_circular() -> None:
    bins = 64
    red = _solid_rgb(0.0)
    almost_red = _solid_rgb(0.99)
    hue_red = channel_histograms([red], bins=bins, space="hsv")["H"]
    hue_almost = channel_histograms([almost_red], bins=bins, space="hsv")["H"]

    # Circular bins: red (bin 0) and almost-red (last bin) are neighbours.
    assert hue_red.argmax() == 0
    assert hue_almost.argmax() == bins - 1
    assert wasserstein_1d(hue_red, hue_almost) > 0.5  # naive linear distance is large ...

    report = colour_report([red], [almost_red], bins=bins)
    assert report["hsv_H"]["wasserstein"] < 0.1  # ... but the circular distance is small.
    assert report["hsv_H"]["intersection"] == pytest.approx(0.0)


def test_colour_report_keys_and_deltas() -> None:
    real = [_solid_rgb(0.5) for _ in range(2)]
    fake = [_solid_rgb(0.1) for _ in range(2)]
    report = colour_report(real, fake, bins=32)
    for space, channels in (("lab", "Lab"), ("hsv", "HSV")):
        for channel in channels:
            assert set(report[f"{space}_{channel}"]) == {"wasserstein", "intersection"}
    assert report["lab_mean_delta"] > 0.0
    assert report["lab_std_delta"] >= 0.0


# --------------------------------------------------------------------------- structure
def test_ssim_and_gradient_correlation_of_self_are_one() -> None:
    gray = (_texture(seed=7) * 255).astype(np.uint8)
    rgb = np.repeat(gray[..., None], 3, axis=2)
    result = structure_preservation(gray, rgb)
    assert result["ssim"] == pytest.approx(1.0, abs=1e-6)
    assert result["gradient_correlation"] == pytest.approx(1.0, abs=1e-6)
    assert result["n_pixels"] == gray.size


def test_edge_map_is_normalised_and_shape_preserving() -> None:
    edges = edge_map(_texture(seed=3))
    assert edges.shape == (32, 32)
    assert edges.dtype == np.float32
    assert 0.0 <= float(edges.min()) and float(edges.max()) == pytest.approx(1.0)


def test_structure_report_aggregates_and_respects_masks() -> None:
    grays = [(_texture(seed=i) * 255).astype(np.uint8) for i in range(3)]
    rgbs = [np.repeat(g[..., None], 3, axis=2) for g in grays]
    mask = np.zeros((32, 32), dtype=bool)
    mask[:8, :8] = True

    report = structure_report(grays, rgbs, masks=[mask] * 3)
    assert report["ssim"] == pytest.approx(1.0, abs=1e-6)
    assert report["gradient_correlation"] == pytest.approx(1.0, abs=1e-6)
    assert report["n_pixels"] == 3 * int(mask.sum())
    assert report["count"] == 3


# --------------------------------------------------------------------------- bootstrap
def test_paired_bootstrap_ci_contains_zero_for_same_distribution() -> None:
    rng = np.random.default_rng(4)
    a = rng.normal(loc=0.0, scale=1.0, size=500)
    b = rng.normal(loc=0.0, scale=1.0, size=500)
    result = paired_bootstrap_ci(a, b, n=2000, seed=0)
    assert result["ci_low"] <= 0.0 <= result["ci_high"]
    assert 0.0 <= result["p_value"] <= 1.0
    assert result["n"] == 500


def test_paired_bootstrap_detects_a_real_shift() -> None:
    rng = np.random.default_rng(5)
    a = rng.normal(loc=1.0, scale=0.5, size=400)
    b = rng.normal(loc=0.0, scale=0.5, size=400)
    result = paired_bootstrap_ci(a, b, n=2000, seed=0)
    assert result["diff"] > 0.0
    assert result["ci_low"] > 0.0
    assert result["p_value"] < 0.05


def test_bootstrap_ci_contains_sample_mean() -> None:
    rng = np.random.default_rng(6)
    values = rng.normal(loc=3.0, scale=1.0, size=300)
    result = bootstrap_ci(values, n=2000, seed=0)
    assert result["ci_low"] <= result["value"] <= result["ci_high"]
    assert result["n"] == 300


def test_compare_models_returns_pairwise_intervals() -> None:
    rng = np.random.default_rng(7)
    results = {
        "a": rng.normal(1.0, 0.2, size=100),
        "b": rng.normal(1.0, 0.2, size=100),
        "c": rng.normal(2.0, 0.2, size=100),
    }
    comparisons = compare_models(results, n=500, seed=0)
    assert len(comparisons) == 3
    pairs = {frozenset((c["model_a"], c["model_b"])) for c in comparisons}
    assert pairs == {frozenset(("a", "b")), frozenset(("a", "c")), frozenset(("b", "c"))}
    for comparison in comparisons:
        assert set(comparison) >= {
            "model_a",
            "model_b",
            "diff",
            "ci_low",
            "ci_high",
            "p_value",
            "n",
        }


# ------------------------------------------------------------------- feature extractor
def _patch_resnet18(monkeypatch, *, always_fail: bool) -> dict:
    import torchvision

    real_resnet18 = torchvision.models.resnet18
    calls = {"count": 0}

    def fake_resnet18(weights=None, **kwargs):
        calls["count"] += 1
        if weights is not None and always_fail:
            raise RuntimeError("simulated offline weight failure")
        return real_resnet18(weights=None, **kwargs)

    monkeypatch.setattr(torchvision.models, "resnet18", fake_resnet18)
    return calls


def test_feature_extractor_falls_back_offline(monkeypatch) -> None:
    calls = _patch_resnet18(monkeypatch, always_fail=True)
    extractor = FeatureExtractor(name="resnet18", device="cpu")
    assert extractor.out_dim == 512
    assert calls["count"] == 2  # one failed attempt, one untrained fallback


def test_extract_features_cpu_from_arrays_and_paths(monkeypatch) -> None:
    _patch_resnet18(monkeypatch, always_fail=False)
    extractor = FeatureExtractor(name="resnet18", device="cpu")
    images = np.stack([_solid_rgb(0.1), _solid_rgb(0.6), _solid_rgb(0.9)], axis=0)

    features = extract_features(images, extractor, batch_size=2, size=32)
    assert features.shape == (3, 512)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()

    with tempfile.TemporaryDirectory(prefix="p4eval_") as tmp:
        paths = []
        for index, image in enumerate(images):
            path = Path(tmp) / f"image_{index}.png"
            save_image(image, path)
            paths.append(path)
        from_paths = extract_features(paths, extractor, batch_size=3, size=32)

    assert from_paths.shape == (3, 512)
    # Same normalisation path for arrays and files -> identical features.
    np.testing.assert_allclose(features, from_paths, rtol=1e-5, atol=1e-5)


def test_extract_features_dims_truncation(monkeypatch) -> None:
    _patch_resnet18(monkeypatch, always_fail=False)
    extractor = FeatureExtractor(name="resnet18", device="cpu", dims=32)
    features = extract_features([_solid_rgb(0.3)], extractor, size=32)
    assert features.shape == (1, 32)
