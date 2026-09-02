"""Numerical and geometry tests for 3d2gray.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk


MODULE_PATH = Path(__file__).resolve().parents[1] / "3d2gray.py"
SPEC = importlib.util.spec_from_file_location("projection_module", MODULE_PATH)
assert SPEC and SPEC.loader
projection = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = projection
SPEC.loader.exec_module(projection)


def _volume(image: sitk.Image, intensity_kind: str) -> object:
    array = sitk.GetArrayViewFromImage(image)
    metadata = projection.VolumeMetadata(
        path="synthetic",
        size_xyz=tuple(image.GetSize()),
        spacing_xyz_mm=tuple(image.GetSpacing()),
        origin_xyz_mm=tuple(image.GetOrigin()),
        direction=tuple(image.GetDirection()),
        pixel_type=image.GetPixelIDTypeAsString(),
        intensity_kind=intensity_kind,
        intensity_min=float(array.min()),
        intensity_max=float(array.max()),
    )
    return projection.CTVolume(image=image, metadata=metadata)


def test_constant_linear_attenuation_respects_path_length() -> None:
    # Array order is Z, Y, X: five 2-mm samples produce a 10-mm path.
    array = np.full((5, 4, 3), 0.1, dtype=np.float32)
    image = sitk.GetImageFromArray(array)
    image.SetSpacing((1.0, 1.0, 2.0))

    result = projection.generate_2d_projection(
        _volume(image, "linear_attenuation"), isotropic_spacing_mm=2.0
    )

    centre = result.line_integral[
        result.line_integral.shape[0] // 2, result.line_integral.shape[1] // 2
    ]
    assert centre == pytest.approx(1.0, abs=1e-5)
    assert result.transmission is not None
    centre_transmission = result.transmission[
        result.transmission.shape[0] // 2, result.transmission.shape[1] // 2
    ]
    assert centre_transmission == pytest.approx(np.exp(-1.0), abs=1e-5)


def test_hu_conversion_maps_air_to_zero_and_water_to_mu_water() -> None:
    array = np.full((4, 3, 3), -1000.0, dtype=np.float32)
    array[:, 1, 1] = 0.0
    image = sitk.GetImageFromArray(array)
    image.SetSpacing((1.0, 1.0, 1.0))

    result = projection.generate_2d_projection(
        _volume(image, "hu"), isotropic_spacing_mm=1.0, mu_water_mm=0.02
    )

    assert result.line_integral.max() == pytest.approx(0.08, abs=1e-5)
    assert result.line_integral.min() == 0.0


def test_rotation_output_is_padded_and_not_clipped() -> None:
    array = np.zeros((7, 9, 21), dtype=np.float32)
    array[3, 4, 1:-1] = 1.0
    image = sitk.GetImageFromArray(array)
    image.SetSpacing((1.0, 1.0, 1.0))
    canonical = projection.resample_to_canonical_isotropic(image, spacing_mm=1.0)

    rotated = projection.rotate_in_physical_space(canonical, yaw_deg=45.0)

    assert rotated.GetSize()[0] > canonical.GetSize()[0]
    assert rotated.GetSize()[2] > canonical.GetSize()[2]
    assert sitk.GetArrayFromImage(rotated).max() > 0.5


def test_mask_projection_matches_projection_shape() -> None:
    array = np.zeros((8, 10, 12), dtype=np.float32)
    array[2:6, 3:8, 4:9] = 0.05
    image = sitk.GetImageFromArray(array)
    image.SetSpacing((1.5, 1.5, 1.5))
    mask = sitk.Cast(image > 0, sitk.sitkUInt8)

    result = projection.generate_2d_projection(
        _volume(image, "linear_attenuation"), mask=mask, yaw=33.0
    )

    assert result.support_mask is not None
    assert result.support_mask.shape == result.line_integral.shape
    assert result.support_mask.any()


def test_rejects_non_volume_extensions(tmp_path: Path) -> None:
    png = tmp_path / "not_a_volume.png"
    png.write_bytes(b"not actually a png")
    with pytest.raises(ValueError, match="Unsupported volume extension"):
        projection.load_ct_volume(png, intensity_kind="hu")


def test_preview_is_uint8_and_does_not_modify_quantitative_input() -> None:
    values = np.arange(25, dtype=np.float32).reshape(5, 5)
    original = values.copy()
    preview = projection.make_preview(values)
    assert preview.dtype == np.uint8
    assert preview.shape == values.shape
    np.testing.assert_array_equal(values, original)


def test_mip_is_not_mislabeled_as_a_line_integral() -> None:
    image = sitk.GetImageFromArray(np.ones((4, 4, 4), dtype=np.float32))
    result = projection.generate_2d_projection(
        _volume(image, "linear_attenuation"), method="mip"
    )
    assert result.method == "mip"
    assert result.transmission is None
    assert np.all(result.projection >= 0)
    with pytest.raises(ValueError, match="MIP"):
        _ = result.line_integral
