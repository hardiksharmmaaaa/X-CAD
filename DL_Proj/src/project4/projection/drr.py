"""Physical-space attenuation projection for scalar 3-D CT volumes.

This module creates attenuation-inspired parallel-beam digitally reconstructed
radiographs (DRRs). It is intentionally not a security-scanner simulator:
scatter, beam hardening, detector response, and dual-energy material mapping are
outside its scope.

Quantitative arrays are saved as ``.npy`` files. PNG files are contrast-stretched
previews only and must not be used as model-training inputs.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
from PIL import Image
import SimpleITK as sitk


IntensityKind = Literal["hu", "linear_attenuation", "arbitrary"]
ProjectionMethod = Literal["line_integral", "mip"]
SUPPORTED_VOLUME_SUFFIXES = (".nii", ".nii.gz", ".mha", ".mhd", ".nrrd")


@dataclass(frozen=True)
class VolumeMetadata:
    """Metadata required to interpret and reproduce a loaded scalar volume."""

    path: str
    size_xyz: tuple[int, int, int]
    spacing_xyz_mm: tuple[float, float, float]
    origin_xyz_mm: tuple[float, float, float]
    direction: tuple[float, ...]
    pixel_type: str
    intensity_kind: IntensityKind
    intensity_min: float
    intensity_max: float


@dataclass(frozen=True)
class CTVolume:
    """A validated scalar 3-D image and its intensity interpretation."""

    image: sitk.Image
    metadata: VolumeMetadata


@dataclass(frozen=True)
class ProjectionResult:
    """Quantitative projection arrays and their reproduction metadata."""

    projection: np.ndarray
    transmission: np.ndarray | None
    support_mask: np.ndarray | None
    detector_spacing_xy_mm: tuple[float, float]
    pitch_deg: float
    yaw_deg: float
    roll_deg: float
    method: ProjectionMethod
    intensity_kind: IntensityKind
    units: str

    @property
    def line_integral(self) -> np.ndarray:
        """Return the line integral, rejecting accidental use for MIP output."""

        if self.method != "line_integral":
            raise ValueError("This result contains a MIP, not a line integral.")
        return self.projection


def _has_supported_suffix(path: Path) -> bool:
    name = path.name.lower()
    return any(name.endswith(suffix) for suffix in SUPPORTED_VOLUME_SUFFIXES)


def _validate_scalar_3d(image: sitk.Image, source: str) -> None:
    if image.GetDimension() != 3:
        raise ValueError(
            f"Expected a 3-D medical volume, but {source!r} is "
            f"{image.GetDimension()}-D. RGB/PNG images are not CT volumes."
        )
    if image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError(
            f"Expected a scalar CT volume, but {source!r} has "
            f"{image.GetNumberOfComponentsPerPixel()} components per pixel."
        )
    if any(size < 2 for size in image.GetSize()):
        raise ValueError(f"All volume dimensions must contain at least 2 voxels: {source!r}.")
    spacing = image.GetSpacing()
    if any(not math.isfinite(value) or value <= 0 for value in spacing):
        raise ValueError(f"Volume spacing must be finite and positive: {spacing!r}.")
    direction = np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(direction)) or abs(np.linalg.det(direction)) < 1e-6:
        raise ValueError("Volume direction matrix is invalid or singular.")


def load_ct_volume(file_path: str | Path, *, intensity_kind: IntensityKind) -> CTVolume:
    """Load and validate a scalar 3-D medical volume without discarding geometry.

    ``intensity_kind`` is deliberately mandatory: silently guessing whether an
    array contains HU, attenuation coefficients, or arbitrary values would make
    the resulting projection scientifically ambiguous.
    """

    path = Path(file_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"CT volume does not exist: {path}")
    if not _has_supported_suffix(path):
        raise ValueError(
            f"Unsupported volume extension for {path.name!r}. Expected one of "
            f"{', '.join(SUPPORTED_VOLUME_SUFFIXES)}."
        )
    if intensity_kind not in ("hu", "linear_attenuation", "arbitrary"):
        raise ValueError(f"Unsupported intensity kind: {intensity_kind!r}.")

    image = sitk.ReadImage(str(path))
    _validate_scalar_3d(image, str(path))
    image = sitk.Cast(image, sitk.sitkFloat32)
    values = sitk.GetArrayViewFromImage(image)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Volume contains NaN or infinite values: {path}")

    metadata = VolumeMetadata(
        path=str(path),
        size_xyz=tuple(int(value) for value in image.GetSize()),
        spacing_xyz_mm=tuple(float(value) for value in image.GetSpacing()),
        origin_xyz_mm=tuple(float(value) for value in image.GetOrigin()),
        direction=tuple(float(value) for value in image.GetDirection()),
        pixel_type=image.GetPixelIDTypeAsString(),
        intensity_kind=intensity_kind,
        intensity_min=float(values.min()),
        intensity_max=float(values.max()),
    )
    return CTVolume(image=image, metadata=metadata)


def load_mask_volume(file_path: str | Path) -> sitk.Image:
    """Load a scalar 3-D mask. Grid compatibility is checked during projection."""

    path = Path(file_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Mask volume does not exist: {path}")
    if not _has_supported_suffix(path):
        raise ValueError(f"Unsupported mask extension: {path.name!r}.")
    image = sitk.ReadImage(str(path))
    _validate_scalar_3d(image, str(path))
    values = sitk.GetArrayViewFromImage(image)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Mask contains NaN or infinite values: {path}")
    return sitk.Cast(image > 0, sitk.sitkUInt8)


def _physical_corner_centres(image: sitk.Image) -> list[tuple[float, float, float]]:
    bounds = [(0.0, float(size - 1)) for size in image.GetSize()]
    return [
        image.TransformContinuousIndexToPhysicalPoint(index)
        for index in itertools.product(*bounds)
    ]


def _canonical_isotropic_grid(
    image: sitk.Image, spacing_mm: float
) -> tuple[tuple[int, int, int], tuple[float, float, float]]:
    corners = np.asarray(_physical_corner_centres(image), dtype=np.float64)
    lower = corners.min(axis=0)
    upper = corners.max(axis=0)
    size = np.ceil((upper - lower) / spacing_mm).astype(int) + 1
    return tuple(int(value) for value in size), tuple(float(value) for value in lower)


def resample_to_canonical_isotropic(
    image: sitk.Image,
    *,
    spacing_mm: float | None = None,
    is_mask: bool = False,
    default_value: float = 0.0,
) -> sitk.Image:
    """Resample into an identity-direction LPS grid with isotropic millimetres."""

    _validate_scalar_3d(image, "in-memory image")
    selected_spacing = min(image.GetSpacing()) if spacing_mm is None else float(spacing_mm)
    if not math.isfinite(selected_spacing) or selected_spacing <= 0:
        raise ValueError("Isotropic spacing must be a finite positive number.")

    size, origin = _canonical_isotropic_grid(image, selected_spacing)
    interpolator = sitk.sitkNearestNeighbor if is_mask else sitk.sitkLinear
    pixel_type = sitk.sitkUInt8 if is_mask else sitk.sitkFloat32
    return sitk.Resample(
        image,
        size,
        sitk.Transform(3, sitk.sitkIdentity),
        interpolator,
        origin,
        (selected_spacing,) * 3,
        (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        default_value,
        pixel_type,
    )


def _same_grid(first: sitk.Image, second: sitk.Image, tolerance: float = 1e-5) -> bool:
    return (
        first.GetSize() == second.GetSize()
        and np.allclose(first.GetSpacing(), second.GetSpacing(), atol=tolerance, rtol=0)
        and np.allclose(first.GetOrigin(), second.GetOrigin(), atol=tolerance, rtol=0)
        and np.allclose(first.GetDirection(), second.GetDirection(), atol=tolerance, rtol=0)
    )


def _rotation_transform(
    image: sitk.Image, pitch_deg: float, yaw_deg: float, roll_deg: float
) -> sitk.Euler3DTransform:
    centre_index = tuple((size - 1.0) / 2.0 for size in image.GetSize())
    centre = image.TransformContinuousIndexToPhysicalPoint(centre_index)
    transform = sitk.Euler3DTransform()
    transform.SetCenter(centre)
    transform.SetRotation(
        math.radians(pitch_deg), math.radians(yaw_deg), math.radians(roll_deg)
    )
    return transform


def _rotated_output_grid(
    image: sitk.Image, transform: sitk.Transform, padding_voxels: int = 2
) -> tuple[tuple[int, int, int], tuple[float, float, float]]:
    corners = np.asarray(
        [transform.TransformPoint(point) for point in _physical_corner_centres(image)],
        dtype=np.float64,
    )
    spacing = np.asarray(image.GetSpacing(), dtype=np.float64)
    lower = corners.min(axis=0) - padding_voxels * spacing
    upper = corners.max(axis=0) + padding_voxels * spacing
    size = np.ceil((upper - lower) / spacing).astype(int) + 1
    return tuple(int(value) for value in size), tuple(float(value) for value in lower)


def rotate_in_physical_space(
    image: sitk.Image,
    *,
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
    roll_deg: float = 0.0,
    is_mask: bool = False,
    default_value: float = 0.0,
) -> sitk.Image:
    """Rotate a canonical volume about its physical centre without clipping."""

    if not all(math.isfinite(value) for value in (pitch_deg, yaw_deg, roll_deg)):
        raise ValueError("Rotation angles must be finite.")
    transform = _rotation_transform(image, pitch_deg, yaw_deg, roll_deg)
    size, origin = _rotated_output_grid(image, transform)
    interpolator = sitk.sitkNearestNeighbor if is_mask else sitk.sitkLinear
    pixel_type = sitk.sitkUInt8 if is_mask else sitk.sitkFloat32
    return sitk.Resample(
        image,
        size,
        transform.GetInverse(),
        interpolator,
        origin,
        image.GetSpacing(),
        (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        default_value,
        pixel_type,
    )


def _to_attenuation(
    values: np.ndarray,
    intensity_kind: IntensityKind,
    *,
    mu_water_mm: float,
    arbitrary_scale: float,
) -> tuple[np.ndarray, str, bool]:
    if intensity_kind == "hu":
        if not math.isfinite(mu_water_mm) or mu_water_mm <= 0:
            raise ValueError("mu_water_mm must be finite and positive.")
        attenuation = mu_water_mm * np.maximum(values / 1000.0 + 1.0, 0.0)
        return attenuation.astype(np.float32, copy=False), "dimensionless", True
    if intensity_kind == "linear_attenuation":
        if float(values.min()) < -1e-6:
            raise ValueError("Linear attenuation input contains negative values.")
        return np.maximum(values, 0.0).astype(np.float32, copy=False), "dimensionless", True
    if not math.isfinite(arbitrary_scale) or arbitrary_scale <= 0:
        raise ValueError("arbitrary_scale must be finite and positive.")
    attenuation = np.maximum(values, 0.0) * arbitrary_scale
    return attenuation.astype(np.float32, copy=False), "arbitrary_attenuation_mm", False


def generate_2d_projection(
    volume: CTVolume,
    *,
    mask: sitk.Image | None = None,
    pitch: float = 0.0,
    yaw: float = 0.0,
    roll: float = 0.0,
    method: ProjectionMethod | Literal["sum"] = "line_integral",
    isotropic_spacing_mm: float | None = None,
    mu_water_mm: float = 0.02,
    arbitrary_scale: float = 1.0,
) -> ProjectionResult:
    """Create a spacing-aware parallel-beam projection along detector Z.

    HU conversion uses ``mu = mu_water * max(1 + HU/1000, 0)``. The default
    ``mu_water`` is an explicit approximation, not scanner calibration.
    ``arbitrary`` inputs retain arbitrary units and do not yield transmission.
    """

    if not isinstance(volume, CTVolume):
        raise TypeError("volume must be a CTVolume returned by load_ct_volume().")
    normalized_method: ProjectionMethod = "line_integral" if method == "sum" else method
    if normalized_method not in ("line_integral", "mip"):
        raise ValueError("method must be 'line_integral' (or 'sum') or 'mip'.")
    if mask is not None and not _same_grid(volume.image, mask):
        raise ValueError("Mask size, spacing, origin, and direction must match the CT volume.")

    background = -1000.0 if volume.metadata.intensity_kind == "hu" else 0.0
    canonical = resample_to_canonical_isotropic(
        volume.image,
        spacing_mm=isotropic_spacing_mm,
        default_value=background,
    )
    rotated = rotate_in_physical_space(
        canonical,
        pitch_deg=pitch,
        yaw_deg=yaw,
        roll_deg=roll,
        default_value=background,
    )
    values = sitk.GetArrayFromImage(rotated).astype(np.float32, copy=False)
    attenuation, units, transmission_is_physical = _to_attenuation(
        values,
        volume.metadata.intensity_kind,
        mu_water_mm=mu_water_mm,
        arbitrary_scale=arbitrary_scale,
    )
    ray_step_mm = float(rotated.GetSpacing()[2])
    if normalized_method == "line_integral":
        projection = np.sum(attenuation, axis=0, dtype=np.float64) * ray_step_mm
    else:
        projection = np.max(attenuation, axis=0)
        units = "mm^-1" if volume.metadata.intensity_kind != "arbitrary" else "arbitrary_attenuation"
    projection = projection.astype(np.float32)

    transmission = None
    if normalized_method == "line_integral" and transmission_is_physical:
        transmission = np.exp(-projection.astype(np.float64)).astype(np.float32)

    support_mask = None
    if mask is not None:
        canonical_mask = resample_to_canonical_isotropic(
            mask,
            spacing_mm=rotated.GetSpacing()[0],
            is_mask=True,
            default_value=0,
        )
        rotated_mask = rotate_in_physical_space(
            canonical_mask,
            pitch_deg=pitch,
            yaw_deg=yaw,
            roll_deg=roll,
            is_mask=True,
            default_value=0,
        )
        mask_array = sitk.GetArrayFromImage(rotated_mask)
        support_mask = np.max(mask_array, axis=0).astype(bool)
        if support_mask.shape != projection.shape:
            raise RuntimeError(
                "Internal error: projected mask and attenuation projection have different shapes."
            )

    detector_spacing = tuple(float(value) for value in rotated.GetSpacing()[:2])
    return ProjectionResult(
        projection=projection,
        transmission=transmission,
        support_mask=support_mask,
        detector_spacing_xy_mm=(detector_spacing[0], detector_spacing[1]),
        pitch_deg=float(pitch),
        yaw_deg=float(yaw),
        roll_deg=float(roll),
        method=normalized_method,
        intensity_kind=volume.metadata.intensity_kind,
        units=units,
    )


def make_preview(
    values: np.ndarray,
    *,
    lower_percentile: float = 0.5,
    upper_percentile: float = 99.5,
    invert: bool = False,
) -> np.ndarray:
    """Convert a quantitative 2-D array to an 8-bit display-only preview."""

    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2 or not np.all(np.isfinite(array)):
        raise ValueError("Preview input must be a finite 2-D array.")
    if not 0 <= lower_percentile < upper_percentile <= 100:
        raise ValueError("Preview percentiles must satisfy 0 <= low < high <= 100.")
    foreground = array[array != 0]
    sample = foreground if foreground.size else array.ravel()
    low, high = np.percentile(sample, [lower_percentile, upper_percentile])
    if high <= low:
        preview = np.zeros(array.shape, dtype=np.uint8)
    else:
        preview = np.clip((array - low) / (high - low), 0.0, 1.0)
        preview = np.rint(preview * 255.0).astype(np.uint8)
    return 255 - preview if invert else preview


def save_projection(
    result: ProjectionResult,
    output_stem: str | Path,
    *,
    volume_metadata: VolumeMetadata | None = None,
) -> dict[str, str]:
    """Save quantitative arrays, display previews, and a JSON sidecar."""

    stem = Path(output_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    quantity = result.method
    quantitative_path = stem.with_name(f"{stem.name}_{quantity}.npy")
    np.save(quantitative_path, result.projection, allow_pickle=False)
    paths[quantity] = str(quantitative_path)

    preview_path = stem.with_name(f"{stem.name}_{quantity}_preview.png")
    Image.fromarray(make_preview(result.projection), mode="L").save(preview_path)
    paths[f"{quantity}_preview"] = str(preview_path)

    if result.transmission is not None:
        transmission_path = stem.with_name(f"{stem.name}_transmission.npy")
        np.save(transmission_path, result.transmission, allow_pickle=False)
        paths["transmission"] = str(transmission_path)
        transmission_preview = stem.with_name(f"{stem.name}_transmission_preview.png")
        Image.fromarray(make_preview(result.transmission), mode="L").save(
            transmission_preview
        )
        paths["transmission_preview"] = str(transmission_preview)

    if result.support_mask is not None:
        mask_path = stem.with_name(f"{stem.name}_support_mask.png")
        Image.fromarray(result.support_mask.astype(np.uint8) * 255, mode="L").save(mask_path)
        paths["support_mask"] = str(mask_path)

    metadata_path = stem.with_name(f"{stem.name}_metadata.json")
    paths["metadata"] = str(metadata_path)
    metadata = {
        "projection": {
            "shape_yx": list(result.projection.shape),
            "detector_spacing_xy_mm": list(result.detector_spacing_xy_mm),
            "pitch_deg": result.pitch_deg,
            "yaw_deg": result.yaw_deg,
            "roll_deg": result.roll_deg,
            "method": result.method,
            "intensity_kind": result.intensity_kind,
            "units": result.units,
            "has_transmission": result.transmission is not None,
            "has_support_mask": result.support_mask is not None,
        },
        "source_volume": asdict(volume_metadata) if volume_metadata else None,
        "warning": (
            "PNG files are independently contrast-stretched previews. Use the NPY "
            "quantitative projection for training and quantitative analysis."
        ),
        "files": paths,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return paths


def batch_generate_projections(
    volume_path: str | Path,
    output_dir: str | Path = "./projections",
    num_views: int = 12,
    method: ProjectionMethod | Literal["sum"] = "line_integral",
    *,
    intensity_kind: IntensityKind,
    mask_path: str | Path | None = None,
    pitch: float = 0.0,
    roll: float = 0.0,
    isotropic_spacing_mm: float | None = None,
    mu_water_mm: float = 0.02,
    arbitrary_scale: float = 1.0,
) -> list[dict[str, str]]:
    """Generate a deterministic yaw orbit for visualization or inference.

    A yaw orbit is not uniform sampling on SO(3) and must not be used as the
    thesis training-view sampler without an explicitly justified protocol.
    """

    if num_views < 1:
        raise ValueError("num_views must be at least 1.")
    volume = load_ct_volume(volume_path, intensity_kind=intensity_kind)
    mask = load_mask_volume(mask_path) if mask_path is not None else None
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    saved: list[dict[str, str]] = []
    for index, yaw in enumerate(np.linspace(0.0, 360.0, num_views, endpoint=False)):
        result = generate_2d_projection(
            volume,
            mask=mask,
            pitch=pitch,
            yaw=float(yaw),
            roll=roll,
            method=method,
            isotropic_spacing_mm=isotropic_spacing_mm,
            mu_water_mm=mu_water_mm,
            arbitrary_scale=arbitrary_scale,
        )
        stem = destination / f"proj_view_{index:03d}_yaw_{yaw:07.2f}deg"
        saved.append(save_projection(result, stem, volume_metadata=volume.metadata))
    return saved


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate physical-space, parallel-beam CT projections."
    )
    parser.add_argument("volume", type=Path, help="Input NIfTI/MHA/MHD/NRRD volume.")
    parser.add_argument("--output-dir", type=Path, default=Path("projections"))
    parser.add_argument("--mask", type=Path, help="Optional grid-matched 3-D mask.")
    parser.add_argument("--views", type=int, default=8, help="Number of yaw views.")
    parser.add_argument("--pitch", type=float, default=0.0)
    parser.add_argument("--roll", type=float, default=0.0)
    parser.add_argument(
        "--method", choices=("line_integral", "mip"), default="line_integral"
    )
    parser.add_argument(
        "--intensity-kind",
        choices=("hu", "linear_attenuation", "arbitrary"),
        required=True,
        help="Required declaration of the input intensity semantics.",
    )
    parser.add_argument("--spacing-mm", type=float, default=None)
    parser.add_argument(
        "--mu-water-mm",
        type=float,
        default=0.02,
        help="Approximate water attenuation coefficient used only for HU input.",
    )
    parser.add_argument(
        "--arbitrary-scale",
        type=float,
        default=1.0,
        help="Positive scale applied to arbitrary intensities; units remain arbitrary.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    outputs = batch_generate_projections(
        args.volume,
        args.output_dir,
        args.views,
        args.method,
        intensity_kind=args.intensity_kind,
        mask_path=args.mask,
        pitch=args.pitch,
        roll=args.roll,
        isotropic_spacing_mm=args.spacing_mm,
        mu_water_mm=args.mu_water_mm,
        arbitrary_scale=args.arbitrary_scale,
    )
    print(f"Generated {len(outputs)} projection view(s) in {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
