"""Turn a loaded CT volume into standardised grayscale projection crops.

This wraps the Stage-1 engine (:mod:`project4.projection.drr`) so it can be
driven from the NumPy volumes loaded in :mod:`project4.data.ct`, then applies the
shared crop standardisation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..projection.drr import generate_2d_projection
from .crops import square_pad, tight_bbox
from .ct import VolumeSpec, foreground_mask, load_volume_array, make_ct_volume


@dataclass
class ProjectionCrop:
    image_gray: np.ndarray  # uint8 (size x size)
    mask: np.ndarray  # uint8 0/255 (size x size)
    view_index: int
    yaw_deg: float
    meta: dict


def _mask_to_sitk_image(mask: np.ndarray, reference):
    import SimpleITK as sitk

    image = sitk.GetImageFromArray(mask.astype(np.uint8))
    image.SetSpacing(reference.GetSpacing())
    image.SetOrigin(reference.GetOrigin())
    image.SetDirection(reference.GetDirection())
    return image


def _stretch_to_uint8(projection: np.ndarray, support: np.ndarray | None) -> np.ndarray:
    projection = np.asarray(projection, dtype=np.float32)
    region = support > 0 if support is not None and np.any(support) else projection > 0
    sample = projection[region] if np.any(region) else projection.ravel()
    low, high = np.percentile(sample, [1.0, 99.0])
    if high <= low:
        high = low + 1e-6
    scaled = np.clip((projection - low) / (high - low), 0.0, 1.0)
    return np.rint(scaled * 255.0).astype(np.uint8)


def project_volume(
    spec: VolumeSpec,
    *,
    views: int = 24,
    method: str = "line_integral",
    intensity_kind: str = "arbitrary",
    isotropic_spacing_mm: float | None = 2.0,
    mask_rel_eps: float = 0.10,
    crop_size: int = 256,
    margin_frac: float = 0.12,
    start_yaw: float = 0.0,
    array: np.ndarray | None = None,
    max_voxels: int = 200_000_000,
    max_grid: int = 192,
) -> list[ProjectionCrop]:
    """Project ``spec`` over ``views`` yaw angles and return standardised crops.

    Large volumes are strided down before projection and the isotropic spacing is
    raised so the working grid never exceeds ``max_grid`` along any axis, which
    keeps the 6 GB raw ``.vol`` tractable.
    """
    if array is None:
        array = load_volume_array(spec.path)
    spacing = tuple(float(s) for s in spec.spacing_zyx_mm)

    stride = 1
    while array.size // (stride**3) > max_voxels:
        stride += 1
    if stride > 1:
        array = array[::stride, ::stride, ::stride]
        spacing = tuple(s * stride for s in spacing)

    extent_mm = max(s * (n - 1) for s, n in zip(spacing, array.shape))
    required = extent_mm / float(max_grid)
    base = float(isotropic_spacing_mm) if isotropic_spacing_mm else required
    selected_spacing = max(base, required)

    mask_array, _ = foreground_mask(array, rel_eps=mask_rel_eps)
    volume = make_ct_volume(
        array,
        spacing_zyx_mm=spacing,
        intensity_kind=intensity_kind,
        source_path=spec.path,
    )
    mask_image = _mask_to_sitk_image(mask_array, volume.image)

    crops: list[ProjectionCrop] = []
    for index, yaw in enumerate(np.linspace(start_yaw, start_yaw + 360.0, views, endpoint=False)):
        result = generate_2d_projection(
            volume,
            mask=mask_image,
            yaw=float(yaw),
            method=method,
            isotropic_spacing_mm=selected_spacing,
        )
        support = result.support_mask
        gray = _stretch_to_uint8(result.projection, support)
        binary = (
            support.astype(np.uint8) * 255
            if support is not None
            else (gray > 0).astype(np.uint8) * 255
        )
        try:
            bbox = tight_bbox(binary, margin_frac=margin_frac)
        except ValueError:
            continue
        crop, crop_mask, meta = square_pad(
            gray, binary, size=crop_size, margin_frac=margin_frac, fill_image=0, bbox=bbox
        )
        meta.update(
            {
                "object_id": spec.object_id,
                "source_path": spec.path,
                "view_index": int(index),
                "yaw_deg": float(yaw),
                "method": method,
                "intensity_kind": intensity_kind,
                "projection_shape_yx": list(result.projection.shape),
            }
        )
        crops.append(
            ProjectionCrop(
                image_gray=crop,
                mask=crop_mask if crop_mask is not None else np.zeros_like(crop),
                view_index=index,
                yaw_deg=float(yaw),
                meta=meta,
            )
        )
    return crops
