"""project4.projection - DRR projection engine for 3D CT volumes."""

from __future__ import annotations

from .drr import (
    CTVolume,
    IntensityKind,
    ProjectionMethod,
    ProjectionResult,
    SUPPORTED_VOLUME_SUFFIXES,
    VolumeMetadata,
    batch_generate_projections,
    generate_2d_projection,
    load_ct_volume,
    load_mask_volume,
    make_preview,
    resample_to_canonical_isotropic,
    rotate_in_physical_space,
    save_projection,
)

__all__ = [
    "CTVolume",
    "IntensityKind",
    "ProjectionMethod",
    "ProjectionResult",
    "SUPPORTED_VOLUME_SUFFIXES",
    "VolumeMetadata",
    "batch_generate_projections",
    "generate_2d_projection",
    "load_ct_volume",
    "load_mask_volume",
    "make_preview",
    "resample_to_canonical_isotropic",
    "rotate_in_physical_space",
    "save_projection",
]
