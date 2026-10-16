"""Load 3-D CT volumes from the formats actually present in this repository.

Supported inputs
----------------
* ``.tif`` / ``.tiff``  -- read with ``tifffile`` (handles float16/float64 that
  SimpleITK refuses).  A TIFF stack is ZYX; a single-page TIFF is treated as a
  slice and rejected as a volume.
* ``.vol``              -- VGStudio raw little-endian float32.  Dimensions and
  header-skip are read from the sibling ``.vgl`` project file (zlib + XML).
* ``.nii/.nii.gz/.mha/.mhd/.nrrd`` -- delegated to SimpleITK.

A loaded volume is returned as a NumPy ``ZYX`` float32 array plus spacing.  The
conversion to a SimpleITK-image-backed :class:`~project4.projection.drr.CTVolume`
is done by :func:`make_ct_volume` so the Stage-1 projection engine can be reused
unchanged.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

VOLUME_SUFFIXES = (".tif", ".tiff", ".vol", ".nii", ".nii.gz", ".mha", ".mhd", ".nrrd")


@dataclass(frozen=True)
class VolumeSpec:
    """A discovered source volume on disk."""

    object_id: str
    path: str
    kind: str  # "tiff" | "vol" | "sitk"
    spacing_zyx_mm: tuple[float, float, float] = (1.0, 1.0, 1.0)
    mask_path: str | None = None


def _normalise(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim > 3 and 1 in array.shape:
        array = np.squeeze(array)
    if array.ndim == 2:
        array = array[None]
    if array.ndim != 3:
        raise ValueError(f"Expected a 2-D/3-D volume, got shape {array.shape}.")
    if array.dtype not in (np.float32, np.float64):
        array = array.astype(np.float32)
    return np.ascontiguousarray(array, dtype=np.float32)


def grid_size_from_vgl(vgl_path) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return ``(GridSize_xyz, HeaderSkip_xyz)`` decoded from a ``.vgl`` file."""
    raw = Path(vgl_path).read_bytes()
    xml = zlib.decompressobj(16 + 15).decompress(raw).decode("utf-8", "replace")

    def vector4(tag: str):
        marker = f'<property name="{tag}" type="vector4">'
        index = xml.find(marker)
        if index < 0:
            raise ValueError(f"{tag!r} not found in {Path(vgl_path).name}")
        body = xml[index + len(marker) : xml.find("</vector4>", index)]
        body = body.split(">", 1)[-1].strip()
        return [int(v) for v in body.split()]

    return tuple(vector4("GridSize")[:3]), tuple(vector4("HeaderSkip")[:3])


def load_volume_array(
    path,
    *,
    vgl_path=None,
    layout: str = "x_fastest_zyx",
) -> np.ndarray:
    """Load a volume as a ``ZYX`` float32 NumPy array."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".tif", ".tiff"):
        import tifffile

        array = tifffile.imread(str(path))
        return _normalise(array)
    if suffix == ".vol":
        return _load_vol(path, vgl_path, layout)
    if suffix in (".nii", ".gz", ".mha", ".mhd", ".nrrd"):
        import SimpleITK as sitk

        return _normalise(sitk.GetArrayFromImage(sitk.ReadImage(str(path))))
    raise ValueError(f"Unsupported volume suffix: {suffix!r}")


def _load_vol(path: Path, vgl_path, layout: str) -> np.ndarray:
    vgl = Path(vgl_path) if vgl_path else path.with_suffix(".vgl")
    dims, header_skip = grid_size_from_vgl(vgl)
    if any(skip != 0 for skip in header_skip):
        raise ValueError(f"Unsupported non-zero HeaderSkip {header_skip} in {vgl.name}.")
    flat = np.memmap(path, dtype="<f4", mode="r")
    if flat.size != int(np.prod(dims)):
        raise ValueError(
            f"{path.name} holds {flat.size} floats but GridSize holds {int(np.prod(dims))}."
        )
    if layout == "x_fastest_zyx":
        shape = (dims[2], dims[1], dims[0])
    elif layout == "z_first":
        shape = (dims[0], dims[1], dims[2])
    else:
        raise ValueError("layout must be 'x_fastest_zyx' or 'z_first'.")
    return _normalise(np.asarray(flat).reshape(shape))


def make_ct_volume(
    array_zyx: np.ndarray,
    *,
    spacing_zyx_mm: tuple[float, float, float] = (1.0, 1.0, 1.0),
    intensity_kind: str = "arbitrary",
    source_path: str = "<array>",
):
    """Wrap a ``ZYX`` array as a Stage-1 ``CTVolume`` (SimpleITK-backed)."""
    import SimpleITK as sitk

    from ..projection.drr import CTVolume, VolumeMetadata

    array = _normalise(array_zyx)
    image = sitk.GetImageFromArray(array)
    # NumPy ZYX -> SimpleITK XYZ.
    image.SetSpacing(
        (
            float(spacing_zyx_mm[2]),
            float(spacing_zyx_mm[1]),
            float(spacing_zyx_mm[0]),
        )
    )
    metadata = VolumeMetadata(
        path=str(source_path),
        size_xyz=tuple(int(v) for v in image.GetSize()),
        spacing_xyz_mm=tuple(float(v) for v in image.GetSpacing()),
        origin_xyz_mm=tuple(float(v) for v in image.GetOrigin()),
        direction=tuple(float(v) for v in image.GetDirection()),
        pixel_type="float",
        intensity_kind=intensity_kind,  # type: ignore[arg-type]
        intensity_min=float(array.min()),
        intensity_max=float(array.max()),
    )
    return CTVolume(image=image, metadata=metadata)


def foreground_mask(array_zyx: np.ndarray, *, rel_eps: float = 0.10):
    """A robust 3-D object mask.

    Air in these volumes sits near the value median, so the threshold is placed a
    small fraction of the way from the background median towards the high
    percentile of the intensities.  ``rel_eps=0.10`` yields thin, plausible
    silhouettes on the local volumes (see docs/13_IMPLEMENTATION_PLAN.md).
    """
    array = _normalise(array_zyx)
    sample = array[::4, ::4, ::4].ravel()
    background = float(np.median(sample))
    high = float(np.percentile(sample, 99.9))
    threshold = background + rel_eps * max(high - background, 1e-6)
    return array > threshold, threshold


def discover_volumes(roots, *, object_id_regex: str | None = None) -> list[VolumeSpec]:
    """Find all readable CT volumes under the given roots, deterministically."""
    specs: list[VolumeSpec] = []
    seen: set[Path] = set()
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        candidates = sorted(root.rglob("*")) if root.is_dir() else [root]
        for candidate in candidates:
            if not candidate.is_file():
                continue
            name = candidate.name.lower()
            if name.endswith(".vol"):
                kind = "vol"
            elif name.endswith((".tif", ".tiff")):
                kind = "tiff"
            elif name.endswith((".nii", ".nii.gz", ".mha", ".mhd", ".nrrd")):
                kind = "sitk"
            else:
                continue
            resolved = candidate.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            object_id = candidate.stem
            if object_id_regex:
                match = re.search(object_id_regex, candidate.stem, re.IGNORECASE)
                if match and match.groups():
                    object_id = match.group(1)
            mask = candidate.with_name(candidate.stem + "_mask")
            mask_path = None
            for ext in (".nii.gz", ".nii", ".mha", ".nrrd", ".tif", ".tiff"):
                if Path(str(mask) + ext).exists():
                    mask_path = str(mask) + ext
                    break
            specs.append(
                VolumeSpec(
                    object_id=object_id,
                    path=str(resolved),
                    kind=kind,
                    mask_path=mask_path,
                )
            )
    return specs
