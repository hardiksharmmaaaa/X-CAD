#!/usr/bin/env python3
"""TIFF CT volume -> parallel-beam line integrals, transmission, and silhouettes.

Python >= 3.10. Required: numpy, scipy, pillow. Recommended: tifffile, imagecodecs.
Run python run.py ct --input PATH --inspect first. See docs/CT_Analysis.md for limitations.
No trained model, TensorFlow, baggage images, or GPU is required.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import itertools
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import affine_transform
from scipy.spatial.transform import Rotation

VERSION = "1.1.0"
AXIS = {"z": 0, "y": 1, "x": 2}


def natural_key(path):
    return [int(p) if p.isdigit() else p.lower()
            for p in re.split(r"(\d+)", Path(path).name)]


def read_tiff(path, series_index=None, backend="auto"):
    """Read pixels unchanged; never convert a CT slice to 8-bit grayscale."""
    if backend != "pillow":
        try:
            import tifffile
        except ImportError:
            if backend == "tifffile":
                raise ValueError("Install tifffile, or use --reader pillow for simple stacks.")
        else:
            with tifffile.TiffFile(path) as tif:
                if series_index is None and len(tif.series) != 1:
                    raise ValueError(f"{path}: {len(tif.series)} TIFF series; select --series N.")
                index = 0 if series_index is None else series_index
                if not 0 <= index < len(tif.series):
                    raise ValueError(f"{path}: series {index} does not exist.")
                series = tif.series[index]
                keyframes = [getattr(page, "keyframe", page) for page in series.pages]
                if any(int(page.photometric) in (2, 3, 5, 6) or page.samplesperpixel != 1
                       for page in keyframes):
                    raise ValueError(f"{path}: color/multisample TIFF is not a scalar CT volume.")
                data = series.asarray()
                return data, {"reader": "tifffile", "axes": series.axes,
                              "series": index, "series_count": len(tif.series)}
    if series_index not in (None, 0):
        raise ValueError("Pillow cannot select TIFF series; install tifffile.")
    # Deliberately restricted fallback for ordinary multipage grayscale TIFFs.
    with Image.open(path) as im:
        frames = []
        for i in range(getattr(im, "n_frames", 1)):
            im.seek(i)
            if im.mode not in ("1", "L", "I", "F", "I;16", "I;16L", "I;16B", "I;16N"):
                raise ValueError(f"{path}: unsupported/color TIFF mode {im.mode}.")
            frame = np.array(im)
            if frame.ndim != 2 or (frames and frame.shape != frames[0].shape):
                raise ValueError(f"{path}: inconsistent pages; use tifffile for structured TIFFs.")
            if frames and frame.dtype != frames[0].dtype:
                raise ValueError(f"{path}: TIFF pages have different numeric types.")
            frames.append(frame)
        data = frames[0] if len(frames) == 1 else np.stack(frames)
    return data, {"reader": "pillow", "axes": "YX" if data.ndim == 2 else "QYX",
                  "series": 0, "series_count": None,
                  "note": "Plain grayscale pages only; spatial metadata not interpreted."}


def load_volume(path, axes=None, series_index=None, backend="auto"):
    """Accept one 3D TIFF or an explicitly selected directory of 2D slices."""
    path = Path(path)
    if path.is_dir():
        if axes not in (None, "ZYX"):
            raise ValueError("A slice directory is stacked as ZYX; omit --axes or use ZYX.")
        files = sorted((p for p in path.iterdir() if p.suffix.lower() in (".tif", ".tiff")),
                       key=natural_key)
        if len(files) < 2:
            raise ValueError("A slice directory must contain at least two 2D TIFF slices.")
        slices, readers = [], set()
        for file in files:
            a, info = read_tiff(file, series_index, backend)
            if a.ndim != 2:
                raise ValueError(f"{file}: not a 2D slice. Do not stack separate 3D objects.")
            if slices and (a.shape != slices[0].shape or a.dtype != slices[0].dtype):
                raise ValueError(f"{file}: slice shape or dtype differs from the first slice.")
            slices.append(a)
            readers.add(info["reader"])
        data = np.stack(slices)
        info = {"reader": sorted(readers), "axes": "ZYX", "layout": "slice_directory",
                "ordered_slice_files": [str(p.resolve()) for p in files]}
        declared = "ZYX"
    else:
        if not path.is_file():
            raise ValueError(f"Input does not exist: {path}")
        data, info = read_tiff(path, series_index, backend)
        info["stored_shape"] = list(data.shape)
        info["stored_axes"] = info["axes"]
        # Some scalar TIFF exports store Z,Y,X,1 as QYXQ. Only remove
        # singleton dimensions; never collapse a real channel/time dimension.
        if data.ndim > 3:
            kept = [i for i, size in enumerate(data.shape) if size != 1]
            if len(kept) == 3:
                info["removed_singleton_axes"] = [i for i in range(data.ndim) if i not in kept]
                info["axes"] = "".join(info["axes"][i] for i in kept)
                data = np.squeeze(data)
        declared = axes or info["axes"]
        if data.ndim != 3:
            raise ValueError(f"Expected 3D scalar data, received shape {data.shape}. "
                             "One 2D image cannot supply new 3D viewpoints. "
                             "Export/select the CT volume, or use a directory of slices.")
        if declared in ("QYX", "IYX"):
            warnings.warn("TIFF pages have no physical Z label; assuming sequential ZYX slices. "
                          "Confirm these are CT slices, not acquisition projections.")
            declared = "ZYX"
        if len(declared) != 3 or set(declared) != set("ZYX"):
            raise ValueError(f"Ambiguous/nonspatial TIFF axes {declared!r}. "
                             "Confirm the layout, then supply --axes (e.g. ZYX or XYZ). "
                             "Time/energy/channel dimensions must be selected externally.")
        data = np.transpose(data, [declared.index(a) for a in "ZYX"])
    if min(data.shape) < 2:
        raise ValueError("Each spatial dimension must contain at least two voxels.")
    if data.dtype.kind not in "buif" or not np.isfinite(data).all():
        raise ValueError("CT data must be finite, real numeric values without NaN/Inf.")
    info.update(source=str(path.resolve()), shape_zyx=list(data.shape), dtype=str(data.dtype),
                interpreted_input_axes=declared, minimum=float(data.min()),
                maximum=float(data.max()), percentiles=dict(zip(
                    ("p1", "p50", "p99"), map(float, np.percentile(data, [1, 50, 99])))))
    return data, info


def to_attenuation(data, mode, background=None, scale=0.01, mu_water=None,
                   slope=1.0, intercept=0.0, foreground_threshold=0.0, mask=None):
    """Apply declared calibration before projection. Threshold is above background."""
    if not np.isfinite([slope, intercept, foreground_threshold, scale]).all():
        raise ValueError("Calibration arguments must be finite.")
    if slope <= 0 or foreground_threshold < 0 or scale <= 0:
        raise ValueError("Slope/scale must be positive and foreground threshold nonnegative.")
    values = data.astype(np.float32) * slope + intercept
    if background is None:
        background = -1000.0 if mode == "hu" else 0.0
    if not np.isfinite(background):
        raise ValueError("Background must be finite.")
    support = (values > background + foreground_threshold) if mask is None else np.asarray(mask, bool)
    if support.shape != values.shape:
        raise ValueError("3D mask and CT volume must have the same ZYX shape.")
    if mode == "relative":
        mu = np.maximum(values - background, 0) * scale
        units = "relative attenuation per chosen length unit; not scanner calibrated"
    elif mode == "mu":
        mu = np.maximum(values, 0)
        units = "1/mm (as declared by user)"
    elif mode == "hu":
        if mu_water is None or not np.isfinite(mu_water) or mu_water <= 0:
            raise ValueError("HU mode requires --mu-water in 1/mm at the chosen effective energy.")
        mu = np.maximum(1.0 + values / 1000.0, 0) * mu_water
        units = "1/mm; approximate HU conversion, not a baggage-energy material model"
    else:
        raise ValueError("Mode must be relative, mu, or hu.")
    mu[~support] = 0
    if not np.isfinite(mu).all():
        raise ValueError("Calibration overflowed float32; check units and scale.")
    return mu.astype(np.float32), support, {
        "mode": mode, "background": background, "scale": scale if mode == "relative" else None,
        "mu_water_per_mm": mu_water if mode == "hu" else None,
        "rescale_slope": slope, "rescale_intercept": intercept,
        "foreground_threshold_above_background": foreground_threshold,
        "mask_source": "provided_3d_mask" if mask is not None else "intensity_threshold_estimate",
        "attenuation_units": units}


def project(mu, support, spacing_zyx, angles_xyz=(0, 0, 0), axis="x",
            output_step=None, slab_voxels=4_000_000, max_samples=2_000_000_000):
    """Physical-coordinate rotation, then numerical parallel-beam integration.

    Angles are degrees: active rotations about fixed X, then Y, then Z.
    Each pose starts from the original volume. SciPy uses the inverse mapping.
    Rotated samples are processed in slabs, avoiding a full rotated 3D allocation.
    """
    spacing = np.asarray(spacing_zyx, dtype=float)
    angles = np.asarray(angles_xyz, dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("Provide three positive finite spacings in Z,Y,X order.")
    if angles.shape != (3,) or not np.isfinite(angles).all():
        raise ValueError("A pose requires three finite X,Y,Z angles.")
    if axis not in AXIS or slab_voxels < 1 or max_samples < 1:
        raise ValueError("Invalid projection axis or computation limits.")
    if output_step is not None and (not np.isfinite(output_step) or output_step <= 0):
        raise ValueError("Output step must be positive and finite.")
    ray_axis = AXIS[axis]
    if np.allclose(np.remainder(angles, 360), 0, atol=1e-10) and output_step is None:
        # Exact discrete sum; no interpolation is needed for the original grid.
        integral = np.sum(mu, axis=ray_axis, dtype=np.float64) * spacing[ray_axis]
        silhouette = np.any(support, axis=ray_axis)
        shape = mu.shape
        out_spacing = spacing
    else:
        step = float(min(spacing)) if output_step is None else float(output_step)
        out_spacing = np.repeat(step, 3)
        r_xyz = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
        reverse = np.eye(3)[::-1]
        r = reverse @ r_xyz @ reverse
        # Cover rotated voxel-cell extents, plus an interpolation margin.
        extent = np.abs(r) @ (np.asarray(mu.shape) * spacing)
        shape = tuple((np.ceil(extent / step - 1e-9).astype(int) + 2).tolist())
        if np.prod(shape, dtype=np.float64) > max_samples:
            raise ValueError(f"Pose needs {shape} rotated samples, exceeding --max-samples. "
                             "Use a larger --output-step after reviewing spatial resolution.")
        detector_shape = tuple(n for i, n in enumerate(shape) if i != ray_axis)
        detector_pixels = int(np.prod(detector_shape))
        if detector_pixels > 16_000_000:
            raise ValueError("Detector exceeds 16 million pixels; increase --output-step.")
        slab_depth = max(1, min(shape[ray_axis], slab_voxels // detector_pixels))
        # One padded voxel permits linear interpolation to zero at the input boundary.
        source = np.pad(mu, 1, mode="constant")
        source_mask = np.pad(support.astype(np.uint8), 1, mode="constant")
        matrix = np.diag(1 / spacing) @ r.T @ np.diag(out_spacing)
        offset = ((np.asarray(mu.shape) - 1) / 2 + 1
                  - matrix @ ((np.asarray(shape) - 1) / 2))
        integral = np.zeros(detector_shape, dtype=np.float64)
        silhouette = np.zeros(detector_shape, dtype=bool)
        for start in range(0, shape[ray_axis], slab_depth):
            slab_shape = list(shape)
            slab_shape[ray_axis] = min(slab_depth, shape[ray_axis] - start)
            slab_offset = offset + matrix[:, ray_axis] * start
            slab = affine_transform(source, matrix, slab_offset, output_shape=slab_shape,
                                    order=1, mode="constant", cval=0, prefilter=False)
            integral += slab.sum(axis=ray_axis, dtype=np.float64) * step
            del slab
            labels = affine_transform(source_mask, matrix, slab_offset, output_shape=slab_shape,
                                      order=0, mode="constant", cval=0, prefilter=False)
            silhouette |= labels.any(axis=ray_axis)
        del source, source_mask
    if not np.isfinite(integral).all() or integral.max() > np.finfo(np.float32).max:
        raise ValueError("Line integral overflow; check attenuation and spacing units.")
    integral = integral.astype(np.float32)
    transmission = np.exp(-integral.astype(np.float64)).astype(np.float32)
    return integral, transmission, silhouette, {
        "angles_xyz_degrees": angles.tolist(), "rotation_order": "fixed X then Y then Z",
        "projection_axis": axis, "detector_row_col_axes": [a for a in "zyx" if a != axis],
        "detector_pixel_spacing": [float(s) for i, s in enumerate(out_spacing) if i != ray_axis],
        "integration_step": float(out_spacing[ray_axis]), "sampled_shape_zyx": list(shape),
        "geometry": "parallel_beam", "interpolation": "linear attenuation; nearest mask",
        "detector_origin": "centered on rotation center; no crop or image resize"}


def bounding_box(mask):
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        return None
    return [int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1]


def save_projection(output_dir, stem, integral, transmission, mask, metadata, gamma=1.0):
    """NPZ is quantitative; PNGs have a fixed display mapping across all poses."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("Preview gamma must be positive and finite.")
    paths = {"quantitative": output_dir / f"{stem}.npz",
             "transmission": output_dir / f"{stem}_transmission16.png",
             "preview": output_dir / f"{stem}_preview.png",
             "mask": output_dir / f"{stem}_mask.png",
             "metadata": output_dir / f"{stem}.json"}
    for path in paths.values():
        if path.exists():
            raise ValueError(f"Output already exists: {path}. Choose a new output directory.")
    np.savez_compressed(paths["quantitative"], line_integral=integral,
                        transmission=transmission, mask=mask.astype(np.uint8))
    Image.fromarray(np.rint(transmission * 65535).astype(np.uint16)).save(paths["transmission"])
    Image.fromarray(np.rint(np.power(transmission, gamma) * 255).astype(np.uint8)).save(paths["preview"])
    Image.fromarray(mask.astype(np.uint8) * 255).save(paths["mask"])
    metadata = dict(metadata, image_shape_hw=list(transmission.shape),
                    bbox_xyxy_exclusive=bounding_box(mask), preview_gamma=gamma,
                    mask_definition="projected 3D support; not a visibility/occlusion label",
                    statistics={"line_integral_min": float(integral.min()),
                                "line_integral_max": float(integral.max()),
                                "minimum_transmission": float(transmission.min()),
                                "mask_pixels": int(mask.sum()),
                                "near_opaque_fraction_in_mask": float(np.mean(transmission[mask] < 0.01))
                                if mask.any() else 0.0},
                    outputs={k: p.name for k, p in paths.items()})
    paths["metadata"].write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    return metadata


def parser():
    p = argparse.ArgumentParser(prog='run.py ct', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="One CT TIFF or one directory of CT slices")
    p.add_argument("--inspect", action="store_true", help="Inspect values/layout without projecting")
    p.add_argument("--axes", choices=["".join(v) for v in itertools.permutations("ZYX")])
    p.add_argument("--series", type=int, help="Explicit TIFF series selection (tifffile only)")
    p.add_argument("--reader", choices=["auto", "tifffile", "pillow"], default="auto")
    p.add_argument("--output", default="projections")
    p.add_argument("--mode", choices=["relative", "mu", "hu"], help="Required for generation")
    p.add_argument("--spacing", nargs=3, type=float, metavar=("DZ", "DY", "DX"),
                   help="Voxel spacing in mm; relative mode may use unit spacing provisionally")
    p.add_argument("--scale", type=float, default=0.01, help="Relative-mode attenuation factor; provisional")
    p.add_argument("--background", type=float, help="Background after slope/intercept; default 0 or HU -1000")
    p.add_argument("--slope", type=float, default=1.0)
    p.add_argument("--intercept", type=float, default=0.0)
    p.add_argument("--mu-water", type=float, help="HU conversion coefficient in 1/mm; no assumed energy")
    p.add_argument("--foreground-threshold", type=float, default=0.0, help="Threshold above background")
    p.add_argument("--mask", help="Optional aligned 3D foreground TIFF or slice directory (nonzero=object)")
    p.add_argument("--projection-axis", choices=list(AXIS), default="x")
    p.add_argument("--views", nargs="+", default=["0,0,0", "0,45,0", "0,90,0", "30,45,0"],
                   help="Poses as X,Y,Z degrees, e.g. --views 0,0,0 0,45,0 30,45,0")
    p.add_argument("--output-step", type=float, help="Isotropic rotated sample step; default min spacing")
    p.add_argument("--slab-voxels", type=int, default=4_000_000)
    p.add_argument("--max-samples", type=int, default=2_000_000_000)
    p.add_argument("--preview-gamma", type=float, default=1.0, help="Preview only; raw transmission unchanged")
    p.add_argument("--object-id", help="Stable physical-object identity for dataset splitting")
    p.add_argument("--class-name", default="unspecified")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        data, input_info = load_volume(args.input, args.axes, args.series, args.reader)
        print(json.dumps(input_info, indent=2))
        if args.inspect:
            print("Confirm slice order, voxel spacing, CT units, and background with the data provider.")
            return 0
        if args.mode is None:
            raise ValueError("Generation requires --mode relative, mu, or hu; do not guess CT units.")
        poses = [tuple(float(v) for v in pose.split(",")) for pose in args.views]
        if any(len(v) != 3 or not np.isfinite(v).all() for v in poses):
            raise ValueError("Each --views pose must have three finite X,Y,Z angles.")
        spacing = args.spacing
        if spacing is None:
            if args.mode != "relative":
                raise ValueError("Physical mu/HU mode requires --spacing DZ DY DX in mm.")
            spacing = [1.0, 1.0, 1.0]
            warnings.warn("Using unit voxel spacing. Shape and attenuation remain provisional.")
        supplied_mask = None
        mask_info = None
        if args.mask:
            supplied_mask, mask_info = load_volume(args.mask, args.axes, args.series, args.reader)
            supplied_mask = supplied_mask != 0
        mu, support, calibration = to_attenuation(
            data, args.mode, args.background, args.scale, args.mu_water, args.slope,
            args.intercept, args.foreground_threshold, supplied_mask)
        del data, supplied_mask
        if not support.any():
            warnings.warn("Foreground is empty; projections will be white with empty masks.")
        if args.mode == "relative":
            warnings.warn("Relative mode creates an appearance baseline, not calibrated scanner attenuation.")
        versions = {}
        for package in ("numpy", "scipy", "Pillow", "tifffile"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                pass
        output = Path(args.output)
        if output.exists() and any(output.iterdir()):
            raise ValueError(f"Output directory is not empty: {output}. Choose a new run directory.")
        output.mkdir(parents=True, exist_ok=True)
        object_id = args.object_id or Path(args.input).stem
        run = {"script_version": VERSION, "dependencies": versions, "input": input_info,
               "mask_input": mask_info, "object_id": object_id, "class_name": args.class_name,
               "input_spacing_zyx": list(spacing),
               "spacing_status": "user_supplied_mm" if args.spacing else "assumed_unit_voxels",
               "calibration": calibration, "views": [], "completed": False}
        manifest = output / "manifest.json"
        manifest.write_text(json.dumps(run, indent=2) + "\n")
        for i, angles in enumerate(poses):
            a, t, mask, geometry = project(mu, support, spacing, angles, args.projection_axis,
                                           args.output_step, args.slab_voxels, args.max_samples)
            view_info = {k: v for k, v in run.items() if k not in ("views", "completed")}
            view_info["geometry"] = geometry
            metadata = save_projection(output, f"view_{i:03d}", a, t, mask,
                                       view_info, args.preview_gamma)
            run["views"].append({"index": i, "angles_xyz_degrees": list(angles),
                                 "files": metadata["outputs"]})
            manifest.write_text(json.dumps(run, indent=2) + "\n")
            print(f"Saved view {i + 1}/{len(poses)}: angles={angles}, shape={t.shape}, "
                  f"Amax={a.max():.4g}, Tmin={t.min():.4g}", flush=True)
        run["completed"] = True
        manifest.write_text(json.dumps(run, indent=2) + "\n")
        print(f"Done: {output.resolve()}")
        return 0
    except (ValueError, OSError, MemoryError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
