"""Generate a deterministic synthetic CT volume + matching mask fixture.

Reproducibility fixture for the projection pipeline and CI. Writes a NIfTI-like
volume (SimpleITK) and an aligned binary mask. Geometry is fully deterministic.

Typical use:
    python scripts/make_toy_ct.py --out data/fixtures/toy_ct.nii.gz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def _ellipsoid(shape_zyx: tuple[int, int, int], c: tuple[float, float, float], r: tuple[float, float, float]) -> np.ndarray:
    z, y, x = np.mgrid[0:shape_zyx[0], 0:shape_zyx[1], 0:shape_zyx[2]]
    d2 = ((z - c[0]) / r[0]) ** 2 + ((y - c[1]) / r[1]) ** 2 + ((x - c[2]) / r[2]) ** 2
    return (d2 <= 1.0).astype(np.float32)


def make_toy(
    shape_zyx: tuple[int, int, int] = (64, 128, 128),
    spacing_mm: tuple[float, float, float] = (2.0, 1.0, 1.0),
    intensity_value: float = 2100.0,
    seed: int = 0,
) -> tuple[sitk.Image, sitk.Image]:
    rng = np.random.default_rng(seed)
    volume = np.zeros(shape_zyx, dtype=np.float32)

    support = _ellipsoid(shape_zyx, (32, 64, 64), (20.0, 40.0, 40.0))
    volume[support > 0] = intensity_value

    blade = _ellipsoid(shape_zyx, (32, 64, 40), (3.0, 40.0, 3.0))
    volume[blade > 0] = 1600.0
    support[blade > 0] = 1.0

    volume += rng.normal(0.0, 40.0, size=shape_zyx).astype(np.float32) * 0.0

    img = sitk.GetImageFromArray(volume)
    img.SetSpacing(spacing_mm)
    mask = sitk.Cast(sitk.GetImageFromArray(support), sitk.sitkUInt8)
    mask.CopyInformation(img)
    return img, mask


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Make a deterministic toy CT fixture.")
    parser.add_argument("--out", type=Path, default=Path("data/fixtures/toy_ct.nii.gz"))
    parser.add_argument("--shape", type=int, nargs=3, default=[64, 128, 128], metavar=("Z", "Y", "X"))
    parser.add_argument("--spacing", type=float, nargs=3, default=[2.0, 1.0, 1.0], metavar=("Z", "Y", "X"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    img, mask = make_toy(tuple(args.shape), tuple(args.spacing), seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(args.out))
    mask_out = args.out.with_name(args.out.stem + "_mask.nii.gz")
    sitk.WriteImage(mask, str(mask_out))
    print(f"wrote volume  -> {args.out}")
    print(f"wrote mask    -> {mask_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
