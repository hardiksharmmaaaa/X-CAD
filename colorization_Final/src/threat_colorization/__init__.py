"""Threat Colorization — RegionUNet for masked threat colorization.

This package provides:
- RegionUNet: U-Net predicting Lab a,b from brightness + threat mask
- Mask-weighted preprocessing (pack_region)
- CIE Lab color space conversion (D65)
- Training and inference CLI
"""

from .model import RegionUNet, region_l1
from .data import pack_region, read_mask, read_image, rgb_to_lab, lab_to_rgb
from .color_space import rgb_to_lab as _rgb_to_lab, lab_to_rgb as _lab_to_rgb

__all__ = [
    "RegionUNet",
    "region_l1",
    "pack_region",
    "read_mask",
    "read_image",
    "rgb_to_lab",
    "lab_to_rgb",
]

__version__ = "1.0.0"