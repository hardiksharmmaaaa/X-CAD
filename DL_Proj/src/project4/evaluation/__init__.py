"""project4.evaluation - appearance, colour, structure, and bootstrap metrics.

Self-contained metrics (no ``clean-fid`` / ``scikit-learn`` / ``pycocotools``):

* :mod:`appearance` - FID and KID over torchvision feature embeddings,
* :mod:`color` - Lab/HSV histogram distances (hue is circular),
* :mod:`structure` - gradient correlation and SSIM for structure preservation,
* :mod:`bootstrap` - paired and single-sample bootstrap confidence intervals.
"""

from __future__ import annotations

from .appearance import (
    FeatureExtractor,
    evaluate_appearance,
    extract_features,
    frechet_distance,
    kid,
)
from .bootstrap import bootstrap_ci, compare_models, paired_bootstrap_ci
from .color import channel_histograms, colour_report, histogram_intersection, wasserstein_1d
from .structure import edge_map, structure_preservation, structure_report

__all__ = [
    "FeatureExtractor",
    "bootstrap_ci",
    "channel_histograms",
    "colour_report",
    "compare_models",
    "edge_map",
    "evaluate_appearance",
    "extract_features",
    "frechet_distance",
    "histogram_intersection",
    "kid",
    "paired_bootstrap_ci",
    "structure_preservation",
    "structure_report",
    "wasserstein_1d",
]
