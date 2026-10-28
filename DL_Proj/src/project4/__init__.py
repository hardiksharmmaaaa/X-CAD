"""project4 - X-CAD Project 4: Pseudo-colorization of 3D CT projections.

The package is organized into subpackages mirroring the pipeline stages:

- ``data``        : manifests, grouped splits, normalization, real extraction
- ``projection``  : DRR projection engine (3d2gray)
- ``models``      : CycleGAN / CUT / SP-CUT translation models
- ``training``    : training loops and experiment orchestration
- ``composition`` : scene composition of synthetic threats into baggage
- ``detection``   : detector configs and training
- ``evaluation``  : appearance, color, structure, and detector metrics

Only the projection and data subpackages are currently implemented.
"""

from __future__ import annotations

__version__ = "0.1.0"

from . import seeding

__all__ = ["seeding", "__version__"]
