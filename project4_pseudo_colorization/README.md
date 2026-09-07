# X-CAD Project 4: Pseudo-Colorization

Structure-preserving unpaired translation of 3D CT-derived grayscale projections
into pseudo-colored baggage X-ray appearance, to augment prohibited-item detection
training data.

## Research goal

Bridge the gap between grayscale CT projections of threat objects and the
pseudo-colored output of real airport baggage scanners using **CycleGAN / CUT /
SP-CUT**, then composite synthetic threats into benign baggage scenes and measure
detector improvement on untouched real test sets. See `docs/01_PROPOSAL_ANALYSIS.md`.

## Current status

- **Stage 1 implemented:** the projection engine (`project4.projection.drr`) that
  converts 3D CT volumes into quantitative 2D grayscale projections (NPY + PNG
  preview + JSON metadata). Tests: 7/7 passing.
- **Stage 2-5 documented, not yet implemented:** masks/manifests, translation
  models, composition, and detector evaluation (see `docs/`, `environment/ENVIRONMENT_BASELINE.md`).

## Quick start (projection engine)

```bash
# install (editable, dev extras optional)
pip install -e . --no-deps

# run tests
pytest

# generate a projected orbit from a volume / demo scan
python -m project4.projection.drr demo_ct_scan.nii.gz \
    --output-dir projections --views 8 --intensity-kind arbitrary
```

## Layout

```
src/project4/
  projection/   DRR projection engine (drr.py) - implemented
  data/         manifests, splits, normalization (planned)
  models/       CycleGAN / CUT / SP-CUT (planned)
  training/     training loops (planned)
  composition/  scene composition (planned)
  detection/    detectors (planned)
  evaluation/   metrics (planned)
configs/        experiment configs (data/model/experiment/detector)
docs/           11 design documents (see docs/10_PREFLIGHT_CHECKLIST.md)
environment/    environment/version baseline record
tests/          pytest suite
```

## Environment note

The active interpreter is Python 3.14.7; the installed PyTorch is **CPU-only**.
Installing a CUDA-enabled torch build is required before any GPU training. See
`environment/ENVIRONMENT_BASELINE.md` for the full record and blockers.
