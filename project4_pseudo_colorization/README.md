# X-CAD Project 4 — Pseudo-Colorization of CT Projections

Synthetic pseudo-color generation for airport security X-ray baggage screening:
structure-preserving unpaired translation of 3D CT-derived grayscale projections
into scanner-style pseudo-colored baggage X-ray appearance, and downstream
prohibited-item detection augmentation.

This is **Project 4** of the X-CAD research program (see the [parent README](../README.md)).

## Research question

Can an unpaired image-translation model learn scanner-specific pseudo-color
appearance from real X-ray threat instances while preserving the geometry of
grayscale CT-derived projections, and do the resulting samples improve
prohibited-item detection on untouched real test images?

Two linked hypotheses:

- **H1 — appearance:** structure-preserving unpaired translation (CycleGAN / CUT /
  SP-CUT) makes CT projections closer to a real scanner domain in texture and color.
- **H2 — utility:** supplementing real detector training data with these synthetic
  threats improves real-test AP/mAP without materially reducing precision or recall.

> **Important:** pseudo-colorization here is *plausible target-domain appearance
> synthesis*, not recovery of physically correct material color. A grayscale
> projection collapses material attenuation and thickness into a line integral, so
> the grayscale-to-color mapping is fundamentally underdetermined. See
> `docs/01_PROPOSAL_ANALYSIS.md`.

## Pipeline (end-to-end)

```
CT volume + 3D mask                 real X-ray datasets (STCray, PIDray)
        |                                     |
        v                                     v
┌────────────────────┐   ┌──────────────────────────────────┐
│  1. DRR projection │   │  2. Real instance extraction     │
│   (line integrals) │   │   (mask decode -> normalized      │
│   grayscale 256²   │   │    square-padded crops, RGB)      │
└────────┬───────────┘   └──────────────┬───────────────────┘
         │                              │     (unpaired)
         └──────────────┬───────────────┘
                        v
        ┌───────────────────────────────┐
        │  3. Unpaired translation      │  CycleGAN / CUT / SP-CUT
        │   grayscale -> pseudo-color   │  (ResNet-9 gen + PatchGAN)
        └──────────────┬────────────────┘
                       v
        ┌───────────────────────────────┐
        │  4. Scene composition         │  synthesized threat + alpha mask
        │   into benign baggage scenes  │  -> annotated training images
        └──────────────┬────────────────┘
                       v
        ┌───────────────────────────────┐
        │  5. Detector evaluation       │  real-only vs real + synthetic
        │   Faster R-CNN R50-FPN/RTMDet │  COCO AP on untouched test sets
        └───────────────────────────────┘
```

Each stage is a milestone gate (G0–G5) defined in `docs/06_TIMELINE_AND_MILESTONES.md`.

## Training conditions

Four primary conditions (two methods × two target domains), three seeds each:

| Source | Target | Model |
|---|---|---|
| Same CT train projections | STCray train instances | CycleGAN |
| Same CT train projections | STCray train instances | CUT |
| Same CT train projections | PIDray train instances | CycleGAN |
| Same CT train projections | PIDray train instances | CUT |

**Proposed contribution — SP-CUT:** a CUT variant with mask-aware
luminance-gradient preservation (Sobel gradient + low-frequency luminance
matching inside the object support mask) to discourage shape/edge hallucination.

## Current status

- **Stage 1 implemented:** projection engine (`project4.projection.drr`) converts
  3D CT volumes (NIfTI/MHA/MHD/NRRD) into quantitative 2D projections
  (`line_integral` / `mip`) with NPY + PNG preview + JSON metadata. Tests: 7/7 passing.
- **Stages 2–5 documented, not yet implemented:** manifests/splits, real instance
  extraction, translation models, scene composition, detector evaluation.
- **Preflight (G0):** environment locked and CUDA verified; data governance
  (permissions, mask availability, CT intensity semantics) still pending — see
  `docs/10_PREFLIGHT_CHECKLIST.md` and `environment/ENVIRONMENT_BASELINE.md`.

## Repository layout

```
src/project4/
  projection/   DRR projection engine (drr.py)            [implemented]
  data/         manifests, grouped splits, normalization  [planned]
  models/       CycleGAN / CUT / SP-CUT                   [planned]
  training/     training loops, experiment orchestration  [planned]
  composition/  scene composition into baggage            [planned]
  detection/    detectors and COCO evaluation             [planned]
  evaluation/   appearance / color / structure metrics    [planned]
configs/        Hydra-style baseline configs (data/model/experiment/detector)
docs/           11 design documents (see docs/10_PREFLIGHT_CHECKLIST.md)
environment/    version baseline record + requirements lock
scripts/        utility scripts (e.g. make_toy_ct.py)
tests/          pytest suite (7 tests, deterministic seeding)
```

## Quick start (projection engine)

```bash
# install the package (editable)
pip install -e . --no-deps

# run tests
pytest

# generate a projection orbit from the demo scan
python -m project4.projection.drr demo_ct_scan.nii.gz \
    --output-dir projections --views 8 --intensity-kind arbitrary

# make a deterministic synthetic CT + mask fixture (CI-ready)
python scripts/make_toy_ct.py --out data/fixtures/toy_ct.nii.gz
```

## Data expectations

- **Source domain:** 3D CT volumes of prohibited items with matching 3D binary
  threat masks; intensities declared as `hu`, `linear_attenuation`, or `arbitrary`.
- **Target domains:** STCray (CVPR 2025) and PIDray (ICCV 2021), both needing
  pixel-level instance masks and a frozen archive/version.
- **Raw dataset archives are gitignored** and kept local; only registry/schema and
  documentation are versioned (`data/`).

## Environment note

Active interpreter is **Python 3.14.7**; **torch 2.13.0+cu130 / torchvision
0.28.0+cu130 verified on RTX 4090** (CUDA runtime 13.0). Manifest and full version
baseline: `environment/ENVIRONMENT_BASELINE.md`, locked via
`environment/requirements-core.lock.txt`. Remaining extras (hydra, astra/tigre,
mmdet, etc.) are declared in `pyproject.toml` and pending install for later stages.

## Documentation

- `docs/01_PROPOSAL_ANALYSIS.md` — research question, corrections, scope, success criteria
- `docs/02_DATA_AND_PROJECTION_PROTOCOL.md` — data + projection protocol
- `docs/03_ARCHITECTURE_PLAN.md` — system architecture and model designs
- `docs/04_TRAINING_AND_EXPERIMENT_PLAN.md` — training configs and experiment matrix
- `docs/05_EVALUATION_PROTOCOL.md` — appearance, color, structure, detector metrics
- `docs/06_TIMELINE_AND_MILESTONES.md` — 14-week schedule and gates
- `docs/07_TECHNOLOGY_AND_REPRODUCIBILITY.md` — tech stack and reproducibility rules
- `docs/08_RISKS_AND_BACKGROUND_CHECKS.md` — risk register and background checks
- `docs/09_REFERENCES.md` — verified bibliography
- `docs/10_PREFLIGHT_CHECKLIST.md` — go/no-go checklist