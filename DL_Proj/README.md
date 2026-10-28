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

All five stages are implemented and exercised end to end by
`scripts/run_all.py` (validated with `configs/smoke.yaml`).

- **Stage 1 — projection:** `project4.projection.drr` converts 3D CT volumes into
  quantitative 2D projections (`line_integral` / `mip`) with NPY + PNG preview +
  JSON metadata.
- **Stage 2 — data:** CT volume loading (`.tif`/`.vol`/SimpleITK), object masks,
  projection→crop standardisation, real X-ray instance extraction (provided masks
  preferred, background subtraction fallback), manifests and group-aware splits.
- **Stage 3 — translation:** CycleGAN, CUT and SP-CUT (ResNet-9 generator +
  PatchGAN + PatchNCE), AMP training loop, checkpoint selection.
- **Stage 4 — composition:** isolated and scene modes, procedural benign
  backgrounds, auto-generated threat boxes.
- **Stage 5 — evaluation:** FID/KID, Lab/HSV distribution distances, gradient/SSIM
  structure preservation, bootstrap CIs, and a Faster R-CNN D0-vs-D1 detector study
  with hand-rolled COCO-style AP (no `pycocotools`).
- **Tests:** `python -m pytest tests -q` → **76 passed**.

### Dataset deviation (important)

STCray and PIDray are **not available in this repository**. The pipeline therefore
runs on clearly-documented **local substitute domains**, and the config keeps
swap-in slots (`paths.stcray_root`, `paths.pidray_root`) for the assignment
datasets. See `docs/13_IMPLEMENTATION_PLAN.md` for the full deviation log.

#### Exactly which images are used

**Source domain** — the local 3-D CT volumes are projected to grayscale
(line-integral DRR, 24 azimuthal views each, square-padded to 256²):

| Path | Images | Notes |
|---|---|---|
| `2D_colorization/Data/Threats_Volumes_1/*.tif` | 14 volumes | K2, K3, P1–P4, S1, S2, S4, S6, Scissors, w2, w3, Wrenches (~200–260 MB each) |
| `2D_colorization/Data/Threats_Volumes/*.tif` | 2 volumes | S2, w2 — same names as above |
| `CT_Volumes/pocketknife-images/PocketKnife2.vol` | 1 volume | 5.8 GB headerless float32 (+ `.vgl` header), grid 308×2186×2265 |

17 volumes are discovered; **14 yield signal → 336 source crops** (14 × 24 views).
3 are skipped as flat/empty (`S1`, and the duplicate `S2` / `w2` in
`Threats_Volumes`). The 50 `PocketKnife2 *.png` files next to the `.vol` are 2-D
slices and are **ignored** — the loader reads the 3-D volume itself.

**Target domain** — real scanner pseudo-colour X-rays (the style to learn):

| Path | Images |
|---|---|
| `Colorization_newdata_exp/knife-xray/*.jpg` | 52 |
| `UNET_exp/wrench_Xray/wrench/*.jpg` | 53 (some `- Copy` duplicates) |
| **total** | **105**, with provided masks in `threat_colorization/masks`, `UNET_exp/data/masks/wrench` |

**Deliberately not used as source** — these are 2-D images, not CT volumes, so
there is no depth to project: `2D_colorization/Data/Images-spanner/Spanner 1–3.tif`
and `CT_Volumes/wrench-images/Spanner 1.tif` (all shape `951×1562×3` RGB), and
`2D_colorization/Data/Scissors/*.jpg`. They could be added to the *target* domain
instead (they are 2-D colour), but they have no masks and would shift the learned
style.

The task is **unpaired**: CT volume → grayscale projection is the source, and the
real colour X-rays are the target; the two are never paired.


## Repository layout

```
src/project4/
  projection/   DRR projection engine (drr.py)              [implemented]
  data/         volumes, crops, instances, manifests, torch datasets
  models/       ResNet/PatchGAN nets, CycleGAN, CUT/SP-CUT, losses, registry
  training/     AMP training loop, checkpointing, image buffer
  composition/  paste generated threats into benign scenes (+ boxes)
  detection/    Faster R-CNN, training loop, COCO-style AP evaluation
  evaluation/   FID/KID, Lab/HSV distances, structure, bootstrap CIs
  config.py     attribute-access config loader
  seeding.py    deterministic seeding
configs/        default.yaml (full run) + smoke.yaml (fast end-to-end check)
docs/           design documents + 12_DONE_AND_TODO.md + 13_IMPLEMENTATION_PLAN.md
environment/    version baseline record + requirements lock
scripts/        00_check_env … 10_eval_detector + run_all.py + run_comparison.py
tests/          pytest suite (76 tests)
work/           gitignored run outputs (source/target/generated/checkpoints/…)
```

## Model comparison (H1 / ablation)

`scripts/run_comparison.py` runs the three conditions — **CycleGAN**, **CUT** and
**SP-CUT** (`lambda_struct=1.0`) — each in its own work dir (`work_cut`,
`work_sp_cut`, `work_cyclegan`) so nothing is overwritten, then aggregates the
metrics into `comparison/summary.json` and `comparison/COMPARISON.md`:

```bash
python scripts/run_comparison.py                 # all three conditions
python scripts/run_comparison.py --reuse cut=work # reuse an existing CUT run
python scripts/run_comparison.py --tags cut sp_cut
python scripts/run_comparison.py --skip-detector # appearance only (faster)
```

Steps are resumable: a step is skipped when its output already exists, so an
interrupted run can be restarted (add `--force` to re-run regardless). Use
`--reuse TAG=DIR` to fold an already-completed run (e.g. the `run_all.py` output
in `work/`) into the comparison instead of retraining it.

## Results / deliverables

After a full run plus the cohort, the results land in three tracked places:

| Artefact | What it is |
|---|---|
| `REPORT.md` | the write-up: method, data, appearance + detector results, figures |
| `comparison/COMPARISON.md`, `comparison/summary.json` | the CycleGAN / CUT / SP-CUT table and its raw numbers |
| `docs/figures/*.png` | committed copies of the report figures (so they render on a fresh clone) |

Generate/refresh them with:

```bash
python scripts/run_comparison.py --reuse cut=work   # cohort -> comparison/
python scripts/11_make_report.py                    # -> REPORT.md + docs/figures/
```

## Quick start (end to end)

```bash
# 0. optional: verify the environment and that data paths resolve
python scripts/00_check_env.py

# 1. fast end-to-end check on a handful of volumes/images (~minutes)
python scripts/run_all.py --config configs/smoke.yaml

# 2. full run on the local substitute domains
python scripts/run_all.py
```

Every script is standalone and takes `--config` plus repeated
`--override key.sub=value`:

```bash
# build the two domains, then the combined manifest with grouped splits
python scripts/02_build_source.py
python scripts/03_build_target.py
python scripts/04_build_manifests.py

# train one model; scan model.name over cyclegan | cut | sp_cut
python scripts/05_train_translation.py --override model.name=cut

# generate, compose synthetic detections, evaluate
python scripts/06_generate.py --split all
python scripts/07_compose.py
python scripts/08_train_detector.py
python scripts/09_eval_appearance.py
```

The Stage-1 engine can still be driven directly:

```bash
python scripts/make_toy_ct.py --out data/fixtures/toy_ct.nii.gz
python -m project4.projection.drr data/fixtures/toy_ct.nii.gz \
    --output-dir projections --views 8 --intensity-kind arbitrary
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