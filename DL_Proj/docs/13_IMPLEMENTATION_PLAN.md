# Project 4 — Implementation Plan (phased)

**Goal:** a complete, runnable, clearly-structured Project 4 pipeline inside `DL_Proj/`.
**Reality on this machine:** STCray and PIDray are not available; the local
scanner pseudo-colour X-ray instances (`knife-xray`, `wrench_Xray`) and the local
3D CT volumes (`*.tif`, `PocketKnife2.vol`) are used as the **local substitute**
source/target domains. Every substitution is configurable and labelled in the docs.

Each phase is a numbered script under `scripts/` and a module under `src/project4/`.

> **Status: all phases implemented.** Every phase below is done and exercised
> end to end by `scripts/run_all.py --config configs/smoke.yaml` (exit 0) with
> **76 passing tests**. Remaining work is scale-up training and the written
> deliverables — see `docs/12_DONE_AND_TODO.md`.

---

## Phase 0 — Environment & configuration  ✅ (this step)
- `project4/config.py` — config loader (YAML + attribute access), path resolution
- `project4/utils/` — io, colour, logging, visualisation
- `configs/default.yaml` — the single source of truth for all phases
- `scripts/00_check_env.py` — verify interpreter, packages, GPU, data presence

## Phase 1 — Data foundation
- `project4/data/ct.py` — load 3D CT volumes: `.tif/.tiff` (tifffile, any dtype), `.vol`+`.vgl`, NIfTI/MHA (SimpleITK)
- `project4/data/crops.py` — crop standardisation: tight mask bbox → aspect fit → centre square pad → 256×256 (approach from `threat_colorization/data.py`)
- `project4/data/xray.py` — target instance extraction: auto background mask (+ optional provided masks), largest component, hole fill
- `project4/data/projections.py` — wrap `projection/drr.py` to project a loaded volume to grayscale + mask
- `project4/data/manifests.py` — build/validate manifests; **object-grouped** splits
- `project4/data/dataset.py` — unpaired `torch` datasets for translation

## Phase 2 — Dataset builders
- `scripts/02_build_source.py` — CT volumes → grayscale projection crops (source domain)
- `scripts/03_build_target.py` — X-ray images → isolated RGB crops + alpha (target domain)
- `scripts/04_build_manifests.py` — grouped train/val/test manifests + leakage assertions

## Phase 3 — Models
- `project4/models/networks.py` — ResNet-9 generator (feature taps for NCE), 70×70 PatchGAN discriminator, 2-layer MLP
- `project4/models/cyclegan.py` — Model A (2 generators, 2 discriminators, cycle + identity)
- `project4/models/cut.py` — Model B (CUT: PatchNCE) **and SP-CUT** (CUT + mask-aware structure loss)
- `project4/models/registry.py` — `build_model(name, cfg)`

## Phase 4 — Training
- `project4/training/buffer.py` — image replay buffer
- `project4/training/translation.py` — train loop for all three models; AMP, LR decay,
  checkpoints, sample grids, validation composite score
- `scripts/05_train_translation.py`

## Phase 5 — Generation
- `scripts/06_generate.py` — run a frozen checkpoint over held-out test projections

## Phase 6 — Composition
- `project4/composition/compose.py` — place generated threat + alpha onto a benign
  background; transform the mask and derive boxes
- `scripts/07_compose.py`

## Phase 7 — Detection (downstream utility)
- `project4/detection/dataset.py` — detection dataset (image + boxes)
- `project4/detection/model.py` — torchvision Faster R-CNN (single-class) wrapper
- `project4/detection/evaluate.py` — AP / AP50 / AP75 / precision / recall (no pycocotools)
- `scripts/08_train_detector.py` — D0 (real only) vs D1/D2 (real + synthetic)

## Phase 8 — Evaluation
- `project4/evaluation/appearance.py` — FID + KID (Inception-v3 features, torchvision)
- `project4/evaluation/color.py` — Lab/HSV distribution distances
- `project4/evaluation/structure.py` — edge/gradient preservation
- `project4/evaluation/bootstrap.py` — paired bootstrap CIs
- `scripts/09_eval_appearance.py`, `scripts/10_eval_detector.py`

## Phase 9 — Orchestration, tests, docs
- `scripts/run_all.py` — run phases end-to-end
- `scripts/run_comparison.py` — model cohort (CycleGAN / CUT / SP-CUT) + aggregate report
- `tests/` — crops, networks, CUT loss, splits, composition, AP, metrics
- `README.md`, `docs/12_DONE_AND_TODO.md` update

---

## Clean code layout

```text
DL_Proj/
  configs/default.yaml          all settings
  scripts/                      thin runnable CLIs (00..10, run_all)
  src/project4/
    config.py  seeding.py
    utils/       io colour logging viz
    data/        ct crops xray projections manifests dataset
    projection/  drr.py (implemented Stage 1)
    models/      networks cyclegan cut registry
    training/    buffer translation
    composition/ compose
    detection/   dataset model evaluate
    evaluation/  appearance colour structure bootstrap
  tests/
  work/                        derived data (git-ignored)
    source/ target/ manifests/ checkpoints/ generated/ composed/ detections/ reports/
```
