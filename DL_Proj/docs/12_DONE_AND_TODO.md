# Project 4 — Done / To-Do

**Scope:** this document describes only `DL_Proj/` (originally scaffolded as
`project4_pseudo_colorization/`). It is a working checklist, not a design doc.
**Snapshot:** all five pipeline stages implemented and exercised end to end.
The **full run** has completed on the local substitute domains (336 source
projections from 14 CT volumes; 105 real pseudo-colour X-rays) and the
**CycleGAN / CUT / SP-CUT cohort** plus the D0-vs-D1 detector study are done,
with `REPORT.md`, `comparison/COMPARISON.md` and `docs/figures/` produced.
Tests: **76 passed**.

Legend: `[x]` done · `[~]` partial / documented deviation · `[ ]` not started

---

## Status at a glance

| # | Stage / deliverable | Status |
|---|---|---|
| G0 | Environment audit | `[x]` done |
| 1 | CT projection + mask projection (incl. `.tif` / `.vol`) | `[x]` done |
| 2 | Data, object-grouped splits, real-instance crops | `[x]` done |
| 3 | CycleGAN + CUT (+ SP-CUT), loss ablation | `[x]` done |
| 4 | Training matrix (conditions × seeds) | `[~]` cohort run at 1 seed × 60 epochs; more seeds pending |
| 5 | Scene composition | `[x]` done |
| 6 | Detector study (AP / mAP / precision / recall) | `[x]` done (AP saturates on the tiny test split — see report caveat) |
| 7 | FID/KID + Lab/HSV + structure + bootstrap | `[x]` done |
| — | Data (CT masks, STCray, PIDray) | `[~]` local substitutes used |
| — | Checkpoints, results | `[x]` full run + cohort produced (`work*/`, `comparison/`, `REPORT.md`) |
| — | Report, presentation, demo video | `[~]` report + figures done; presentation/video pending |

---

## DONE

### Fixed during integration
- [x] `PatchNCELoss` positive logits: `positive` is `(B,N,C)`, so the per-patch
  score must be an element-wise dot `(B,N,1)` — a `bmm` produced the full
  `(B,N,N)` grid and silently scored every query against `positive[0]`, freezing
  the NCE term near `ln(negatives)`. Fixed + covered by a regression test.
- [x] Latent config keys (`nce_dim`, `nce_hidden`, `nce_negatives`, `gan_mode`)
  and `detection.{size,min_size,pretrained,iou_thresholds}` declared in
  `default.yaml`; dead keys (`beta_struct`, `source.save_npy`) removed.
- [x] Inception weights selection made torchvision-0.28 compatible
  (`IMAGENET1K_V1` fallback); FID/KID degrade gracefully with <2 samples.
- [x] Detector backbone weights pre-fetched into the torch hub cache
  (`~/.cache/torch/hub/checkpoints/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth`,
  sha256 prefix verified). `build_detector(pretrained=True)` therefore loads
  from cache instead of downloading — a transient network stall on the COCO
  weights download had hung step 08. If the cache is absent the code still
  falls back to random weights rather than crashing.
- [x] **Detector init held constant across the cohort**: CUT / SP-CUT / CycleGAN
  detectors are all built with the same pretrained Faster R-CNN init, so the
  D0-vs-D1 (real vs real+synthetic) comparison isolates the translation model.
  Any model whose detector init differs would not be comparable.

### Packaging & environment
- [x] `pyproject.toml` (src-layout, package `project4`, `project4_drr` CLI, pytest config with `--basetemp` for the Windows temp-dir issue), `.gitignore`
- [x] `environment/ENVIRONMENT_BASELINE.md`, `environment/requirements-core.lock.txt`
- [x] `scripts/00_check_env.py` — versions, CUDA, source/target discovery

### Stage 1 — projection engine
- [x] `src/project4/projection/drr.py` — SimpleITK load/validate, canonical isotropic resample, physical-space Euler rotation, line-integral + MIP, transmission, 3D-mask → 2D support mask, NPY/PNG/JSON save
- [x] `scripts/make_toy_ct.py` — deterministic synthetic CT + mask fixture

### Stage 2 — data
- [x] `data/ct.py` — `VolumeSpec`, `discover_volumes`, `load_volume_array` (`.tif/.tiff` via tifffile incl. float16/64, `PocketKnife2.vol` via `.vgl` GridSize, SimpleITK formats), `make_ct_volume`, `foreground_mask`
- [x] `data/crops.py` — `tight_bbox`, `square_pad` (aspect-fit + centre pad, exact inverse geometry)
- [x] `data/xray.py` — provided-mask preference, background-subtraction alpha fallback, largest component + hole fill
- [x] `data/projections.py` — volume → standardised projection crops; auto stride/downsample + spacing cap so the 6 GB `.vol` is tractable
- [x] `data/manifests.py` — record schema, validation, grouped/random splits, leakage assertion, summary
- [x] `data/dataset.py` — unpaired translation dataset + deterministic generation dataset
- [x] `scripts/02_build_source.py`, `03_build_target.py`, `04_build_manifests.py`

### Stage 3 — models & training
- [x] `models/networks.py` — `ResnetGenerator` (5 encoder taps), `PatchDiscriminator`, `PatchSampleMLP`, init/norm helpers
- [x] `models/losses.py` — LSGAN/vanilla/WGAN, `PatchNCELoss`, structure + masked-structure losses
- [x] `models/cyclegan.py` — dual generator/discriminator, cycle + identity, image pool, channel-aware identity handling
- [x] `models/cut.py` — CUT/SP-CUT with luminance-initialised re-embedding for the 1→3 channel NCE
- [x] `models/base.py`, `models/registry.py` — AMP-aware step, checkpointing, `build_model`
- [x] `training/buffer.py`, `training/translation.py` — loop, LR decay, sample grids, validation-based checkpoint selection
- [x] `scripts/05_train_translation.py`
- [x] `scripts/run_comparison.py` — CycleGAN / CUT / SP-CUT cohort in isolated work dirs + `comparison/COMPARISON.md`

### Stage 4 — composition
- [x] `composition/compose.py` — isolated + scene modes, procedural benign backgrounds, auto threat boxes
- [x] `scripts/06_generate.py`, `07_compose.py`

### Stage 5 — detection & evaluation
- [x] `detection/dataset.py`, `model.py`, `evaluate.py` — Faster R-CNN, training loop, hand-rolled COCO-style AP (no `pycocotools`)
- [x] `evaluation/appearance.py` — Inception/ResNet feature taps, FID, KID (graceful offline + small-N handling)
- [x] `evaluation/color.py`, `structure.py`, `bootstrap.py` — Lab/HSV distances (circular hue), gradient/SSIM preservation, bootstrap CIs
- [x] `scripts/08_train_detector.py`, `09_eval_appearance.py`, `10_eval_detector.py`, `run_all.py`

### Tests
- [x] `tests/test_projection.py` (7), `test_data_pipeline.py` (9), `test_color.py` (3), `test_models.py` (13), `test_composition.py` (5), `test_detection.py` (20), `test_evaluation.py` (19) — **76 passed**

---

## Documented deviations (no STCray / PIDray)

- [~] **Source domain:** local 3D CT volumes (`.tif` stacks + `PocketKnife2.vol`) instead of a curated CT set
- [~] **Target domain:** local scanner X-ray instances (`knife-xray` 52, `wrench_Xray/wrench` 53) instead of STCray/PIDray
- [~] **Splits:** grouped by physical object for source; target has only two acquisition groups (dates) → falls back to a random split when a domain has < 3 groups, logged and acknowledged
- [~] **Metrics:** FID/KID/AP/bootstrap implemented locally (no `clean-fid` / `pycocotools` / `sklearn`)
- Config still holds swap-in slots `paths.stcray_root` / `paths.pidray_root` for the real datasets

---

## TO DO

### Scale-up (code done, needs compute + the real datasets)
- [x] Full run with `configs/default.yaml` (24 views, 60 epochs) per model
- [~] Training matrix: `{cyclegan, cut, sp_cut}` × 2 target domains × 3 seeds
      (cohort run at 1 seed; extra seeds/domains still open)
- [ ] Ablation A0/A1/A2 (SP-CUT λ_struct and NCE temperature/patches)
- [ ] Obtain STCray + PIDray; fill `data/dataset_registry.csv` with release IDs + SHA-256
- [ ] Aligned 3D CT threat masks (currently derived by thresholding only)
- [ ] Uniform SO(3) view sampler with quaternion storage (`drr.py` is yaw-orbit only)
- [ ] Soft anti-aliased alpha masks; boundary-touching/empty mask rejection

### Deliverables
- [x] Report (`REPORT.md`) + figures (`docs/figures/`); comparison table (`comparison/`)
- [~] Archive checkpoints, generated/composed samples, metric tables — present in the
      (gitignored) `work*/` dirs; make a permanent results archive if needed
- [ ] Presentation, demo video
- [ ] Container/CI (`Dockerfile`, `uv.lock`) — optional for the assignment

---

## Critical path

```text
full training runs -> frozen generator evaluation -> composition sweep
-> detector D0..D1 on untouched test sets -> report      [DONE, 1 seed]
```

### Immediate next actions
1. [x] Run `python scripts/run_all.py` (full config) on the RTX 4090.
2. [x] Sweep `model.name=cyclegan|cut|sp_cut` via `scripts/run_comparison.py`.
3. [ ] Add more seeds / a second target domain for variance estimates.
4. [x] Assemble the report from `work/reports/*.json` + grids (`scripts/11_make_report.py`).
5. [ ] Swap in STCray/PIDray when available and re-run stages 3–5.
6. [ ] Record the demo video / build the presentation.
