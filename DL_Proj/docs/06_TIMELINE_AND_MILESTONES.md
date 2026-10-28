# Timeline and Milestones

## Planning assumptions

- One researcher, approximately 20–25 focused hours/week.
- One NVIDIA GPU with at least 24 GB VRAM.
- CT volumes, masks, and both real datasets are accessible by the end of week 1.
- Primary resolution is 256×256.
- Final primary comparisons use three seeds.
- Existing code is reused only after tests confirm its behavior and licensing.

Under these assumptions, plan for **14 weeks**. Add 2–4 weeks if masks/data approval are delayed, CT volumes need manual segmentation, or only an 8–12 GB GPU is available.

## 14-week plan

| Week | Work | Exit evidence |
|---:|---|---|
| 1 | Freeze research question; obtain data terms; audit CT metadata, releases, annotations, GPU/storage | Signed-off preflight checklist and data inventory |
| 2 | Implement manifests, grouped splits, CT load/resample, and QC tests | No group leakage; 3D image/mask overlays pass review |
| 3 | Implement DRR + mask projection and view sampler | Golden-volume projection test; view metadata reproducible |
| 4 | Extract STCray/PIDray instances; normalize crops; duplicate and distribution audit | Frozen v1 train/val/test manifests |
| 5 | Implement/port CycleGAN and CUT; tiny-set overfit and smoke tests | Both models overfit a tiny set and resume deterministically |
| 6 | One-seed STCray pilots; remove shortcut cues; set training budget | Stable losses and reviewed validation grids |
| 7 | One-seed PIDray pilots; freeze baseline hyperparameters and evaluation code | Test set remains unopened; experiment protocol frozen |
| 8 | Run final CycleGAN/CUT seed matrix; compute validation metrics | 12 primary runs complete or failure reasons recorded |
| 9 | Run A0/A1/A2 ablation; promote/freeze SP-CUT | Ablation table and chosen checkpoint rule |
| 10 | Frozen generator test inference; FID/KID, Lab/HSV, structure, qualitative grids | Appearance results table with uncertainty |
| 11 | Validate compositor; generate annotated baggage scenes; QC transformed masks/boxes | Fixed synthetic datasets and checksums |
| 12 | Train detector real-only and supplemented conditions | All detector seeds logged under equal protocol |
| 13 | Real-test detector evaluation, bootstrap analysis, failure analysis | Final detector table and class/difficulty breakdown |
| 14 | Report, code cleanup, environment rebuild test, checkpoint/deliverable packaging | Reproduction run passes; final artifact index complete |

## Milestone gates

### G0 — Data feasibility, end of week 1

Proceed only if the lab has permission to use the data, reliable CT object IDs, interpretable volume intensities, and usable masks. If masks are unavailable, revise scope and schedule before model work.

### G1 — Projection validity, end of week 3

At least one projection per CT object must pass orientation, support-mask, and attenuation-histogram review. Failed geometry invalidates all downstream work.

### G2 — Domain validity, end of week 4

The discriminator must not be able to classify domains using only padding/background. Crop and mask distributions must be documented.

### G3 — Model stability, end of week 7

Both baselines produce diverse, structurally recognizable outputs in both target domains. Freeze the test protocol and main hyperparameters.

### G4 — Synthesis validity, end of week 11

Composed scenes have valid mask-derived annotations and do not use test baggage backgrounds.

### G5 — Reproducibility, end of week 14

A clean environment can reproduce projection, one inference batch, metrics, and detector evaluation from documented commands.

## Compute and storage estimate

Budget after week-6 timing measurements, not from guesswork. Initial reservation:

- Generator pilots/finals/ablations: approximately 250–500 GPU-hours total.
- Detector runs: approximately 100–250 GPU-hours total.
- Headroom for failed runs and analysis: 25%.
- Working storage: 0.5–2 TB depending on CT size, view count, floating projections, generated scenes, and checkpoints.

Use the measured steps/second and bytes/sample from a 1,000-step pilot to replace these ranges. Keep floating projections once; derived previews can be regenerated.

## 12-week compressed option

Combine weeks 2–3, combine weeks 6–7, run final baselines in parallel where hardware permits, and combine report work with detector training. Keep three seeds for final detector claims; reduce broad hyperparameter searches and the optional third model first. Do not compress by leaking test information, dropping the second target domain, or comparing detectors under unequal training protocols.

## Critical path

```text
data permission -> mask/metadata audit -> projections -> frozen manifests
-> stable baselines -> frozen generator evaluation -> composition
-> detector training -> real-test evaluation -> report/reproduction
```

Data approval and masks are schedule risks, not administrative footnotes. Start them immediately.

