# Proposal Analysis

**Planning date:** 2026-08-31  
**Recommended duration:** 14 weeks  
**Status:** feasible, conditional on data access and metadata verification

## 1. Research question

Can an unpaired image-translation model learn scanner-specific pseudo-color appearance from real X-ray threat instances while preserving the geometry of grayscale CT-derived projections, and do the resulting samples improve prohibited-item detection on untouched real test images?

The project has two linked hypotheses:

- **H1 — appearance:** structure-preserving unpaired translation can make CT projections closer to a real scanner domain in texture and color than raw grayscale or a simple palette baseline.
- **H2 — utility:** supplementing real detector training data with these synthetic threats improves real-test AP/mAP without materially reducing precision or recall.

H2 is the stronger practical test. A visually plausible generator is not sufficient if it adds no detector value.

## 2. What is scientifically sound

- The source and target data are naturally unpaired, making CycleGAN and CUT defensible baselines.
- Splitting by CT object before generating views correctly prevents near-duplicate 3D-object leakage.
- Training one translation model per scanner/dataset domain acknowledges that pseudo-color varies by scanner.
- FID/KID, color-distribution analysis, qualitative inspection, and downstream detection measure complementary properties.
- Retaining masks enables structural diagnostics and later synthesis into baggage backgrounds.

## 3. Important corrections and clarifications

### Pseudo-color is not ground-truth color recovery

A grayscale projection collapses material attenuation and thickness into a line integral. Operational dual-energy scanners use energy-dependent measurements and proprietary mapping to color. Multiple material/thickness combinations can therefore produce similar grayscale intensity but different pseudo-color. The correct claim is **plausible target-domain appearance synthesis**, not recovery of the physically correct material color.

### Threat-only colorization is not yet detector augmentation

The generator produces an isolated pseudo-colored threat. A detector trains on full baggage scenes. A separate compositing/fusion stage is required to place generated threats into benign baggage images, propagate masks into boxes/segmentations, and model occlusion. Existing `RWSC` code may be evaluated for reuse, but must be validated independently; it is not part of the two colorization baselines.

### The two domains require four primary training conditions

“Two methods independently on STCray and PIDray” means at least:

| Source | Target | Model |
|---|---|---|
| Same CT train projections | STCray train instances | CycleGAN |
| Same CT train projections | STCray train instances | CUT |
| Same CT train projections | PIDray train instances | CycleGAN |
| Same CT train projections | PIDray train instances | CUT |

Run three seeds for final claims where compute permits. Development runs may use one seed, but should not become the final table.

### Dataset facts must be frozen from the actual release

The proposal has truncated citations and inconsistent public descriptions of PIDray class counts. The dataset archive, annotation schema, official split, license/terms, and usable instance counts must be recorded from the exact downloaded release. Do not design experiments around counts copied from a paper abstract.

### Pixel metrics need precise wording

PSNR/SSIM against arbitrary unpaired real images are invalid. Source-to-output structural comparisons are valid diagnostics if computed on luminance, edges, or masks, because they test geometry preservation rather than target-image correspondence.

## 4. Recommended scope

### Must deliver

- Reproducible CT projection and mask-projection pipeline.
- Object-level leakage-safe manifests.
- Real-instance extraction for both target domains.
- CycleGAN and CUT baselines, each trained separately on both targets.
- One meaningful loss ablation.
- FID/KID, Lab/HSV distributions, structure diagnostics, and blind qualitative grids.
- Fixed detector comparison: real-only versus real + synthetic, on official real test sets.
- Configs, logs, checkpoints, environment lock, and technical report.

### Recommended research contribution

Use **SP-CUT**, a CUT variant with mask-aware luminance-gradient preservation. CUT supplies target-domain realism and patch correspondence; the added loss discourages shape or edge hallucination. The mask is training/evaluation metadata, not required as a second inference input if projections are standardized as centered object crops.

### Explicitly out of scope for the first complete study

- Diffusion as a third full baseline.
- A production web service.
- Joint training across scanner domains.
- Claiming exact physical material recovery.
- Optimizing a detector and generator jointly.
- Rebuilding RWSC-Fusion unless a controlled reuse test shows it is needed.

## 5. Success criteria

The project is complete when all required deliverables are reproducible and the results are reported honestly, even if synthetic data does not improve detection.

Suggested decision thresholds, to be frozen after the validation-only pilot:

- Generated images do not exhibit category collapse or systematic hue swapping in blind review.
- Source/output luminance-edge preservation is no worse than the predeclared tolerance.
- CUT or SP-CUT improves KID and color-distribution distance over CycleGAN or the palette sanity baseline on at least one domain.
- Detector supplementation reports mean and spread over three seeds and does not use real test data for model or ratio selection.
- Any claimed detector gain has a confidence interval or paired bootstrap analysis and is not based on one favorable seed.

No positive-result threshold should be treated as a graduation condition; a well-controlled negative finding is valid.

## 6. Deliverable acceptance

| Deliverable | Acceptance evidence |
|---|---|
| Data pipeline | Checksummed manifests, visual projection audit, group-disjoint split test |
| Two methods | Four target/method checkpoints plus configs and logs |
| Ablation | Same data, schedule, seed set, and evaluation protocol |
| Appearance evaluation | Fixed sample count, identical preprocessing, bootstrap uncertainty |
| Detection evaluation | Same detector initialization policy, steps, and real test split |
| Report | Methods, limitations, failures, compute, and exact release identifiers |
| Reproducibility | One documented command per stage and locked environment |

