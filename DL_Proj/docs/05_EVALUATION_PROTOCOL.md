# Evaluation Protocol

## 1. Evaluation questions

1. Does the output resemble the target scanner domain?
2. Does color/material appearance match target distributions?
3. Does the output preserve source threat structure?
4. Is diversity retained across objects, views, and classes?
5. Do composed samples improve detection on untouched real scans?

No single metric answers all five.

## 2. Fixed evaluation sets

- Generate one output per held-out CT test projection using frozen checkpoints.
- Use the same generated source images for every method comparison.
- Compare with the real target test instance set, or a fixed stratified subset if compute requires it.
- Match sample counts for FID/KID; repeat subsampling and report uncertainty when the real and generated counts differ.
- Report each target domain independently. Do not pool STCray and PIDray scores.

## 3. Appearance realism

### FID and KID

Compute FID and KID with one fixed implementation, resize/quantization policy, feature extractor, and sample count. Prefer `clean-fid` for implementation consistency. Report KID mean and standard error across subsets; report bootstrap intervals for FID.

Because ImageNet Inception features may not reflect X-ray semantics and finite-sample FID is biased, add a domain-feature distance using embeddings from a detector trained only on real training data. Label this separately (for example, `FDD-Xray`) and do not call it standard FID.

### Precision and recall for generative distributions

If time permits, compute feature-space density/coverage or generative precision/recall to distinguish high-quality mode collapse from broad but poor samples.

## 4. Color-distribution evaluation

Compute color only inside the threat mask and report:

- Lab: per-channel histograms, mean/covariance, sliced Wasserstein or histogram Earth Mover distance;
- HSV: circular hue distance, saturation and value histograms;
- joint `a*–b*` density plots;
- target versus generated dominant-color cluster proportions;
- macro class-conditional distances and the all-instance micro distance.

Exclude near-gray/low-saturation pixels from hue-only comparisons or treat hue as undefined there. Preserve circular hue geometry; a linear distance between hue 0 and hue 1 is wrong.

## 5. Structure preservation

These compare each generated output to its own grayscale source, not to an arbitrary real image:

- luminance gradient correlation inside the mask;
- edge F1/chamfer distance on a narrow mask-boundary band;
- multiscale SSIM on normalized luminance as a diagnostic only;
- mask-support preservation if an independent segmenter can recover the object;
- feature correspondence using a frozen, real-trained threat encoder.

Report metrics by view, category, projected area, and attenuation range to identify failure conditions.

## 6. Qualitative evaluation

Create deterministic grids containing source projection, mask overlay, CycleGAN, CUT, SP-CUT, palette baseline, and randomly sampled real target instances. Use the same order and no cherry-picking; include best, median, and worst cases by validation-independent structure metrics.

Run a small blind rating study if lab members are available:

- randomized, anonymized method labels;
- 5-point realism and structure-preservation ratings;
- at least two domain-informed raters plus one non-expert where feasible;
- report inter-rater agreement and confidence intervals;
- disclose that “realism” is visual plausibility, not material correctness.

## 7. Detector evaluation

Evaluate on official untouched real test images using the dataset’s standard IoU and category protocol. Report:

- COCO-style `AP`, `AP50`, `AP75`, and mAP if compatible with annotations;
- per-class AP and macro AP;
- precision, recall, and F1 at a threshold chosen on validation data;
- performance by occlusion/difficulty level where annotations support it;
- false positives per image and confusion matrix;
- three-seed mean, standard deviation, and all individual values.

Use paired bootstrap resampling over test images for `D1-D0`, `D2-D0`, and `D3-D0` differences. A gain is a claim only when its uncertainty and seed behavior are reported.

## 8. Leakage and fairness checks

- Hash-based and perceptual duplicate scan across train/validation/test.
- No CT physical object across projection splits.
- No test backgrounds used for synthesis or detector training.
- No target test images used to fit color palettes, feature normalization, or FID reference choices.
- Same number of source projections and same evaluation preprocessing per generator.
- Same detector search space and stopping rule per augmentation condition.

## 9. Results table skeleton

### Generation

| Target | Method | FID ↓ | KID ×100 ↓ | Lab SWD ↓ | Hue dist. ↓ | Edge corr. ↑ |
|---|---|---:|---:|---:|---:|---:|
| STCray | CycleGAN | | | | | |
| STCray | CUT | | | | | |
| STCray | SP-CUT | | | | | |
| PIDray | CycleGAN | | | | | |
| PIDray | CUT | | | | | |
| PIDray | SP-CUT | | | | | |

### Detector utility

| Test domain | Training condition | mAP | AP50 | Precision | Recall | ΔmAP vs real-only |
|---|---|---:|---:|---:|---:|---:|
| STCray | Real only | | | | | — |
| STCray | Real + synthetic | | | | | |
| PIDray | Real only | | | | | — |
| PIDray | Real + synthetic | | | | | |

