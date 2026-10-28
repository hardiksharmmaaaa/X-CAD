# Preflight Checklist

Complete and sign off this checklist before implementation. Record evidence paths rather than only checking boxes.

## A. Research scope

- [ ] Final deadline and available researcher hours are recorded.
- [ ] Primary claim is “plausible target-domain pseudo-color synthesis,” not material truth recovery.
- [ ] CycleGAN and CUT are accepted as required baselines.
- [ ] STCray and PIDray will be separate target-domain experiments.
- [ ] SP-CUT and its loss ablation are approved as the proposed contribution.
- [ ] Detector architecture and scene-composition requirement are agreed.

## B. Data access and governance

- [ ] CT data-use permission and storage location are documented.
- [ ] STCray archive, terms, release ID, and checksum are documented.
- [ ] PIDray archive, terms, release ID, and checksum are documented.
- [ ] Public/internal release constraints for images and checkpoints are documented.
- [ ] No credentials, restricted URLs, or datasets will enter Git.

## C. CT feasibility

- [ ] Volume formats and voxel spacing/orientation are readable.
- [ ] Intensity meaning (HU, attenuation, or arbitrary) is known.
- [ ] Physical `object_id` and class exist for every volume.
- [ ] 3D threat masks exist and align with volumes.
- [ ] At least two physical objects per critical class exist; sparse-class handling is declared.
- [ ] Projection geometry choice and physical-claim limitations are approved.

## D. Real-domain feasibility

- [ ] Official train/test splits are available and immutable.
- [ ] Pixel-level instance masks can be decoded for both domains.
- [ ] Scan/bag IDs permit grouped validation where needed.
- [ ] Category mappings and common CT/real classes are reviewed.
- [ ] Duplicate and near-duplicate audit method is selected.
- [ ] RGB/channel order and image bit depth are verified from samples.

## E. Compute and software

- [ ] GPU model/count, CUDA driver, storage, and queue policy are recorded.
- [ ] A projector works on the lab system using an analytic toy volume.
- [ ] Reference-code licenses are compatible with intended release.
- [ ] Tracking system and artifact storage are selected.
- [ ] Python/CUDA dependencies are tested and locked.
- [ ] A 1,000-step benchmark replaces the provisional GPU-hour estimate.

## F. Experimental controls

- [ ] Object-group splitting happens before projections.
- [ ] Validation rules and test-access policy are written.
- [ ] Final seed count is three or a deviation is justified.
- [ ] Source/target sampling and crop policy are shared across methods.
- [ ] Generator checkpoint selection rule is frozen before test inference.
- [ ] Compositor, benign backgrounds, placement policy, and synthetic ratio are validation-frozen.
- [ ] Detector steps, initialization, augmentation, and threshold policy are equalized.
- [ ] Bootstrap/statistical reporting plan is approved.

## G. Go/no-go record

```text
Decision: GO / CONDITIONAL GO / NO-GO
Date:
Researcher:
Supervisor:
Blocking items:
Approved deviations from plan:
Evidence/index location:
```

