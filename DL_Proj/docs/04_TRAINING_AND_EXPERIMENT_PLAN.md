# Training and Experiment Plan

## 1. Experimental principles

- Identical CT source manifests for both target domains and both methods.
- Identical real target manifests within a domain.
- Validation selects checkpoints/hyperparameters; test data is evaluated once after freezing.
- Compare methods at the same resolution, batch sampling policy, augmentation policy, and approximate update budget.
- Log all seeds and report all completed declared runs, including failures.

## 2. Baseline training configuration

Initial values follow the reference CycleGAN/CUT protocols and are starting points, not unchangeable claims.

| Parameter | CycleGAN | CUT/SP-CUT |
|---|---:|---:|
| Resolution | 256 | 256 |
| Generator | ResNet-9 | ResNet-9 |
| Discriminator | 70×70 PatchGAN | 70×70 PatchGAN |
| Optimizer | Adam | Adam |
| Learning rate | 2e-4 | 2e-4 |
| Adam betas | 0.5, 0.999 | 0.5, 0.999 |
| Schedule | 100 epochs constant + 100 linear decay | match update budget; validate reference schedule |
| Batch size | 1 reference; test 4 if stable | 1 reference; test 4 if stable |
| AMP | off for reference pilot, then on if numerically equivalent | same |
| Checkpoint criterion | validation composite score | validation composite score |

The final config must record dataset size and optimizer steps because “epochs” are not comparable when domains differ in size.

## 3. Augmentation policy

Allowed for both domains: modest crop/resize jitter and horizontal flip only when physically/category appropriate. Avoid arbitrary hue, saturation, and gamma augmentation on target images because these change the property being learned. Avoid geometric operations that make textural artifacts or invalid threat geometry. Record transform parameters.

## 4. Model-selection score

Use a constrained validation rule rather than optimizing FID alone:

1. Reject checkpoints whose structure error exceeds the predeclared tolerance.
2. Among remaining checkpoints, rank by validation KID.
3. Break near-ties with Lab distribution distance and blind visual audit.

This prevents a highly realistic but structurally altered output from winning.

## 5. Primary generation matrix

| ID | Target | Method | Seeds | Purpose |
|---|---|---|---:|---|
| G1 | STCray | CycleGAN | 3 | Required baseline |
| G2 | STCray | CUT | 3 | Required comparison |
| G3 | PIDray | CycleGAN | 3 | Required baseline |
| G4 | PIDray | CUT | 3 | Required comparison |

Run SP-CUT after the four one-seed smoke/pilot runs are stable. If compute allows, promote it to three seeds on both target domains.

## 6. Required ablation

Use a controlled CUT loss ablation on both target domains:

| Variant | GAN | PatchNCE | Structure loss |
|---|---:|---:|---:|
| A0 | yes | no | no |
| A1 (CUT) | yes | yes | no |
| A2 (SP-CUT) | yes | yes | yes |

A0 directly measures the contribution of contrastive consistency. A1→A2 measures the proposed structure term. Keep generator, discriminator, optimizer steps, data, and seeds fixed. If resources are constrained, run A0/A2 with three seeds on STCray and one confirmatory seed on PIDray, clearly labeling the latter exploratory; the stronger plan is three seeds on both.

## 7. Detector utility experiment

Choose one detector architecture before generator test evaluation and do not tune it per condition. Recommended default: an MMDetection implementation of Faster R-CNN R50-FPN or RTMDet-s, selected based on lab compatibility and license review.

For each real domain:

- `D0`: official real training data only.
- `D1`: same real data + composed samples from CycleGAN.
- `D2`: same real data + composed samples from CUT.
- `D3`: same real data + composed samples from SP-CUT, if promoted.

The assignment minimally asks for real-only versus supplemented. Keeping separate supplemented conditions attributes utility to the generator. Use the same benign backgrounds, placements, compositor, detector seed set, initialization, total optimizer-step policy, and evaluation code.

### Synthetic ratio

Choose the synthetic:real sampling ratio from `{0.25, 0.5, 1.0}` using validation only. Then freeze it for final runs. Keep real examples equally sampled across conditions. If total optimizer steps are fixed, report both examples seen and unique images seen.

### Annotations

Transform projected masks through scale/rotation/placement, then derive boxes from the transformed mask. Remove instances below a minimum visible-area threshold after occlusion and record the rule. Never use the pre-transform box.

## 8. Experiment tracking

Every run stores:

```text
run_id, git_commit, dirty_diff_hash, config, seed, manifest_hash,
environment_lock_hash, GPU, start/end time, optimizer steps,
best checkpoint hash, validation metrics, test-evaluation status
```

Checkpoint files, generated samples, and metrics tables use stable run IDs. A results registry prevents accidentally evaluating a development checkpoint on test data.

## 9. Early stopping and failure rules

Stop a pilot when any of the following persists across two validation intervals:

- generator/discriminator loss diverges or produces NaNs;
- outputs collapse to one hue/texture;
- mask-edge geometry is systematically displaced;
- discriminator trivially separates images by padding/background;
- source identity is lost despite acceptable distribution metrics.

Diagnose and document the cause before changing multiple hyperparameters. Change one major factor per pilot.

