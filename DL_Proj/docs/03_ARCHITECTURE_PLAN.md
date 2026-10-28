# Architecture Plan

## 1. End-to-end system

```text
CT volume + 3D mask
        |
        v
Grouped split -> DRR projector -> grayscale crop + 2D mask
                                      |
                                      v
                         CycleGAN / CUT / SP-CUT
                                      |
                                      v
                         RGB threat crop + alpha mask
                                      |
                 +--------------------+------------------+
                 |                                       |
                 v                                       v
       appearance/structure metrics          validated scene compositor
                                                         |
                                                         v
                                             annotated baggage scenes
                                                         |
                                                         v
                                               fixed detector study
```

Models are trained twice: once with STCray as target domain and once with PIDray. Checkpoints are never mixed across scanner domains in the primary experiment.

## 2. Shared input/output contract

- Input: one grayscale projection replicated to three channels for compatibility with reference implementations, normalized to `[-1, 1]`.
- Output: three-channel RGB pseudo-colored crop in `[-1, 1]`.
- Mask: retained for sampling, losses, evaluation, and compositing; it is not a required generator input in the baseline.
- Spatial standard: 256×256 square-padded object crops in the primary runs.
- Background: neutral and consistent across both domains to prevent background shortcuts.

Replicating grayscale to RGB preserves the required grayscale information while allowing faithful use of pretrained/reference network structures. A native one-channel stem can be tested later but is not part of the main comparison.

## 3. Model A — CycleGAN baseline

### Components

- `G_XY`: 9-block ResNet generator, CT projection → target pseudo-color.
- `G_YX`: 9-block ResNet generator, target pseudo-color → grayscale-like CT domain.
- `D_X`, `D_Y`: 70×70 PatchGAN discriminators.
- Instance normalization and reflection padding, following the reference architecture.

### Objective

```text
L = L_GAN(X->Y) + L_GAN(Y->X)
  + lambda_cyc [|G_YX(G_XY(x))-x|1 + |G_XY(G_YX(y))-y|1]
  + lambda_id L_identity
```

Start with `lambda_cyc=10` and `lambda_id=0.5 * lambda_cyc`, then tune only on validation evidence. Because the target is colored and the source is grayscale, inspect whether target-side identity loss over-constrains hue; predeclare any change.

### Strengths and limitations

Cycle consistency strongly constrains geometry, but the inverse generator doubles model/compute cost and can hide information in translated images. It is a solid historical baseline, not presumed to be the winner.

## 4. Model B — CUT baseline

### Components

- One ResNet generator `G_XY`.
- One 70×70 PatchGAN discriminator `D_Y`.
- Multilayer patch feature sampler and two-layer MLP heads.
- PatchNCE correspondence between source features and generated-image features.

### Objective

```text
L = L_GAN(X->Y) + lambda_NCE L_PatchNCE(X, G_XY(X))
                    + lambda_NCE_Y L_PatchNCE(Y, G_XY(Y))
```

Start from the official CUT configuration: five encoder layers for NCE features, 256 sampled patches per layer, temperature 0.07, `lambda_NCE=1`. Validate target-identity NCE rather than assuming it is always beneficial.

### Strengths and limitations

CUT is one-directional and more compute-efficient than CycleGAN. Patch correspondence is well aligned with preserving local threat shape, but adversarial training may still invent or erase fine edges.

## 5. Proposed extension — SP-CUT

SP-CUT adds a mask-aware structure-preservation term to CUT:

```text
Y_hat = G(x)
L_struct = |M * (Sobel(L(Y_hat)) - Sobel(x))|1
         + beta |M * (L(Y_hat) - x)|1_low-frequency
L_total = L_CUT + lambda_struct L_struct
```

`L(.)` converts RGB to luminance. The low-frequency term is computed after Gaussian blur so color can change without forcing exact target pixels. Apply losses primarily inside the object support and use a narrow boundary band for edge preservation.

Tune `lambda_struct` on a small declared grid such as `{0, 1, 5, 10}` using validation KID plus a structure constraint. The `0` condition is the ablation control.

Do not add the projected mask as a generator channel in the primary extension: doing so changes the deployment input contract. A mask-input variant is optional only if masks will always be available at inference.

## 6. Sanity baseline

Add a non-learned intensity-to-palette mapping estimated from target Lab color clusters. It is not one of the required deep models. It verifies that a complex model beats a simple monotonic color lookup and helps reveal when FID is being driven mostly by global hue.

## 7. Scene composition and detector boundary

Colorization and composition are separate modules. The compositor receives:

```text
generated RGB threat, projected alpha mask, benign real baggage image,
placement transform, occlusion rule, target annotation
```

Compare at least a simple alpha/attenuation compositor and the validated existing RWSC fusion path on validation data before selecting one. Freeze that choice for all generator comparisons. A different compositor per colorizer would confound detector results.

## 8. Code module boundaries

```text
src/
  data/          # manifests, dataset adapters, crops, splits
  projection/    # CT loaders, geometry, DRR and mask projection
  models/        # cyclegan, cut, sp_cut, shared networks/losses
  training/      # trainers, checkpoints, logging
  composition/   # threat placement and fusion adapter
  detection/     # fixed detector train/eval adapters
  evaluation/    # FID/KID, color, structure, bootstrap, grids
configs/
  data/ model/ experiment/ detector/
scripts/         # thin command-line entry points only
tests/           # unit, integration, and leakage tests
```

Data code must not import model code. Evaluation loads immutable manifests and checkpoints rather than rediscovering files from directories.

