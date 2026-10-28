# Risks and Background Checks

## 1. Risk register

| Risk | Likelihood | Impact | Early check | Mitigation |
|---|---|---|---|---|
| STCray data/masks unavailable under usable terms | Medium | Critical | Week-1 archive/terms audit | Contact authors immediately; do not fabricate masks |
| CT object IDs or masks missing | Medium | Critical | Inspect metadata and segmentation inventory | Recover acquisition IDs; budget segmentation; revise schedule |
| CT intensity is not calibrated attenuation | High | High | Header + phantom/histogram audit | Use normalized DRRs and narrow physical claims |
| Pseudo-color is underdetermined from grayscale | Certain | High | State task formulation before training | Learn plausible domain styles; preserve structure; avoid material-truth claims |
| Domain classifier exploits padding/background | High | High | Background-only discriminator test | Match crop/mask/padding distributions |
| Same physical object leaks across views/splits | Medium | Critical | Manifest group-overlap assertion | Split by object before view generation |
| Real near-duplicates cross splits | Medium | High | Exact/perceptual duplicate search | Respect official split; report and group duplicates where allowed |
| GAN collapse or hue permutation | Medium | High | Fixed grids and class-color histograms | PatchNCE/structure constraints, checkpoint rule, multiple seeds |
| FID favors wrong semantics | High | High | Compare FID with color/structure/domain features | Multi-metric evaluation and blind audit |
| Synthetic detector gain is due to more steps | High | High | Training-budget review | Equalize/log steps and real-example exposure |
| Composition artifacts drive detector learning | High | High | Synthetic-only saliency/error review | Freeze validated compositor; randomize placement; artifact ablation |
| Insufficient GPU/storage | Medium | Medium | 1,000-step and 1,000-sample benchmark | 256px primary runs, cache policy, reserve hardware |
| Reference code license conflicts with release | Medium | High | License audit before copying | Reimplement from paper or use compatible dependency |

## 2. Dataset background findings

- The official STING-BEE project describes STCray as 46,642 image-caption pairs with boxes and pixel-level labels across a broad threat taxonomy. Access, mask format, and terms still need verification from the actual archive.
- Public PIDray sources differ in how they describe category counts and publication metadata. Freeze the exact archive/version used and derive statistics from its annotations.
- PIDray’s official repository provides established real-scene train/test organization. Preserve the official test partitions; derive validation from training only.
- Both target sets contain baggage context, while the translation task needs isolated threat instances. Pixel masks are therefore a core dependency, not an optional visualization extra.

## 3. Method background findings

- CycleGAN learns forward and inverse mappings with adversarial and cycle-consistency losses. It is a strong baseline for unpaired translation but costs two generators/discriminators.
- CUT replaces the inverse cycle with patchwise contrastive correspondence and a one-way generator, making it well matched to a color/texture transformation where object geometry should remain.
- RWSC-Fusion solves a related but different stage: inserting a prohibited item into a baggage scan with region-wise style control. It is a candidate compositor after colorization, not a replacement for the required two unpaired colorizers.
- A diffusion baseline would increase compute and evaluation complexity substantially. Add it only after the required study is complete.

## 4. Validity threats

### Internal validity

- Unequal preprocessing or image counts can masquerade as method effects.
- Different compositors or background sets can confound detector comparisons.
- Selecting on test FID or detector AP invalidates final claims.
- One seed is insufficient for adversarial and detector training claims.

### Construct validity

- FID/KID measure feature-distribution similarity, not physical correctness.
- Hue histograms can look correct after mode collapse.
- Source/output SSIM can reward grayscale copying rather than target realism.
- Detector gain can reflect artifact shortcuts instead of useful threat variation.

### External validity

- A model trained for one scanner’s pseudo-color may not transfer to another scanner.
- CT items may not span target materials, manufacturing, or wear.
- Isolated crops do not reproduce clutter, overlap, beam hardening, or full-bag attenuation.
- Results on STCray/PIDray should not be generalized to operational scanners without external validation.

## 5. Ethics, security, and governance

- Follow dataset terms and institutional security policy; baggage-threat data may require controlled storage.
- Do not publish restricted CT volumes, real scans, or identifiable metadata.
- Document intended defensive research use and prohibit operational claims unsupported by testing.
- Analyze per-category performance and false negatives; aggregate mAP can hide severe weaknesses.
- Store credentials and dataset URLs/tokens outside Git.

## 6. Decisions that require lab confirmation

1. Exact CT scanner, format, calibration, physical-object IDs, and class inventory.
2. STCray and PIDray access terms and pixel-mask availability.
3. Whether detector augmentation expects isolated scenes or full baggage composites.
4. Available GPU model/count and project deadline.
5. Required detector family and institutional software-license restrictions.
6. Whether the final code/checkpoints will be public, internal, or restricted.
7. Whether human qualitative review has ethics/consent requirements at the institution.

