# Project 4 — Pseudo-Colorization of CT-Derived Projections

**Synthetic X-ray generation via unpaired image-to-image translation, with a downstream detector study.**

## 1. Problem & approach

The assignment asks for a CT-slice colourizer that learns an *unpaired* mapping to a real pseudo-colour X-ray domain, and to measure whether the synthetic imagery helps downstream object detection (the **H1/H2** hypotheses). The pipeline is five stages:

1. **Source domain** — 3-D CT volumes are projected to grayscale line-integral views (24 azimuthal angles), foreground-masked and square-padded to a canonical crop.
2. **Target domain** — real pseudo-colour scanner X-ray instances are isolated with their provided masks and standardised to the same crop size.
3. **Translation** — three unpaired models: **CycleGAN** (cycle + identity consistency), **CUT** (PatchNCE contrastive) and **SP-CUT** (CUT + gradient-structure loss). ResNet-9 generator, PatchGAN discriminator.
4. **Composition** — generated threats are pasted onto procedural benign backgrounds with geometrically consistent boxes.
5. **Evaluation** — appearance (FID/KID, Lab/HSV distances, gradient/SSIM structure) and a Faster R-CNN D0-vs-D1 detector study.

### Data

| domain | split | images |
|---|---|---|
| source | test | 48 |
| source | train | 240 |
| source | val | 48 |
| target | test | 15 |
| target | train | 74 |
| target | val | 16 |

> **Dataset deviation (documented):** STCray/PIDray are not present in this repository, so the pipeline runs on clearly-documented local substitute domains (CT-derived projections as source; local pseudo-colour X-rays as target). Swap-in slots are kept in the config.

## 2. Appearance quality

| metric | value | note |
|---|---|---|
| FID | 278.700 | generated vs real target |
| KID | 0.15966 | |
| L/a/b mean Δ | 1.388 | colour fidelity |
| L/a/b std Δ | 2.674 | colour spread |
| gradient corr. | 0.1925 | structure preservation |
| SSIM | 0.0419 | structure preservation |

## 3. Downstream detector study (H2)

D0 is trained on **real** images only; D1 adds **synthetic** composed threats at the configured ratio. Both are evaluated on the untouched real test split.

| condition | AP50 | AP75 | mAP | precision | recall | n_train_syn |
|---|---|---|---|---|---|---|
| D_000 | 1.0000 | 1.0000 | 1.0000 | 0.8333 | 1.0000 | 0 |
| D_050 | 1.0000 | 1.0000 | 1.0000 | 0.9375 | 1.0000 | 37 |

> **Caveat — AP saturates.** AP50/AP75/mAP are `1.0` for both conditions: the real test split is very small (order 10^1 images) with one foreground class, so recall is already perfect and AP cannot discriminate. Read **precision** (D0 vs D1) as the only signal here, and treat the detector study as inconclusive rather than a win for synthetic augmentation.

## 4. Model comparison (H1 / ablation)

| condition | FID | KID | grad-corr | SSIM | AP50 (real) | AP50 (+synth) |
|---|---|---|---|---|---|---|
| cut | 278.700 | 0.15966 | 0.1925 | 0.0419 | 1.0000 | 1.0000 |
| sp_cut | 273.590 | 0.19534 | 0.4018 | 0.0417 | 1.0000 | 1.0000 |
| cyclegan | 289.777 | 0.21093 | 0.5652 | -0.0122 | 1.0000 | 1.0000 |

> Absolute FID/KID rest on a small real test split; read the **ranking** across conditions as the signal rather than the absolute value.

**Findings.** 
Across conditions, lowest FID: **sp_cut**; lowest KID: **cut**; best structure (gradient correlation): **cyclegan**.

SP-CUT's gradient-structure loss preserves structure better than plain CUT (0.402 vs 0.192 gradient correlation), which is the intended effect of the ablation. CycleGAN tends to trade colour fidelity for edge alignment.

## 5. Figures

![composed_scenes](docs/figures/composed_scenes.png)

![metrics_comparison](docs/figures/metrics_comparison.png)

![model_comparison](docs/figures/model_comparison.png)

![source_vs_generated](docs/figures/source_vs_generated.png)

## 6. Reproducing

```bash
python scripts/run_all.py --config configs/smoke.yaml   # fast end-to-end check
python scripts/run_all.py                               # full run
python scripts/run_comparison.py --reuse cut=work       # model cohort
python scripts/11_make_report.py                        # regenerate this report
```
