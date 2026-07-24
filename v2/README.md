# X-CLAD v2 — Synthetic X-ray Threat Insertion Pipeline

**Version:** 2.0
**Purpose:** State-of-the-art synthetic data generation for airport security X-ray baggage screening, supporting threat insertion (knife, bomb, tools, etc.) via diffusion inpainting with physics-grounded style matching, cross-attention annotation refinement, and background occlusion modeling.

---

## 1. What Changed from v1

| Aspect | v1 (SDXL-only) | v2 (Multi-backend + SOTA) |
|---|---|---|
| Backbone model | SDXL Inpainting only | **FLUX.1 Fill**, **SD 3.5 Large Inpainting**, SDXL (fallback) |
| Architecture | Simple inpainting + composite | **Xsyn-style** pipeline with CAR + BOM |
| Annotation | Manual bbox only | **Cross-Attention Refinement (CAR)** — auto-refines bbox via attention maps |
| Occlusion | None | **Background Occlusion Modeling (BOM)** — occludes threats in latent space |
| Physics matching | Reinhard color transfer + Laplacian noise | Same + **MIX** physics-grounded HSV/thickness augmentation |
| Fine-tuning | None | **LoRA fine-tuning** module for X-ray domain adaptation |
| Dataset generation | Manual Gradio only | **Batch pipeline** with config, logging, and eval |
| Evaluation | None | **FID**, **LPIPS**, **detection mAP** evaluation suite |
| Config | Hardcoded | **YAML config** for all parameters |

---

## 2. Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    X-CLAD v2 Pipeline                       │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────┐   ┌──────────┐   ┌───────────────────┐      │
│  │  Upload   │   │  Select  │   │  Bbox + Prompt    │      │
│  │  X-ray    │──▶│ Region   │──▶│  (class name)     │      │
│  │  Image    │   │ (bbox)   │   │                   │      │
│  └──────────┘   └──────────┘   └─────────┬─────────┘      │
│                                          │                  │
│                                          ▼                  │
│  ┌──────────────────────────────────────────────────┐      │
│  │  Step 1: Inpainting (FLUX.1 / SD3.5 / SDXL)      │      │
│  │  Generates threat object inside bbox region       │      │
│  └──────────────────────┬───────────────────────────┘      │
│                         │                                   │
│                         ▼                                   │
│  ┌──────────────────────────────────────────────────┐      │
│  │  Step 2: Cross-Attention Refinement (CAR)         │      │
│  │  Extracts cross-attention maps → refines bbox     │      │
│  │  → SAM produces precise mask                      │      │
│  └──────────────────────┬───────────────────────────┘      │
│                         │                                   │
│                         ▼                                   │
│  ┌──────────────────────────────────────────────────┐      │
│  │  Step 3: Background Occlusion Modeling (BOM)      │      │
│  │  Fuses background occluder into foreground latent │      │
│  └──────────────────────┬───────────────────────────┘      │
│                         │                                   │
│                         ▼                                   │
│  ┌──────────────────────────────────────────────────┐      │
│  │  Step 4: Style / Physics Matching                 │      │
│  │  Color transfer + noise estimation from nearby    │      │
│  │  bag region + optional MIX augmentation           │      │
│  └──────────────────────┬───────────────────────────┘      │
│                         │                                   │
│                         ▼                                   │
│  ┌──────────────────────────────────────────────────┐      │
│  │  Step 5: Feathered Composite                      │      │
│  │  Gaussian-blurred mask → smooth blend onto        │      │
│  │  original background (pixel-identical outside)    │      │
│  └──────────────────────┬───────────────────────────┘      │
│                         │                                   │
│                         ▼                                   │
│              ┌─────────────────────┐                        │
│              │  Final Synthetic    │                        │
│              │  X-ray + Refined    │                        │
│              │  Bbox Annotation    │                        │
│              └─────────────────────┘                        │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. Quick Start

### 3.1 Installation

```bash
pip install -r requirements.txt
huggingface-cli login  # required for gated models (FLUX, SD3.5)
```

### 3.2 Interactive Demo (Gradio)

```bash
python gradio_app.py --config config.yaml
```

### 3.3 Batch Dataset Generation

```bash
python scripts/generate_dataset.py \
    --config config.yaml \
    --backgrounds /path/to/bag_images/ \
    --output /path/to/synthetic_dataset/ \
    --num_samples 10000 \
    --threats knife bomb scissors "box cutter" "folding knife"
```

### 3.4 Python API

```python
from v2.pipeline import XRayInpainter

inpainter = XRayInpainter(
    model_id="black-forest-labs/FLUX.1-Fill-dev",
    device="cuda",
    dtype="bfloat16",
)

result = inpainter(
    background=bg_image,
    threat_prompt="knife, metal blade",
    box_coords=[150, 150, 450, 400],
    strength=0.6,
    use_car=True,      # cross-attention refinement
    use_bom=True,       # background occlusion modeling
)
# result.image, result.bbox, result.mask
```

---

## 4. Pipeline Components

### 4.1 `XRayInpainter` — Core Inpainting Backend

Supports multiple backends selected via `model_id`:

| Backend | Model ID | VRAM | Quality |
|---|---|---|---|
| FLUX.1 Fill | `black-forest-labs/FLUX.1-Fill-dev` | ~24 GB | ★★★★★ |
| SD 3.5 Large Inpaint | `stabilityai/stable-diffusion-3.5-large` | ~18 GB | ★★★★☆ |
| SDXL Inpaint (fallback) | `diffusers/stable-diffusion-xl-1.0-inpainting-0.1` | ~12 GB | ★★★☆☆ |

**Key parameters:**

| Parameter | Default | Description |
|---|---|---|
| `strength` | 0.6 | Denoising strength (0.3=subtle, 0.9=full replacement) |
| `guidance_scale` | 7.5 | Prompt adherence (higher = more literal) |
| `num_inference_steps` | 40 | Quality vs speed |
| `use_car` | True | Enable Cross-Attention Refinement |
| `use_bom` | True | Enable Background Occlusion Modeling |

### 4.2 Cross-Attention Refinement (CAR)

Adapted from Xsyn (Sun et al., 2025). Refines the initial bounding box using the diffusion model's own cross-attention maps:

1. Extract cross-attention maps from the UNet/Transformer during denoising
2. Compute class-discriminative attention map via median point sampling
3. Use the refined attention map + SAM to produce a precise pixel mask
4. Return the refined bbox derived from the mask

**Why it matters:** The user-drawn bbox is approximate. CAR produces a tight, accurate annotation automatically — essential for training detection models.

### 4.3 Background Occlusion Modeling (BOM)

Also from Xsyn. Models real-world occlusion by blending background content over the inserted threat in latent space:

1. During denoising, identify a background region that overlaps the threat area
2. Fuse this occluder region with the foreground latent at the end of denoising
3. The result naturally shows the threat partially occluded by other bag contents

**Why it matters:** Threats in real bags are often partially hidden. Training on only clean, unoccluded insertions creates a domain gap.

### 4.4 Style / Physics Matching

Preserved and improved from v1:

1. **Color/contrast matching** — Reinhard-style color transfer per RGB channel
2. **Noise matching** — Laplacian variance estimation from surrounding bag region
3. **MIX augmentation** (optional) — physics-grounded HSV manipulation per material + Beer-Lambert thickness perturbation

### 4.5 Feathered Composite

Same approach as v1 — the final image outside the insertion region is **pixel-identical** to the original upload. Gaussian-blurred alpha mask ensures a smooth seam.

---

## 5. LoRA Fine-Tuning

For best results, fine-tune the base model on real X-ray data:

```bash
python scripts/train_lora.py \
    --base_model black-forest-labs/FLUX.1-Fill-dev \
    --data_dir /path/to/xray_images/ \
    --output_dir ./lora_checkpoints/ \
    --rank 64 \
    --epochs 10 \
    --batch_size 2
```

The LoRA adapts the model to:
- The distinctive pseudo-color mapping of dual-energy X-ray scanners
- The noise/artifact patterns specific to security X-ray equipment
- The material appearance of bag contents (organic orange, inorganic green, metal blue/black)

After training, load the LoRA:

```python
inpainter.load_lora("./lora_checkpoints/pytorch_lora_weights.safetensors")
```

See `config.yaml` for training hyperparameters.

---

## 6. Evaluation

```bash
python scripts/evaluate.py \
    --real_dir /path/to/real_threat_images/ \
    --synthetic_dir /path/to/generated/ \
    --detector_config configs/yolo_config.yaml
```

Metrics computed:

| Metric | What it measures |
|---|---|
| **FID** (Frechet Inception Distance) | Visual fidelity — distribution distance between real and synthetic |
| **LPIPS** (Learned Perceptual Image Patch Similarity) | Perceptual similarity |
| **Detection mAP** | How well a detector trained on synthetic data performs on real data |
| **Annotation IoU** | Quality of CAR-refined bbox vs ground truth |

---

## 7. Dataset Generation Strategy

For building a production-grade training dataset:

1. **Vary placement** — sample bbox positions uniformly across the bag, plus concentrated in high-clutter regions
2. **Vary prompts** — per class, use a prompt template bank (e.g., `"folding knife"`, `"kitchen knife"`, `"box cutter"`)
3. **Vary strength** — mix `strength=0.4-0.8` so the model doesn't learn generation artifacts
4. **Occlusion mix** — 30-50% of samples should use BOM for occlusion realism
5. **Balance classes** — maintain class distribution matching real threat prevalence
6. **Hold-out set** — keep 10-20% real (non-synthetic) threat scans for validation
7. **Log annotations** — save refined bbox + class + metadata for every generated image

See `config.yaml` for the dataset generation configuration.

---

## 8. Configuration Reference

All pipeline parameters are controlled via `config.yaml`. Key sections:

| Section | Purpose |
|---|---|
| `pipeline.model` | Backbone model selection and dtype |
| `pipeline.car` | Cross-Attention Refinement params |
| `pipeline.bom` | Background Occlusion Modeling params |
| `pipeline.style_match` | Color/noise matching params |
| `dataset` | Background image directory, output format |
| `generation` | Batch size, strengths, prompts per class |
| `training` | LoRA fine-tuning hyperparameters |
| `evaluation` | Metrics and detector config |

---

## 9. References

1. **Xsyn** — Sun et al., "Taming Generative Synthetic Data for X-ray Prohibited Item Detection," IEEE TIFS, 2025. [Code](https://github.com/pILLOW-1/Xsyn/)
2. **Meta-TIP** — Ma et al., "Meta-TIP: Unsupervised End-to-End Fusion for Style-Adaptive TIP," IEEE TIP, 2025.
3. **MIX** — Liu et al., "MIX-based Foreground and Background Patch Augmentation for X-ray Detection," WACV, 2026.
4. **FLUX.1 Fill** — Black Forest Labs, 2024. `black-forest-labs/FLUX.1-Fill-dev`
5. **SD 3.5 Large** — Stability AI, 2024. `stabilityai/stable-diffusion-3.5-large`
6. **DEBISim2** — Purdue RVL, "Dual Energy Baggage Image Simulator." [Code](https://github.com/avm-debatr/debisim2)
7. **X-CLAD v1** — This project, original SDXL-based synthetic data module.

---

## 10. Intended Use

This tool is intended for legitimate security research, academic study, and authorized aviation-security model training. Users should handle synthetic threat imagery according to their organization's data-handling policies.
