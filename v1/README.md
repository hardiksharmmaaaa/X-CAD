# X-CLAD — Synthetic Data Generation Module Documentation

**Project:** X-CLAD (X-ray Concealed-item Localization and Detection)
**Module:** Synthetic X-ray Threat Insertion Tool
**Version:** 2.0 (Background-Preserving)
**Purpose:** Generate synthetic airport-security X-ray images for training/evaluating the X-CLAD baggage-screening detection framework, by inserting a described threat object into a real X-ray scan while keeping the rest of the scan pixel-identical to the original.

---

## 0. About X-CLAD

X-CLAD is a research project aimed at developing intelligent frameworks that autonomously detect and recognize concealed threats in baggage X-ray imagery, with a particular focus on robustness under extreme **occlusion, clutter, and concealment** — conditions under which manual screening is slow and error-prone. This documentation covers the **synthetic data generation module** of X-CLAD: the tool used to expand and diversify the training dataset by inserting realistic threat objects into real baggage scans, so downstream detection models see far more concealment/clutter variation than manually curated real-scan datasets alone can provide.

---

## 1. Overview

This tool is a Gradio application that takes a real baggage X-ray image and a text description of a threat object (e.g. "knife", "bomb", "scissors"), then uses SDXL inpainting to generate that object inside a region you draw, and composites it back onto the original image so that only the selected region changes.

It is a generative approximation of **Threat Image Projection (TIP)** — a well-established technique in aviation security where synthetic or stock threat images are digitally inserted into real bag scans to train screening algorithms and human screeners, without needing real prohibited items to be scanned. Within X-CLAD, this module is the primary mechanism for generating labeled concealed-threat training examples at scale.

### 1.1 What changed from v1

| Problem in v1 | Fix in v2 |
|---|---|
| X-ray colormap + noise applied to the **entire** output image | Style-matching applied **only inside the inserted region** |
| Generated image returned directly, never merged with the original | Result is **composited back onto the original background** with a feathered mask |
| Hard rectangular seams | Gaussian-blurred alpha mask for smooth blending |
| Fixed noise/contrast regardless of the source scan | Noise and color statistics are **estimated from the surrounding bag region** and matched |
| Image resized to 1024px width, output resolution not restored | Original resolution is restored after processing |

---

## 2. How It Works (Pipeline)

```
┌─────────────────────┐
│ 1. Upload background │  Real X-ray scan (any resolution)
│    X-ray image        │
└──────────┬───────────┘
           │
           ▼
┌───────────────────────────┐
│ 2. Resize to 1024×1024     │  SDXL requires fixed working resolution
│    (working copy only)      │
└──────────┬─────────────────┘
           │
           ▼
┌───────────────────────────┐
│ 3. Draw box (X1,Y1,X2,Y2)  │  Coordinates scaled into working space
│    → hard binary mask       │
└──────────┬─────────────────┘
           │
           ▼
┌───────────────────────────┐
│ 4. SDXL Inpainting          │  Generates threat object content
│    (prompt + mask + bg)     │  ONLY inside the mask region
└──────────┬─────────────────┘
           │
           ▼
┌───────────────────────────┐
│ 5. Crop threat region        │  Small crop around the box
│    + match color/contrast/   │  (statistics pulled from the
│      noise to surrounding bag│   real scan, not fixed values)
└──────────┬─────────────────┘
           │
           ▼
┌───────────────────────────┐
│ 6. Feathered composite       │  Paste matched region back onto
│    onto ORIGINAL background  │  the untouched original image
└──────────┬─────────────────┘
           │
           ▼
┌───────────────────────────┐
│ 7. Resize to original res.   │  Output matches input dimensions
└──────────┬─────────────────┘
           │
           ▼
     Final synthetic X-ray
   (background unchanged outside
      the inserted threat region)
```

---

## 3. Requirements

```bash
pip install diffusers transformers torch torchvision accelerate gradio opencv-python pillow numpy
```

- **GPU with CUDA** (SDXL inpainting is heavy; CPU is impractically slow)
- ~12–16 GB VRAM recommended for `fp16` at 1024×1024
- Model weights: `diffusers/stable-diffusion-xl-1.0-inpainting-0.1` (downloaded automatically from Hugging Face on first run)

---

## 4. File Structure / Code Sections

| Section | Contents |
|---|---|
| **1. Setup** | Installs dependencies, imports |
| **2. Load Model** | Loads `StableDiffusionXLInpaintPipeline` in fp16 onto GPU |
| **3. Helpers** | `make_feathered_mask`, `match_style_to_background`, `composite_back` |
| **4. Main function** | `generate_synthetic_xray(...)` — the full pipeline |
| **5. Gradio UI** | `test_with_upload(...)` + `gr.Interface` definition |

---

## 5. Function Reference

### `make_feathered_mask(size, box, feather_px=25)`
Creates two masks:
- **hard_mask** — pure black/white rectangle, used to tell SDXL exactly where to inpaint.
- **soft_mask** — the same rectangle blurred with a Gaussian filter, used only for our own compositing step so the seam between original and generated content is smooth rather than a visible hard edge.

**Parameters**
- `size` — (width, height) of the working image
- `box` — `[x1, y1, x2, y2]` region coordinates
- `feather_px` — blur radius in pixels; higher = softer, wider blend zone

---

### `match_style_to_background(threat_crop_rgb, bg_crop_rgb)`
Takes the newly generated threat region and adjusts it so it looks like it came from the *same scanner and bag* as the surrounding image, instead of looking like a separately-generated patch.

**What it does:**
1. **Color/contrast matching** — for each RGB channel, rescales the generated crop's mean and standard deviation to match the corresponding region of the real background (a simple Reinhard-style color transfer).
2. **Noise matching** — estimates the existing noise level in the real scan (via Laplacian variance) and adds a comparable amount of synthetic noise to the generated crop, rather than applying one fixed noise level to every image regardless of source quality.

This replaces the old approach of applying one global colormap (`COLORMAP_BONE`) and fixed noise (`σ=8`) to the *entire* final image regardless of what the original scan actually looked like.

---

### `composite_back(original, generated, box, feather_px=25)`
Performs the actual merge: `Image.composite()` blends `generated` and `original` using the soft/feathered mask as the alpha channel. Anything outside the feather zone around the box is **100% original pixels** — guaranteed pixel-identical to the upload.

---

### `generate_synthetic_xray(background, threat_prompt, box_coords, strength, steps, guidance, feather_px)`
The main entry point. Full sequence:
1. Resize background to working resolution (1024×1024), remembering the original size.
2. Scale the user's box coordinates into working-resolution space.
3. Build the hard mask for SDXL.
4. Run SDXL inpainting with a security-X-ray-styled prompt/negative prompt.
5. Crop a padded region around the box from both the generated result and the working background.
6. Run `match_style_to_background` on that crop.
7. Paste the matched crop back into the full generated image.
8. Composite that onto the **original working background** (not the generated one) using the feathered mask.
9. Resize the final composite back to the original upload's resolution.

**Parameters**

| Name | Type | Default | Effect |
|---|---|---|---|
| `background` | PIL.Image | — | The uploaded real X-ray scan |
| `threat_prompt` | str | `"knife"` | Object to insert; free text, e.g. `"bomb with wires"`, `"scissors"` |
| `box_coords` | list[int] | auto center box | `[x1, y1, x2, y2]` in **original image** pixel coordinates |
| `strength` | float | `0.85` | SDXL denoising strength. Lower = keeps more of the original box content/structure; higher = more fully replaced by the generated object |
| `steps` | int | `40` | Diffusion steps; more = higher quality, slower |
| `guidance` | float | `7.5` | Classifier-free guidance scale; higher = follows prompt more literally, can look less natural past ~9–10 |
| `feather_px` | int | `25` | Blend zone width at the box edges |

---

### `test_with_upload(background, threat_prompt, x1, y1, x2, y2, strength, feather)`
Thin wrapper connecting the Gradio inputs to `generate_synthetic_xray`.

---

## 6. Using the Gradio App

1. **Upload Background X-ray** — a real scan image (any size).
2. **Threat** — free-text description of the object to insert.
3. **X1/Y1/X2/Y2 sliders** — draw the bounding box (in the *original* image's pixel coordinates) where the threat should appear. Keep the box roughly the size and aspect ratio you'd expect that object to occupy.
4. **Inpaint strength** — start around **0.5–0.6** for subtle, structure-preserving edits; use **0.8+** only if the object needs to look completely distinct from whatever was in that spot before.
5. **Feather** — 15–30 px works well for most images; increase for larger boxes, decrease for small/precise objects.
6. Click **Submit**. Output resolution matches your upload.

---

## 7. Tuning Guide

| Symptom | Likely cause | Fix |
|---|---|---|
| Inserted object looks like a "sticker" / obvious paste | Feather too low, or color match not converging | Increase `feather_px`; increase padding in the crop for style matching |
| Background outside the box has changed slightly | Box coordinates scaled incorrectly, or feather zone extends into unwanted areas | Double check box coordinates are in original-image space; reduce `feather_px` |
| Threat object doesn't look like the prompt | `strength` too low, or prompt too vague | Increase `strength` toward 0.8–0.9; add descriptive material/shape terms to the prompt |
| Threat region looks like a different scanner/bag | Style matching under- or over-corrected | Adjust the crop padding (`pad`) around the box so more/less surrounding context is used for the statistics |
| Output blurry or noisy | Too much noise added, or too few steps | Reduce noise scaling factor in `match_style_to_background`; increase `steps` |

---

## 8. Building the X-CLAD Training Dataset

Recommendations for dataset quality when using this module to feed the X-CLAD detection framework:

1. **Vary box placement and size** for the same threat class — real bags don't place items in the same spot or orientation.
2. **Vary prompts** within a class (e.g. "folding knife", "kitchen knife", "box cutter") to increase intra-class diversity.
3. **Balance strength values** across samples — an all-`0.85` dataset will have a different visual signature than mixed strengths, which may bias a downstream classifier toward detecting *generation artifacts* rather than the *threat shape itself*.
4. **Keep a held-out set of real (non-synthetic) threat scans** if available, to validate that a model trained on synthetic insertions generalizes to genuine scans.
5. **Log the ground-truth box** for every generated image — you'll want this for training a detector, not just a classifier.
6. **Deliberately generate occlusion/clutter cases** — since X-CLAD's core research goal is robustness under extreme occlusion and clutter, prioritize insertions where the threat overlaps or is partially hidden behind other bag contents, rather than only clean, unobstructed placements.
7. Consider mixing this generative approach with a **non-generative TIP method** (see Section 10) for scans where physical accuracy matters more than visual diversity.

---

## 9. Known Limitations

- **SDXL doesn't understand X-ray physics.** It generates a plausible *visual style* of an X-ray, not a physically accurate density/material response (dual-energy color coding, edge scatter, actual attenuation). For high-fidelity screening research, this is an approximation, not a substitute for physics-based simulation or real scans.
- **Compositing seams** can still be visible on very high-contrast boundaries even with feathering; tune `feather_px` and crop padding per image.
- **Working resolution is fixed at 1024×1024** internally; very high-resolution uploads are downscaled for generation and upscaled back, which can soften fine detail.
- **Generation cost**: each image requires a full SDXL inpainting pass (GPU, ~seconds per image), which may be slow for generating large datasets — consider batching or a job queue for bulk generation.

---

## 10. Alternative / Complementary Approach: Physics-Based TIP

Real aviation-security TIP systems typically don't use generative models at all. Instead, they:
1. Maintain a library of **pre-scanned threat objects** (real X-ray captures of prohibited items at various angles).
2. Composite them into bag scans using **density-based alpha blending** that approximates the **Beer–Lambert law** (X-ray attenuation), so the combined image reflects how the two objects' materials would actually overlap on a real scanner.
3. Apply scanner-specific noise/color profiles matched to the target detection system.

This approach is more physically accurate but requires a library of real pre-scanned objects and is less flexible for generating novel object variations than a text-prompted generative model. The two approaches can complement each other: use physics-based compositing for high-fidelity baseline data, and this generative pipeline for augmenting visual diversity.

---

## 11. Intended Use

This tool is intended for **legitimate security-research and model-training purposes** as part of the X-CLAD project — e.g. augmenting training data for baggage-screening detection systems in a research, academic, or authorized security-vendor context. It does not provide any information about how to construct actual weapons or explosives; it only performs image generation/compositing to alter the visual content of an X-ray image. Users should handle any generated "threat" imagery according to their organization's data-handling and security policies, since screening-training imagery can itself be sensitive.

---

## 12. Quick Reference — Default Parameter Recipe

```python
generate_synthetic_xray(
    background=bg_image,
    threat_prompt="folding knife, metal blade",
    box_coords=[150, 150, 450, 400],
    strength=0.55,      # keep more real structure
    steps=40,
    guidance=7.5,
    feather_px=20,
)
```