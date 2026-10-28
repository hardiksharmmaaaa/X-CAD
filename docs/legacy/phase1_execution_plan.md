# Phase 1: Validation & Baseline — Execution Plan

**Goal:** Transform X-CLAD v2 from "infrastructure" into "validated research" with published metrics, a real CAR implementation, and a benchmark dataset ready for paper submission.

---

## Why Phase 1 Is Non-Negotiable

| Current State | Target State |
|---|---|
| CAR uses a simulated 2D Gaussian (not real attention) | CAR hooks into real UNet/Transformer cross-attention layers |
| Zero quantitative results (no FID, LPIPS, mAP anywhere) | Full ablation table across all 5 pipeline modules |
| No human perceptual validation | Expert A/B study with measurable realism gap |
| No baseline comparison | Performance vs raw inpainting vs copy-paste vs CutMix |
| Pipeline modules disabled by default | All modules validated and recommended settings documented |

**Without Phase 1: The project cannot be published, cited, or trusted by users.**

---

## Workstream A: Fix CAR — Real Cross-Attention Extraction

**Location:** `v2/pipeline/car.py` (82 lines)

### Problem

```python
# Current implementation (line 30-38):
def _extract_attention_map(self, image, prompt, bbox):
    h, w = image.size[1], image.size[0]
    attn_map = np.zeros((h, w), dtype=np.float32)
    cx, cy = (bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2
    sigma_x = (bbox[2] - bbox[0]) / 4
    sigma_y = (bbox[3] - bbox[1]) / 4
    ys, xs = np.mgrid[0:h, 0:w]
    # This is a GAUSSIAN BLUR centered on the bbox — not real attention!
    attn_map = np.exp(-((xs - cx)**2 / (2*sigma_x**2) + (ys - cy)**2 / (2*sigma_y**2)))
    return attn_map
```

This is a simulated 2D Gaussian centered on the input bbox. It adds zero value — the SAM refinement just gets the same box it started with.

### Solution

Use `diffusers` `AttentionProcessor` hooks to extract real cross-attention maps from the UNet (SDXL) or Transformer (FLUX/SD3.5) during inference.

#### Implementation Plan

**Step 1: Create `pipeline/attention_hooks.py`**

```python
"""
Real cross-attention map extraction using diffusers AttentionProcessor.
Supports FLUX.1 Fill, SD3.5, and SDXL backends.
"""

import torch
import numpy as np
from typing import Optional


class CrossAttentionMapExtractor:
    """
    Hooks into the pipeline's UNet/Transformer to capture
    cross-attention maps during the denoising process.
    
    For SDXL: hooks into UNet's CrossAttnProcessor
    For FLUX/SD3.5: hooks into Transformer's Attention layers
    """
    
    def __init__(self, pipeline, tokenizer, text_encoder):
        self.pipeline = pipeline
        self.tokenizer = tokenizer
        self.text_encoder = text_encoder
        self.attention_maps = {}
        self.hooks = []
        
    def _get_token_indices(self, prompt: str, target_word: str) -> list[int]:
        """Get token indices for the target word in the prompt."""
        inputs = self.tokenizer(
            prompt, return_tensors="pt", padding=True, truncation=True
        )
        # Find token positions of target_word
        tokens = self.tokenizer.convert_ids_to_tokens(inputs.input_ids[0])
        target_tokens = self.tokenizer.tokenize(target_word)
        indices = []
        for i in range(len(tokens) - len(target_tokens) + 1):
            if tokens[i:i+len(target_tokens)] == target_tokens:
                indices.extend(range(i, i+len(target_tokens)))
        return indices if indices else list(range(1, len(tokens) - 1))  # fallback: skip [CLS], [SEP]
    
    def _attention_hook_sdxl(self, name):
        """Hook factory for SDXL UNet CrossAttnProcessor."""
        def hook(module, input, output):
            # Cross-attention: output shape [batch, heads, seq_len, latent_dim]
            # For SDXL, we capture from the CrossAttnProcessor
            if hasattr(module, 'attn') and hasattr(module.attn, 'processor'):
                processor = module.attn.processor
                if hasattr(processor, 'attention_map'):
                    self.attention_maps[name] = processor.attention_map.detach().cpu()
        return hook
    
    def _attention_hook_flux(self, name):
        """Hook factory for FLUX Transformer attention blocks."""
        def hook(module, input, output):
            # FLUX uses a joint attention mechanism
            # Capture attention weights from the module
            if hasattr(module, 'attention_probs'):
                self.attention_maps[name] = module.attention_probs.detach().cpu()
        return hook
    
    def register_hooks(self, model_id: str):
        """Register hooks on all cross-attention layers."""
        if "FLUX" in model_id:
            transformer = self.pipeline.transformer
            for i, block in enumerate(transformer.transformer_blocks):
                if hasattr(block, 'attn'):
                    hook = block.attn.register_forward_hook(
                        self._attention_hook_flux(f"block_{i}")
                    )
                    self.hooks.append(hook)
        elif "stable-diffusion-3.5" in model_id:
            transformer = self.pipeline.transformer
            for i, block in enumerate(transformer.transformer_blocks):
                if hasattr(block, 'attention'):
                    hook = block.attention.register_forward_hook(
                        self._attention_hook_flux(f"block_{i}")
                    )
                    self.hooks.append(hook)
        else:  # SDXL
            unet = self.pipeline.unet
            for name, module in unet.named_modules():
                if 'attn2' in name and hasattr(module, 'processor'):
                    hook = module.register_forward_hook(
                        self._attention_hook_sdxl(name)
                    )
                    self.hooks.append(hook)
    
    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        self.attention_maps.clear()
    
    def extract(self, prompt: str, target_word: str, 
                image_size: tuple = (1024, 1024)) -> np.ndarray:
        """
        Extract aggregated cross-attention map for target_word.
        
        Returns:
            attn_map: np.ndarray of shape (H, W) normalized to [0, 1]
        """
        token_indices = self._get_token_indices(prompt, target_word)
        
        if not self.attention_maps:
            return None
        
        # Aggregate attention maps across all layers and heads
        aggregated = None
        for name, attn in self.attention_maps.items():
            # attn shape: [batch, heads, seq_len, latent_dim] or similar
            # Select only tokens corresponding to target_word
            if attn.dim() == 4:
                # Average over heads, select relevant tokens
                target_attn = attn[:, :, token_indices, :].mean(dim=(1, 2))  # [batch, latent_dim]
            elif attn.dim() == 3:
                target_attn = attn[:, token_indices, :].mean(dim=1)
            else:
                continue
            
            if aggregated is None:
                aggregated = target_attn
            else:
                aggregated = aggregated + target_attn
        
        if aggregated is None:
            return None
        
        # Reshape to spatial dimensions
        latent_h = image_size[1] // 8  # VAE scale factor
        latent_w = image_size[0] // 8
        spatial_map = aggregated[0].reshape(latent_h, latent_w).numpy()
        
        # Upsample to original image size
        from PIL import Image
        spatial_map_img = Image.fromarray(spatial_map).resize(
            image_size, Image.BILINEAR
        )
        attn_map = np.array(spatial_map_img)
        
        # Normalize to [0, 1]
        attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)
        
        return attn_map
```

**Step 2: Integrate into `CrossAttentionRefinement.refine()`**

Replace the simulated Gaussian with real extraction:

```python
def refine(self, image, bbox, prompt, target_word=None):
    # Extract real cross-attention map
    if target_word is None:
        # Infer target word from prompt (last noun phrase)
        target_word = prompt.split(",")[0].strip().split()[-1]
    
    attn_map = self._extract_attention_map(image, prompt, target_word)
    
    if attn_map is None or attn_map.max() < self.refinement_threshold:
        return {"refined_bbox": bbox, "refined_mask": None}
    
    # Rest of the SAM refinement pipeline (unchanged)
    predictor = self._lazy_load_sam()
    ...
```

**Step 3: Hook into `XRayInpainter.__call__()`**

In `inpaint.py`, before `_run_inpainting()`, register hooks. After generation, extract maps and remove hooks.

### Validation

| Test | Criteria |
|---|---|
| Attention map visual inspection | Map must highlight the threat object, not the bbox center |
| Refined bbox IoU vs ground truth | Must improve over input bbox (not degrade) |
| Ablation: CAR-on vs CAR-off detection mAP | CAR-on must show measurable improvement |

### Effort: 2-3 days

---

## Workstream B: Ablation Benchmark

**Goal:** Produce a full evaluation table measuring the contribution of each pipeline module.

### Protocol

Generate **5,000 synthetic images** with the following configurations (1,000 each):

| Config # | Style Match | MIX Aug | BOM | CAR | What It Measures |
|---|---|---|---|---|---|
| 1 | ❌ | ❌ | ❌ | ❌ | Raw inpainting baseline |
| 2 | ✅ | ❌ | ❌ | ❌ | Style match contribution |
| 3 | ✅ | ✅ | ❌ | ❌ | MIX augmentation contribution |
| 4 | ✅ | ✅ | ✅ | ❌ | BOM occlusion contribution |
| 5 | ✅ | ✅ | ✅ | ✅ | Full pipeline + CAR |

### Fixed Hyperparameters (all configs)

| Parameter | Value |
|---|---|
| Backgrounds | Same set of 100 real X-ray images, reused with different threats |
| Threats | `knife`, `bomb`, `gun`, `scissors`, `tool` — 200 samples each per config |
| Model | FLUX.1 Fill-dev (or SD3.5 if VRAM constrained) |
| Steps | 30 |
| Strength | 0.6 (fixed) |
| Guidance | 7.5 |
| Bbox strategy | Random placement, sizes 0.05–0.35 of image dimensions |
| Random seed | Fixed per config for reproducibility |

### Metrics

| Metric | Tool | What It Captures |
|---|---|---|
| **FID** ↓ | `clean-fid` | Distribution distance: real vs synthetic |
| **LPIPS** ↓ | `lpips` (AlexNet) | Perceptual similarity: are generated threats photorealistic? |
| **mAP50** ↑ | YOLOv8m (train on synthetic, eval on real) | Detection utility: does synthetic data help find real threats? |
| **mAP50-95** ↑ | YOLOv8m | Strict detection performance |
| **Annotation IoU** ↑ | CAR output vs refined box | Bounding box quality |

### Implementation: `scripts/run_ablation.py`

```python
#!/usr/bin/env python3
"""
Ablation study runner for X-CLAD v2.
Generates synthetic data for each config, computes all metrics,
and produces a LaTeX-ready results table.
"""

import argparse, json, yaml, os, sys, random
from pathlib import Path
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import XRayInpainter
from evaluation.metrics import compute_fid, compute_lpips, evaluate_detection

# Ablation configurations
CONFIGS = [
    {"name": "raw_inpaint",   "style": False, "mix": False, "bom": False, "car": False},
    {"name": "plus_style",    "style": True,  "mix": False, "bom": False, "car": False},
    {"name": "plus_mix",      "style": True,  "mix": True,  "bom": False, "car": False},
    {"name": "plus_bom",      "style": True,  "mix": True,  "bom": True,  "car": False},
    {"name": "full_pipeline", "style": True,  "mix": True,  "bom": True,  "car": True},
]

THREATS = ["knife", "bomb", "gun", "scissors", "tool"]
SAMPLES_PER_CONFIG = 1000  # 200 per threat class

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--backgrounds", required=True)
    parser.add_argument("--output", default="./ablation_results")
    parser.add_argument("--real_val", required=True, help="Real validation set for detection eval")
    parser.add_argument("--model", default="black-forest-labs/FLUX.1-Fill-dev")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    random.seed(args.seed)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load background paths (same 100 images for all configs)
    bg_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    all_bgs = sorted([p for p in Path(args.backgrounds).rglob("*") 
                      if p.suffix.lower() in bg_exts])
    all_bgs = random.sample(all_bgs, min(100, len(all_bgs)))
    print(f"Using {len(all_bgs)} background images")
    
    # Load YAML config (will modify per run)
    with open(args.config) as f:
        base_config = yaml.safe_load(f)
    
    # Shared inpainter instance
    inpainter = XRayInpainter(
        model_id=args.model,
        device=base_config["pipeline"]["model"].get("device", "cuda"),
        dtype=base_config["pipeline"]["model"].get("dtype", "auto"),
        enable_cpu_offload=True,
    )
    
    results_table = {}
    
    for cfg in CONFIGS:
        config_name = cfg["name"]
        print(f"\n{'='*60}")
        print(f"Running: {config_name}")
        print(f"{'='*60}")
        
        synth_dir = output_dir / config_name / "images"
        lbl_dir = output_dir / config_name / "labels"
        synth_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        
        samples_per_threat = SAMPLES_PER_CONFIG // len(THREATS)
        
        for threat_name in THREATS:
            threat_prompts = base_config["generation"]["threats"][threat_name]["prompts"]
            for i in range(samples_per_threat):
                bg_path = random.choice(all_bgs)
                bg = Image.open(bg_path).convert("RGB")
                
                # Random bbox
                w, h = bg.size
                bw = random.randint(w // 20, w // 3)
                bh = random.randint(h // 20, h // 3)
                cx, cy = random.randint(bw, w - bw), random.randint(bh, h - bh)
                box = [cx - bw//2, cy - bh//2, cx + bw//2, cy + bh//2]
                
                prompt = random.choice(threat_prompts)
                
                result = inpainter(
                    background=bg,
                    threat_prompt=prompt,
                    box_coords=box,
                    strength=0.6, steps=30, guidance=7.5,
                    feather_px=25,
                    use_car=cfg["car"],
                    use_bom=cfg["bom"],
                )
                
                fname = f"{config_name}_{i:06d}"
                result.image.save(str(synth_dir / f"{fname}.png"))
                
                # YOLO annotation
                dw, dh = 1.0/w, 1.0/h
                refined = result.refined_bbox or box
                with open(lbl_dir / f"{fname}.txt", "w") as f:
                    cx_n = (refined[0]+refined[2])/2*dw
                    cy_n = (refined[1]+refined[3])/2*dh
                    bw_n = (refined[2]-refined[0])*dw
                    bh_n = (refined[3]-refined[1])*dh
                    f.write(f"{THREATS.index(threat_name)} {cx_n:.6f} {cy_n:.6f} {bw_n:.6f} {bh_n:.6f}\n")
        
        # === EVALUATION ===
        print(f"  Computing FID...")
        fid = compute_fid(real_dir=args.real_val, fake_dir=str(synth_dir))
        print(f"    FID = {fid:.4f}")
        
        print(f"  Computing LPIPS...")
        lpips = compute_lpips(real_dir=args.real_val, fake_dir=str(synth_dir))
        print(f"    LPIPS = {lpips:.4f}")
        
        print(f"  Training YOLOv8m on synthetic data...")
        det_results = evaluate_detection(
            train_dir=str(synth_dir.parent),  # parent has both images/ and labels/
            val_dir=args.real_val,
            epochs=30,  # fewer epochs for ablation speed
        )
        print(f"    mAP50 = {det_results['mAP50']:.4f}")
        
        results_table[config_name] = {
            "fid": fid, "lpips": lpips, **det_results
        }
        
        # Save per-config results
        with open(output_dir / f"{config_name}_results.json", "w") as f:
            json.dump(results_table[config_name], f, indent=2)
    
    # === FINAL TABLE ===
    print(f"\n\n{'='*60}")
    print("ABLATION RESULTS")
    print(f"{'='*60}")
    print(f"{'Config':<20} {'FID ↓':<10} {'LPIPS ↓':<10} {'mAP50 ↑':<10} {'mAP50-95 ↑':<10}")
    print("-"*60)
    for cfg in CONFIGS:
        r = results_table[cfg["name"]]
        print(f"{cfg['name']:<20} {r['fid']:<10.4f} {r['lpips']:<10.4f} {r['mAP50']:<10.4f} {r['mAP50_95']:<10.4f}")
    
    # Save full results
    with open(output_dir / "ablation_results.json", "w") as f:
        json.dump(results_table, f, indent=2)
    print(f"\nResults saved to {output_dir / 'ablation_results.json'}")


if __name__ == "__main__":
    main()
```

### Expected Runtime

| Step | Time |
|---|---|
| Generation (1,000 images × 5 configs) | ~14 hours on A100 |
| FID/LPIPS computation | ~10 min per config |
| YOLOv8m training (30 epochs × 5 configs) | ~2 hours per config |
| **Total** | **~24 hours** (can run overnight) |

### Deliverable: Ablation Table

| Config | FID ↓ | LPIPS ↓ | mAP50 ↑ | mAP50-95 ↑ |
|---|---|---|---|---|
| Raw inpainting | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| + Style match | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| + MIX | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| + BOM | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Full pipeline | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

### Effort: 3-4 days (1 day coding + overnight runs + 1 day analysis)

---

## Workstream C: Human Perceptual Evaluation

**Goal:** Measure how often expert screeners cannot distinguish synthetic from real.

### Protocol

**Stimuli:** 100 image pairs (50 real threat scans + 50 synthetic from full pipeline). All cropped to show only the threat region (224×224) to eliminate background as a cue.

**Subjects:** 5+ participants with X-ray screening experience.

**Procedure:**
1. Forced-choice: "Is this a real threat scan or AI-generated?"
2. 100 trials per subject, random order
3. Unlimited viewing time
4. No feedback during trials

**Analysis:**
- Per-subject accuracy (chance = 50%)
- Per-class accuracy (knife vs bomb vs gun)
- Cohen's kappa for inter-rater reliability
- Signal Detection Theory: d' (sensitivity) and c (bias)

### Implementation: `scripts/human_eval_prep.py`

```python
#!/usr/bin/env python3
"""
Prepares stimuli for human perceptual evaluation.
Creates a balanced set of real + synthetic threat crops,
randomized for A/B forced-choice testing.
"""

import argparse, json, random
from pathlib import Path
from PIL import Image

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real_dir", required=True)
    parser.add_argument("--synthetic_dir", required=True)
    parser.add_argument("--output", default="./human_eval_stimuli")
    parser.add_argument("--num_pairs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    random.seed(args.seed)
    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True)
    
    # Collect and shuffle real paths
    exts = {".png", ".jpg", ".jpeg"}
    real_paths = sorted([p for p in Path(args.real_dir).rglob("*") if p.suffix.lower() in exts])
    synth_paths = sorted([p for p in Path(args.synthetic_dir).rglob("*") if p.suffix.lower() in exts])
    
    random.shuffle(real_paths)
    random.shuffle(synth_paths)
    
    # Select balanced set
    n_per_class = args.num_pairs // 2
    selected_real = real_paths[:n_per_class]
    selected_synth = synth_paths[:n_per_class]
    
    # Assign random order
    trials = []
    for path in selected_real:
        trials.append({"path": str(path), "is_real": True})
    for path in selected_synth:
        trials.append({"path": str(path), "is_real": False})
    random.shuffle(trials)
    
    # Copy stimuli
    for i, trial in enumerate(trials):
        img = Image.open(trial["path"])
        # Center-crop to threat region if annotation available
        # Otherwise center-crop to 224x224
        w, h = img.size
        crop_size = min(w, h, 224)
        left = (w - crop_size) // 2
        top = (h - crop_size) // 2
        crop = img.crop((left, top, left + crop_size, top + crop_size))
        crop.save(output_dir / f"trial_{i:03d}.png")
        trial["stimulus_file"] = f"trial_{i:03d}.png"
    
    # Save trial metadata
    with open(output_dir / "trials.json", "w") as f:
        json.dump(trials, f, indent=2)
    
    print(f"Created {len(trials)} stimuli in {output_dir}")
    print(f"  Real: {n_per_class}, Synthetic: {n_per_class}")
    
    # Generate simple web-based evaluation interface
    html = """<!DOCTYPE html>
<html>
<head><title>X-ray Perceptual Evaluation</title>
<style>
  body { font-family: Arial; max-width: 800px; margin: auto; text-align: center; }
  img { max-width: 400px; margin: 20px; }
  .btn { padding: 15px 30px; margin: 10px; font-size: 18px; cursor: pointer; }
  #trial-info { font-size: 14px; color: #666; }
</style></head>
<body>
<h2>Real or AI-Generated?</h2>
<p id="trial-info">Trial <span id="trial-num">1</span> of """ + str(len(trials)) + """</p>
<img id="stimulus" src="trial_000.png">
<div>
  <button class="btn" onclick="respond('real')">Real X-ray</button>
  <button class="btn" onclick="respond('synthetic')">AI-Generated</button>
</div>
<script>
const trials = """ + json.dumps(trials) + """;
let current = 0;
let responses = [];
function respond(answer) {
  responses.push({trial: current, stimulus: trials[current].stimulus_file, 
                   is_real: trials[current].is_real, answer: answer});
  current++;
  if (current < trials.length) {
    document.getElementById('trial-num').textContent = current + 1;
    document.getElementById('stimulus').src = trials[current].stimulus_file;
  } else {
    download(JSON.stringify(responses, null, 2), 'responses.json', 'application/json');
    document.body.innerHTML = '<h2>Done! Thank you.</h2>';
  }
}
function download(data, filename, type) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([data], {type}));
  a.download = filename; a.click();
}
</script></body></html>"""
    
    with open(output_dir / "index.html", "w") as f:
        f.write(html)
    
    print(f"Open {output_dir / 'index.html'} in a browser for the evaluation UI.")

if __name__ == "__main__":
    main()
```

### Analysis Script: `scripts/analyze_human_eval.py`

```python
#!/usr/bin/env python3
import json, sys
import numpy as np
from pathlib import Path

def compute_dprime(hits, false_alarms, n_signal, n_noise):
    """Signal Detection Theory: d' = z(H) - z(FA)"""
    from scipy.stats import norm
    # Clip to avoid infinities
    hits = np.clip(hits / n_signal, 0.01, 0.99)
    false_alarms = np.clip(false_alarms / n_noise, 0.01, 0.99)
    d_prime = norm.ppf(hits) - norm.ppf(false_alarms)
    return d_prime

def main():
    responses_path = sys.argv[1]
    with open(responses_path) as f:
        responses = json.load(f)
    
    total = len(responses)
    correct = sum(1 for r in responses 
                  if (r["is_real"] and r["answer"] == "real") or 
                     (not r["is_real"] and r["answer"] == "synthetic"))
    accuracy = correct / total
    
    hits = sum(1 for r in responses if r["is_real"] and r["answer"] == "real")
    false_alarms = sum(1 for r in responses if not r["is_real"] and r["answer"] == "real")
    misses = sum(1 for r in responses if r["is_real"] and r["answer"] == "synthetic")
    correct_rejections = sum(1 for r in responses if not r["is_real"] and r["answer"] == "synthetic")
    
    n_signal = hits + misses
    n_noise = false_alarms + correct_rejections
    d_prime = compute_dprime(hits, false_alarms, n_signal, n_noise)
    
    print(f"=== Human Evaluation Results ===")
    print(f"Total trials: {total}")
    print(f"Accuracy:     {accuracy:.1%} (chance = 50%)")
    print(f"d':           {d_prime:.3f}")
    print(f"  Hits:            {hits} / {n_signal}")
    print(f"  False alarms:    {false_alarms} / {n_noise}")
    print(f"  Misses:          {misses}")
    print(f"  Correct rejects: {correct_rejections}")

if __name__ == "__main__":
    main()
```

### Effort: 2-3 days (stimulus prep + 5 subjects × 20 min each + analysis)

---

## Timeline

| Week | Workstream | Tasks | Owner |
|---|---|---|---|
| **Week 1** | A: Fix CAR | `attention_hooks.py`, integrate into CAR, unit tests | 1 engineer |
| **Week 1** | B: Ablation | `run_ablation.py`, launch overnight generation + eval | 1 engineer |
| **Week 2** | C: Human Eval | Stimulus prep, recruit 5 subjects, run sessions | 1 researcher |
| **Week 2** | Analysis | Compile ablation table, human eval stats, write findings | Whole team |
| **Week 3** | Paper Draft | Write 8-page paper with ablation table + human eval | Lead author |

---

## Deliverables

1. **`v2/pipeline/attention_hooks.py`** — Real cross-attention extraction module
2. **Fixed `v2/pipeline/car.py`** — CAR now uses real attention maps
3. **`v2/scripts/run_ablation.py`** — One-command ablation study runner
4. **Ablation results JSON** — FID, LPIPS, mAP50, mAP50-95 for all 5 configs
5. **LaTeX-ready table** — For paper inclusion
6. **Human evaluation stimuli + UI** — 100-image A/B test web interface
7. **Human evaluation results** — Accuracy, d', per-class breakdown

---

## Success Criteria (Gate to Phase 2)

| Criterion | Minimum Bar | Stretch Goal |
|---|---|---|
| CAR improves bbox IoU | +5% over input bbox | +15% over input bbox |
| Full pipeline beats raw inpainting on FID | 10% lower FID | 25% lower FID |
| Human eval accuracy | <70% (subjects can't reliably distinguish) | <60% (near chance) |
| Detection mAP (synthetic→real) | >0.50 mAP50 | >0.65 mAP50 |
| All results reproducible | Single script, fixed seed | Docker container |

---

## Risk Mitigation

| Risk | Mitigation |
|---|---|
| FLUX OOM on T4 | Fallback to SD3.5 (18 GB) or SDXL (12 GB); document VRAM requirements per config |
| No real X-ray threat dataset available | Use synthetic backgrounds + real threat paste as proxy baseline; collaborate with security screening labs |
| SAM checkpoint too large | Switch to `vit_b` (MobileSAM: 40 MB vs 2.4 GB) |
| Human subjects hard to recruit | Use Mechanical Turk with screening qualification, or use 3 non-expert + 2 expert comparison |
| Overnight run crashes | Add checkpointing to `run_ablation.py` — save per-config results immediately; resume support |

---

## Next Steps After Phase 1 (Preview for Pitch)

| Phase | What | Timeline |
|---|---|---|
| **Phase 2** | Paper writing (WACV/ICCV workshop track) + Active learning loop | Month 2 |
| **Phase 3** | Docker, CI/CD, Hugging Face dataset release | Month 3 |
| **Phase 4** | Multi-view/CT support, controllable difficulty, SOTA detector stress-test | Quarter 2 |

---

## Key Questions for Tomorrow's Meeting

1. **Do we have access to a real X-ray threat dataset?** (Needed for FID computation and detection eval)
2. **GPU budget:** A100 available for overnight runs, or only T4?
3. **Human subjects:** Can we recruit 5 security screeners? Or use internal team + MTurk?
4. **Publication target:** Is there a specific conference deadline we're aiming for?
5. **Do we want to release the benchmark dataset publicly?** (Impacts legal review)