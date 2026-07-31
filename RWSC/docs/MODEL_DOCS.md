# RWSC-Fusion Model Documentation

## Architecture Overview

The RWSC-Fusion network consists of three main components:

1. **Shared Encoder** with EA-Dense Blocks
2. **RWSC-Fusion Module**
3. **Decoder**

### 1. Shared Encoder

Two parallel encoder branches with **shared weights** process the threat image (If) and baggage image (Ib) independently.

```
Input (If/Ib) → Conv3x3 → BN → ReLU → EA-Dense × 3 → Features (Ff/Fb)
```

### 2. EA-Dense Block (Figure 3)

```
┌─────────────────────────────────────────────┐
│ Input Feature F                              │
├─────────────────────────────────────────────┤
│ Edge-Attention Module:                       │
│   AP = AvgPool2d(3×3, stride=1)(F)          │
│   M  = Mean(AP - F, dim=1)                  │
│   w  = Sigmoid(M)                            │
│   F_tilde = w * F                            │
├─────────────────────────────────────────────┤
│ Four Conv Blocks (conv3x3 → BN → ReLU)       │
│ Dense connections: each block receives        │
│ [F, F_tilde, out1, out2, ...]                │
│ Transition Conv1x1 reduces channels          │
└─────────────────────────────────────────────┘
```

**Implementation:** `RWSC/model/rwsc_fusion/network.py::EADenseBlock`

### 3. RWSC-Fusion Module (Figure 5 + Equations 7-9)

```
┌─────────────────────────────────────────────────────────────┐
│ Inputs: Ff (C×H×W), Fb (C×H×W), M (1×H×W)                 │
├─────────────────────────────────────────────────────────────┤
│ 1. Joint Conv: Concat[Ff, Fb] → Conv3x3 → BN → ReLU → Ffb  │
│ 2. Mask AvgPool on Ffb → Ffb_m                              │
│ 3. Deviation: Ffb_d = Ffb - Ffb_m                           │
│ 4. γ_fb = Conv3x3(Conv3x3(Ffb_d))                           │
│    β_fb = Conv3x3(Conv3x3(Ffb_d))                           │
│ 5. Same on Fb: Fb_d → γ_b, β_b                             │
│ 6. M_plus = 1 - M                                           │
│ 7. γ_c = M_plus·γ_fb + (1-M_plus)·γ_b                      │
│    β_c = M_plus·β_fb + (1-M_plus)·β_b                      │
│ 8. F_fused = γ_c · (Ffb - μ_fb)/σ_fb + β_c                  │
└─────────────────────────────────────────────────────────────┘
```

**Implementation:** `RWSC/model/rwsc_fusion/network.py::RWSCFusionModule`

### 4. Loss Functions (Section 3.3)

#### L_LL - Luminance Loss in Logarithmic Form (Equation 15)
```
L_LL = 1 - [log ℓ(If, Ifb, w1) + log ℓ(Ib, Ifb, w2)]
  ℓ(x, y, w) = 2·μx·μy + ε / (μx^w + μy^w + ε)
  w1, w2: per-channel weights (sum to 2), estimated from features
```

**Implementation:** `RWSC/model/rwsc_fusion/losses.py::LuminanceLossLogarithmic`

#### L_CSD - Correlation Loss of Saturation Difference (Equations 16-17)
```
S = 1 - 3·min(R,G,B)/(R+G+B)   [saturation component]
Db = 1 - Sfb / (1 - Sf)
Df = 1 - Sfb / (1 - Sb)
L_CSD = 1 - 0.5·[CC(Df, 1-Sf) + CC(Db, 1-Sb)]
  CC: Pearson correlation coefficient
```

**Implementation:** `RWSC/model/rwsc_fusion/losses.py::SaturationDifferenceLoss`

#### L_recon - Reconstruction Loss (Equation 18)
```
L_recon = ||If - If'||_1 + ||Ib - Ib'||_1
  If', Ib': reconstructed from encoder-decoder bypass
```

#### L_total (Equation 18)
```
L_total = L_LL + L_CSD + L_recon
```

### 5. Training Protocol (Section 4.2)

| Parameter | Value |
|-----------|-------|
| Training pairs | 12,000 |
| Baggage images | 12,000 |
| Prohibited items | 60 (15 categories) |
| Image size | 256 × 256 |
| Threat padding | White [255,255,255] |
| Placement | Guided by baggage activation map |
| Optimizer | AdamW |
| Learning rate | 1e-4 |
| Batch size | 8 |
| Epochs | 100 |
| Scheduler | CosineAnnealingLR |

### 6. Evaluation Metrics (Section 4.4)

- **QE**: Quality Enhancement (entropy-based)
- **Qabf**: Quality of Fusion (edge preservation)
- **EI**: Edge Information
- **PSNR**: Peak Signal-to-Noise Ratio (overall, overlap, non-overlap regions)

### 7. Model Export

```bash
# Export to TorchScript
python -m rwsc_fusion.inference --checkpoint checkpoints/best_model.pth --export_ts model.ts

# Export to ONNX
python -m rwsc_fusion.inference --checkpoint checkpoints/best_model.pth --export_onnx model.onnx
```

### 8. Parameter Count

| Module | Parameters |
|--------|-----------|
| Shared Encoder | ~1.2M |
| RWSC-Fusion Module | ~0.8M |
| Decoder | ~0.2M |
| **Total** | **~2.2M** |