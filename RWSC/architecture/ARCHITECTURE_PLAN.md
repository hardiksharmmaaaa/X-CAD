# RWSC-Fusion Web-Based Architecture Plan

## 1. System Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         RWSC-Fusion Web Platform                            │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐     ┌──────────────┐     ┌──────────────┐                │
│  │   Frontend   │────▶│   API Gateway │────▶│  Job Queue   │                │
│  │  (React)     │     │  (FastAPI)   │     │ (Celery+Redis)               │
│  └──────────────┘     └──────────────┘     └──────┬───────┘                │
│                                                   │                          │
│                                                   ▼                          │
│                                          ┌──────────────────┐                │
│                                          │ Inference Worker │                │
│                                          │  (PyTorch + GPU) │                │
│                                          └────────┬─────────┘                │
│                                                   │                          │
│                                                   ▼                          │
│                                          ┌──────────────────┐                │
│                                          │   Storage Layer  │                │
│                                          │  (MinIO + PG)    │                │
│                                          └──────────────────┘                │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 2. Component Architecture

### 2.1 Frontend (React + TypeScript + Vite)

```
frontend/
├── src/
│   ├── components/
│   │   ├── ImageUploader.tsx       # Drag-drop upload for Ib, If
│   │   ├── MaskEditor.tsx          # Canvas-based mask editor (draw/erase/transform)
│   │   ├── ThreatPlacer.tsx        # Drag/scale/rotate threat on baggage
│   │   ├── ResultViewer.tsx        # Side-by-side: Ib, If, Mask, Ifb
│   │   ├── AttentionOverlay.tsx    # Overlay attention maps (EA, RWSC)
│   │   ├── BatchUploader.tsx       # CSV/JSON + zip upload for batch
│   │   └── ResultDownloader.tsx    # Download composite + YOLO annotation
│   ├── hooks/
│   │   ├── useJobQueue.ts          # Polling / WebSocket for job status
│   │   ├── useCanvas.ts            # Canvas drawing/transform logic
│   │   └── useApi.ts               # API client with auth
│   ├── services/
│   │   ├── api.ts                  # Axios instance + interceptors
│   │   └── storage.ts              # MinIO presigned URL helpers
│   ├── types/
│   │   └── api.ts                  # TypeScript interfaces for API
│   └── pages/
│       ├── SingleFusion.tsx        # Single pair fusion page
│       ├── BatchFusion.tsx         # Batch processing page
│       └── History.tsx             # Job history & results
├── package.json
├── tsconfig.json
├── vite.config.ts
└── Dockerfile
```

### 2.2 Backend API (FastAPI)

```
backend/
├── app/
│   ├── api/
│   │   ├── v1/
│   │   │   ├── routes/
│   │   │   │   ├── auth.py         # JWT auth
│   │   │   │   ├── fusion.py       # /fusion/single, /fusion/batch
│   │   │   │   ├── jobs.py         # Job status, history, cancel
│   │   │   │   ├── storage.py      # Presigned URLs
│   │   │   │   └── metrics.py      # QE, Qabf, EI, PSNR endpoints
│   │   │   └── router.py
│   │   └── deps.py                 # Dependency injection
│   ├── core/
│   │   ├── config.py               # Pydantic settings
│   │   ├── security.py             # JWT, password hashing
│   │   └── celery_app.py           # Celery app factory
│   ├── models/
│   │   ├── job.py                  # SQLModel job model
│   │   ├── user.py                 # User model
│   │   └── result.py               # Result + metrics model
│   ├── schemas/
│   │   ├── job.py                  # Job create/read schemas
│   │   ├── fusion.py               # Fusion request/response
│   │   └── metrics.py              # QE, Qabf, EI, PSNR schemas
│   ├── services/
│   │   ├── fusion_service.py       # Orchestrates inference
│   │   ├── storage_service.py      # MinIO operations
│   │   ├── metrics_service.py      # QE, Qabf, EI, PSNR computation
│   │   └── annotation_service.py   # YOLO bbox from mask
│   ├── workers/
│   │   ├── fusion_worker.py        # Celery task for inference
│   │   └── metrics_worker.py       # Async metrics computation
│   └── main.py                     # FastAPI app factory
├── tests/
├── pyproject.toml
├── Dockerfile
└── alembic/
```

### 2.3 Model Inference Service (PyTorch)

```
model/
├── rwsc_fusion/
│   ├── __init__.py
│   ├── network.py              # Exact paper architecture
│   │   ├── ea_dense.py         # EA-Dense Block (Fig 3)
│   │   ├── rwsc_fusion.py      # RWSC-Fusion Module (Fig 5, Eq 7-9)
│   │   ├── encoder.py          # Shared-weight encoder
│   │   ├── decoder.py          # Decoder
│   │   └── network.py          # Full RWSC-Fusion model
│   ├── losses.py               # Exact paper losses (Eq 15-18)
│   │   ├── luminance_loss.py   # L_LL (Eq 15)
│   │   ├── saturation_loss.py  # L_CSD (Eq 16-17)
│   │   ├── recon_loss.py       # L_recon (Eq 18)
│   │   └── total_loss.py       # L_total = L_LL + L_CSD + L_recon
│   ├── preprocessing.py        # Paper preprocessing (256x256, mask)
│   ├── postprocessing.py       # Clipping, color space conversion
│   ├── metrics.py              # QE, Qabf, EI, PSNR (paper Sec 4.4)
│   ├── inference.py            # Inference pipeline
│   └── checkpoints/            # .pth checkpoints
├── inference_server/
│   ├── main.py                 # FastAPI inference endpoint
│   ├── model_loader.py         # TorchScript/ONNX loader
│   └── Dockerfile
├── training/
│   ├── train.py                # Exact paper training (Sec 4.2)
│   ├── dataset.py              # 12k pairs, 256x256, activation-map padding
│   └── trainer.py              # Trainer with 3 losses
└── requirements.txt
```

### 2.4 Data Preparation (Paper Section 4.2)

```
scripts/
├── prepare_data/
│   ├── generate_pairs.py       # 12k baggage + 60 items → 12k pairs
│   ├── resize_pad.py           # 256x256, white padding [255,255,255]
│   ├── activation_map.py       # Activation map for padding location
│   ├── generate_mask.py        # Binary/soft mask from threat
│   └── split_dataset.py        # Train/val/test split
├── training/
│   └── train_rwsc.py           # Paper training script
└── evaluation/
    ├── compute_metrics.py      # QE, Qabf, EI, PSNR
    └── detection_eval.py       # YOLOv4 detection eval (Sec 4.6)
```

## 3. Data Flow

### 3.1 Single Fusion Request

```
POST /api/v1/fusion/single
{
  "baggage_image": "base64/presigned_url",
  "threat_image": "base64/presigned_url",
  "mask": "base64/presigned_url",           # optional, auto-generated if absent
  "threat_transform": {                     # optional transform
    "x": 100, "y": 150, "scale": 1.2, "rotation": 15
  }
}
```

**Flow:**
1. Frontend uploads Ib, If, M to MinIO → returns presigned URLs
2. Frontend calls POST /fusion/single with URLs + transform
3. API creates Job record (status=queued), enqueues Celery task
4. Celery worker:
   - Downloads images from MinIO
   - Preprocess: resize/pad to 256×256, apply threat transform, generate mask
   - Load TorchScript model
   - Forward pass: Ib, If, M → Ifb
   - Post-process: clip, convert color space
   - Compute metrics (QE, Qabf, EI, PSNR)
   - Upload Ifb + annotation (YOLO bbox from M) to MinIO
   - Update Job record with results + metrics
5. Frontend polls /jobs/{id} → displays result when complete

### 3.2 Batch Fusion Request

```
POST /api/v1/fusion/batch
{
  "pairs": [
    {"baggage": "url1", "threat": "url2", "mask": "url3", "transform": {...}},
    ...
  ]
}
```

Creates batch job with N child jobs → processed by worker pool → results zipped for download.

## 4. Paper-Faithful Network Implementation

### 4.1 EA-Dense Block (Paper Fig 3)

```
EA-Dense Block (4 conv blocks):
┌─────────────────────────────────────────────────────────────┐
│ Input F                                                     │
├─────────────────────────────────────────────────────────────┤
│ EA Module (top conv block):                                 │
│   AP = AvgPool2d(3x3, stride=1, padding=1)(F)              │
│   M = Mean(AP - F, dim=1, keepdim=True)  # channel mean    │
│   w = Sigmoid(M)                                            │
│   F_tilde = w * F                                           │
├─────────────────────────────────────────────────────────────┤
│ Dense connections: each conv block receives                 │
│ [F, F_tilde, out_block1, out_block2, ...]                   │
│ 4 conv blocks, each: Conv3x3 → BN → ReLU                    │
└─────────────────────────────────────────────────────────────┘
```

### 4.2 RWSC-Fusion Module (Paper Fig 5, Eq 7-9)

```
RWSC-Fusion Module:
┌─────────────────────────────────────────────────────────────┐
│ Inputs: Ff (C×H×W), Fb (C×H×W), M (1×H×W) auxiliary mask  │
├─────────────────────────────────────────────────────────────┤
│ 1. Joint Conv: Ffb = Conv3x3(Concat[Ff, Fb])               │
│ 2. Mask AvgPool: Ffb_m = AvgPool(Ffb, kernel=M)  # masked  │
│ 3. Deviation: Ffb_d = Ffb - Ffb_m                          │
│ 4. Two convs on Ffb_d → γ_fb, β_fb  (C×H×W each)          │
│ 5. Same on Fb alone → γ_b, β_b                             │
│ 6. Complementary mask M+ = 1 - M                            │
│ 7. Region-wise merge:                                       │
│    γ_c = M+ ⊙ γ_fb + (1-M+) ⊙ γ_b                          │
│    β_c = M+ ⊙ β_fb + (1-M+) ⊙ β_b                          │
│ 8. Region-adaptive norm (Eq 7 style):                       │
│    F_fused = γ_c * (Ffb - μ_fb)/σ_fb + β_c                 │
└─────────────────────────────────────────────────────────────┘
```

### 4.3 Loss Functions (Paper Sec 3.3, Eq 15-18)

```
L_LL = 1 - [log(ℓ(If, Ifb, w1)) + log(ℓ(Ib, Ifb, w2))]
  ℓ(x,y,w) = 2μxμy + ε / (μx^w + μy^w + ε)
  w1, w2 per RGB channel, sum to 2

L_CSD = 1 - 0.5 * [CC(Df, 1-Sf) + CC(Db, 1-Sb)]
  Db = 1 - Sfb / (1 - Sf)
  Df = 1 - Sfb / (1 - Sb)
  S = saturation component

L_recon = ||If - If'||_1 + ||Ib - Ib'||_1

L_total = L_LL + L_CSD + L_recon
```

## 5. Evaluation Metrics (Paper Sec 4.4)

```
QE (Quality Enhancement)       - Entropy-based quality
Qabf (Quality of Fusion)       - Edge preservation metric
EI (Edge Information)          - Edge preservation index
PSNR                           - Peak SNR (non-overlap / overlap regions)
```

## 6. Deployment Architecture

```
docker-compose.yml:
  services:
    postgres:       # Job metadata, users
    redis:          # Celery broker
    minio:          # Object storage
    frontend:       # React + Nginx
    backend:        # FastAPI
    celery_worker:  # GPU workers (scale=GPU count)
    inference_api:  # Optional TorchServe/FastAPI for direct inference
    prometheus:     # Metrics
    grafana:        # Dashboards

Kubernetes (production):
  - Deployment: backend, frontend, workers (GPU node pool)
  - StatefulSet: postgres, redis, minio
  - Ingress: TLS termination
  - HPA: Scale workers by queue depth
```

## 7. Implementation Sequence (Strict Order)

```
Phase 1: Model Reproduction (Paper-Faithful)
  1.1 EA-Dense Block implementation (exact Fig 3)
  1.2 RWSC-Fusion Module (exact Fig 5, Eq 7-9)
  1.3 Full Network (Encoder-EA-Dense-RWSC-Decoder)
  1.4 Loss Functions (exact Eq 15-18)
  1.5 Training script (12k pairs, 256x256, activation-map padding)
  1.6 Validation on paper metrics (QE, Qabf, EI, PSNR)

Phase 2: Inference Service
  2.1 TorchScript/ONNX export
  2.2 FastAPI inference endpoint
  2.3 Preprocessing (paper protocol: 256x256, mask handling)
  2.4 Postprocessing (clip, color convert)
  2.5 Metrics computation (QE, Qabf, EI, PSNR)

Phase 3: Backend API
  3.1 FastAPI + Celery + Redis + PostgreSQL
  3.2 Job queue, auth, storage (MinIO)
  3.3 Fusion endpoints (single + batch)
  3.4 Metrics & annotation endpoints

Phase 4: Frontend
  4.1 React + Vite + TypeScript setup
  4.2 Image upload + canvas mask editor
  4.3 Threat placement (drag/scale/rotate)
  4.4 Result viewer + attention overlays
  4.5 Batch upload + results download

Phase 5: Deployment & Validation
  5.1 Docker Compose for local dev
  5.2 K8s manifests for GPU cluster
  5.3 Paper metric validation on real X-ray data
  5.4 YOLOv4 detection validation (paper Sec 4.6)
```

## 8. Paper Compliance Checklist

| Paper Component | Implementation Status |
|----------------|----------------------|
| EA-Dense Block (Fig 3) | ☐ |
| RWSC-Fusion (Fig 5, Eq 7-9) | ☐ |
| L_LL Loss (Eq 15) | ☐ |
| L_CSD Loss (Eq 16-17) | ☐ |
| L_recon Loss (Eq 18) | ☐ |
| L_total = L_LL + L_CSD + L_recon | ☐ |
| Training: 12k pairs, 256×256 | ☐ |
| Activation-map padding | ☐ |
| Inference: 256×256 forward | ☐ |
| Metrics: QE, Qabf, EI, PSNR | ☐ |
| YOLOv4 detection eval (Sec 4.6) | ☐ |
| Ablation: EA module, RWSC, losses | ☐ |
| Comparison: U2Fusion, nGAN, DeepFuse, MEFNet | ☐ |

## 9. Directory Structure Summary

```
RWSC/
├── architecture/
│   └── ARCHITECTURE_PLAN.md       # This file
├── docs/
│   ├── API_SPEC.md                # OpenAPI spec
│   ├── MODEL_DOCS.md              # Model architecture docs
│   ├── TRAINING_GUIDE.md          # Training reproduction guide
│   ├── DEPLOYMENT_GUIDE.md        # Docker/K8s deployment
│   └── PAPER_COMPLIANCE.md        # Paper compliance checklist
├── frontend/                      # React + Vite + TS
├── backend/                       # FastAPI + Celery
├── model/                         # PyTorch model + training
│   ├── rwsc_fusion/
│   ├── inference_server/
│   └── training/
├── scripts/
│   ├── prepare_data/
│   ├── training/
│   └── evaluation/
├── deployment/
│   ├── docker-compose.yml
│   ├── kubernetes/
│   └── Dockerfile.*
└── README.md
```

## 10. Next Steps

1. Create `RWSC/model/rwsc_fusion/network.py` with exact paper architecture
2. Create `RWSC/model/rwsc_fusion/losses.py` with exact paper losses
3. Create `RWSC/scripts/prepare_data/generate_pairs.py` for paper data protocol
4. Create `RWSC/backend/app/workers/fusion_worker.py` for inference
5. Create `RWSC/frontend/src/components/MaskEditor.tsx` for mask editing
6. Create `RWSC/deployment/docker-compose.yml` for local dev
