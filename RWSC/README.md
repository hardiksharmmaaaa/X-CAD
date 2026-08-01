# RWSC-Fusion

Region-Wise Style-Controlled Fusion Network for Prohibited X-ray Security Image Synthesis

**Paper-faithful implementation.** No diffusion models, no adversarial training, no extra perceptual losses.

## Architecture

```
┌─────────┐    ┌────────────┐    ┌─────────────┐    ┌───────────┐
│ Frontend │───▶│ API (FastAPI) ──▶│ Celery + Redis │───▶│ Inference  │
│ (React)  │    │            │    │             │    │ (PyTorch) │
└─────────┘    └────────────┘    └─────────────┘    └─────┬─────┘
                                                           │
                    ┌──────────┐    ┌──────────┐          │
                    │ MinIO    │    │ PostgreSQL│◀─────────┘
                    │ (Images) │    │ (Jobs)   │
                    └──────────┘    └──────────┘
```

## Directory Structure

```
RWSC/
├── model/               # PyTorch model (EA-Dense + RWSC-Fusion)
│   ├── rwsc_fusion/     # Network, losses, metrics, inference
│   ├── inference_server/# FastAPI inference endpoint
│   ├── training/        # Training scripts
│   └── checkpoints/     # Model weights
├── backend/             # FastAPI + Celery + MinIO
│   └── app/             # API routes, workers, models
├── frontend/            # React + TypeScript + Vite
│   └── src/             # Components, hooks, pages
├── deployment/          # Docker Compose, K8s, nginx
├── scripts/             # Data prep, training, evaluation
├── docs/                # API spec, model docs, guides
└── architecture/        # Architecture plan
```

## Quick Start

### 1. Prerequisites

- Python 3.10+, Node 20+, Docker + Compose
- GPU with CUDA 11.8+ (for training)

### 2. Install

```bash
cd RWSC

# Model dependencies
pip install -r model/requirements.txt

# Backend dependencies
pip install -r backend/requirements.txt

# Frontend
cd frontend && npm install && cd ..
```

### 3. Generate Data (Paper Section 4.2 Protocol)

```bash
python scripts/prepare_data/generate_pairs.py \
    --baggage_dir /path/to/baggage \
    --item_dir /path/to/items \
    --output_dir data/processed \
    --num_pairs 12000
```

### 4. Train

```bash
python -m scripts.training.train_rwsc \
    --baggage_dir data/processed/baggage \
    --item_dir data/processed/threat \
    --pairs_file data/processed/pairs.json \
    --output_dir model/checkpoints
```

### 5. Run Inference

```bash
python -m rwsc_fusion.inference \
    --checkpoint model/checkpoints/best_model.pth \
    --If /path/to/threat.png \
    --Ib /path/to/baggage.png \
    --output composite.png
```

### 6. Start Web App

```bash
cd deployment && docker compose up -d
```

Open http://localhost:3000

## Key Modules (Paper-Faithful)

| Module | File | Paper Section |
|--------|------|---------------|
| Edge-Attention (EA) | `model/rwsc_fusion/network.py` | Fig 3, Eq 3-4 |
| EA-Dense Block | `model/rwsc_fusion/network.py` | Fig 3 |
| RWSC-Fusion Module | `model/rwsc_fusion/network.py` | Fig 5, Eq 7-9 |
| L_LL Loss | `model/rwsc_fusion/losses.py` | Eq 15 |
| L_CSD Loss | `model/rwsc_fusion/losses.py` | Eq 16-17 |
| L_recon + L_total | `model/rwsc_fusion/losses.py` | Eq 18 |
| Metrics (QE/Qabf/EI/PSNR) | `model/rwsc_fusion/metrics.py` | Sec 4.4 |

## Losses (Paper Eq 18)

```
L_total = L_LL + L_CSD + L_recon

L_LL  = 1 - [log ℓ(If, Ifb, w1) + log ℓ(Ib, Ifb, w2)]
L_CSD = 1 - 0.5[CC(Df, 1-Sf) + CC(Db, 1-Sb)]
L_recon = ||If - If'||_1 + ||Ib - Ib'||_1
```

## Training Protocol (Paper Section 4.2)

- 12,000 training pairs
- Baggage: 256×256 resize
- Threat: 256×256 white [255,255,255] padding
- Placement: activation-map guided
- Batch: 8, LR: 1e-4, Epochs: 100

## Evaluation (Paper Section 4.4)

- **QE**: Quality Enhancement
- **Qabf**: Quality of Fusion (edge preservation)
- **EI**: Edge Information
- **PSNR**: Peak SNR (overlap / non-overlap regions)

## Paper Compliance

See [docs/PAPER_COMPLIANCE.md](docs/PAPER_COMPLIANCE.md) for full tracking.

## Deployment

```bash
cd deployment

# Local
docker compose up -d

# Kubernetes
kubectl apply -f kubernetes/
```

## License

Research use only. For commercial use, contact the paper authors.