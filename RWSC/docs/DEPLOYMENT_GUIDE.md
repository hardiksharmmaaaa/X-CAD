# Deployment Guide

## Local Development (Docker Compose)

### Prerequisites
- Docker 24+ and Docker Compose v2+
- NVIDIA Container Toolkit (for GPU inference)
- 16GB+ RAM

### Quick Start

```bash
cd RWSC/deployment

# Place trained model checkpoint
mkdir -p ../model/checkpoints
cp /path/to/best_model.pth ../model/checkpoints/

# Start all services
docker compose up -d --build

# Check status
docker compose ps

# View logs
docker compose logs -f backend
docker compose logs -f celery_worker
```

### Services

| Service | Port | Description |
|---------|------|-------------|
| Frontend | 3000 | React UI |
| Backend API | 8000 | FastAPI REST |
| PostgreSQL | 5432 | Job metadata |
| Redis | 6379 | Celery broker |
| MinIO | 9000 | Image storage |
| MinIO Console | 9001 | Admin UI |
| Celery Worker | - | GPU inference |
| Celery Beat | - | Periodic tasks |

### Configuration

Copy `.env.example` to `.env` and adjust:

```bash
SECRET_KEY=generate-random-secret
DATABASE_URL=postgresql+psycopg://postgres:postgres@postgres:5432/rwsc_fusion
MODEL_PATH=/models/best_model.pth
MODEL_DEVICE=cuda  # or cpu
CORS_ORIGINS=["http://localhost:3000"]
```

## Production Deployment (Kubernetes)

### Prerequisites
- Kubernetes 1.25+ cluster with GPU nodes
- NVIDIA GPU Operator installed
- Ingress controller (nginx-ingress)
- cert-manager for TLS

### Deploy

```bash
cd RWSC/deployment/kubernetes

# Create namespace
kubectl create namespace rwsc-fusion

# Apply PVCs and Secrets
kubectl apply -f pvc-secrets.yaml -n rwsc-fusion

# Deploy infrastructure
kubectl apply -f infrastructure.yaml -n rwsc-fusion

# Deploy application
kubectl apply -f backend.yaml -n rwsc-fusion
kubectl apply -f worker.yaml -n rwsc-fusion
kubectl apply -f frontend.yaml -n rwsc-fusion

# Deploy ingress
kubectl apply -f ingress.yaml -n rwsc-fusion

# Monitor
kubectl get pods -n rwsc-fusion -w
kubectl logs -f deployment/rwsc-worker -n rwsc-fusion -c worker
```

### Horizontal Pod Autoscaling

```bash
kubectl autoscale deployment rwsc-worker \
    --cpu-percent=80 \
    --min=1 \
    --max=10 \
    -n rwsc-fusion
```

### GPU Worker Tuning

For GPU workers, set `CELERY_WORKER_CONCURRENCY=1` to ensure each worker claims a full GPU.

## Scaling Considerations

| Component | Scaling Strategy |
|-----------|-----------------|
| Frontend | Horizontal (stateless) |
| API Backend | Horizontal (stateless) |
| Celery Workers | Horizontal (1 per GPU) |
| PostgreSQL | Vertical or read replicas |
| Redis | Cluster mode for high throughput |
| MinIO | Distributed mode (erasure coding) |

## Monitoring

### Prometheus + Grafana

The deployment includes Prometheus metrics at `/metrics` (backend).

### Key Metrics

- `celery_task_runtime_seconds`: Inference latency
- `celery_queue_depth`: Current queue length
- `rwsc_inference_total`: Total inferences
- `rwsc_fusion_quality_*`: Quality metrics distribution

## Backup & Recovery

### Database
```bash
docker exec rwsc-postgres pg_dump -U postgres rwsc_fusion > backup.sql
```

### MinIO Data
```bash
mc mirror --watch local/rwsc-fusion backup-bucket/rwsc-fusion
```