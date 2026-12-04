"""FastAPI backend for X-CAD Threat Colorization."""
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, UnidentifiedImageError
from scipy import ndimage
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel

# Use the same model, Lab conversion and ROI packing as the audited demo.
import sys
ROOT = Path(os.environ.get('XCAD_ROOT', Path(__file__).resolve().parents[2])).resolve()
sys.path.insert(0, str(ROOT / 'src'))
from threat_colorization.model import RegionUNet
from threat_colorization.cli import infer as infer_foreground


def infer(model, rgb, mask, size, device):
    foreground, meta = infer_foreground(model, rgb, mask, size, device)
    result = rgb.copy()
    result[mask] = foreground[mask]
    return result, meta


def cleaned_ct_mask(rgb):
    """Exact stcray_v1 foreground extraction, including component connectivity."""
    gray = rgb.astype(np.float32).mean(2)
    corners = np.array([gray[0, 0], gray[0, -1], gray[-1, 0], gray[-1, -1]])
    labels, count = ndimage.label(np.abs(gray - np.median(corners)) > 18)
    if not count:
        raise ValueError('Empty CT foreground; upload a binary threat mask.')
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == sizes.argmax()


# Global model cache
MODEL_CACHE = {}
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Paths
ROOT = Path(os.environ.get('XCAD_ROOT', Path(__file__).resolve().parents[2])).resolve()
MODEL_PATH = ROOT / 'models' / 'stcray_pretrain_best.pt'
MODEL_REGISTRY = json.loads(Path(__file__).with_name('model_registry.json').read_text())
DEFAULT_MODEL = 'pocket_knife_fresh_42'


def load_model(checkpoint_path: Path, device: torch.device):
    """Load the RegionUNet model from checkpoint."""
    cache_key = str(checkpoint_path)
    if cache_key in MODEL_CACHE:
        return MODEL_CACHE[cache_key]
    
    for spec in MODEL_REGISTRY.values():
        if checkpoint_path == ROOT / spec['checkpoint']:
            if hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() != spec['sha256']:
                raise ValueError('Checkpoint does not match the audited gallery SHA-256')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    config = checkpoint['config']
    model = RegionUNet(config['base_channels']).to(device)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.eval()
    MODEL_CACHE[cache_key] = (model, config)
    return model, config


def array_to_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format='PNG')
    return buffer.getvalue()


# Pydantic models
class ColorizeRequest(BaseModel):
    model_type: str = DEFAULT_MODEL  # pretrained, scratch, transfer
    use_auto_mask: bool = True


class ColorizeResponse(BaseModel):
    success: bool
    message: str
    colorized_image: Optional[str] = None  # base64 encoded
    metadata: Optional[dict] = None


# FastAPI app
app = FastAPI(
    title="X-CAD Threat Colorization API",
    description="API for colorizing X-ray threat images using RegionUNet",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.environ.get(
        'CORS_ORIGINS', 'http://localhost:3000,http://127.0.0.1:3000'
    ).split(',') if origin.strip()],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {
        "name": "X-CAD Threat Colorization API",
        "version": "1.0.0",
        "status": "running",
        "device": str(DEVICE),
        "model_loaded": len(MODEL_CACHE) > 0
    }


@app.get("/health")
async def health():
    return {"status": "healthy", "device": str(DEVICE)}


@app.get("/models")
async def list_models():
    """List available models."""
    models = {key: {**spec, 'checkpoint': str(ROOT / spec['checkpoint']),
                    'available': (ROOT / spec['checkpoint']).is_file()}
              for key, spec in MODEL_REGISTRY.items()}
    models['pretrained'] = {
        'name': 'STCray only - generic baseline',
        'description': 'Source pretraining only; not the recommended knife/wrench specialist.',
        'checkpoint': str(MODEL_PATH), 'available': MODEL_PATH.is_file(),
        'recommended': False,
    }
    # Retain the older knife run as an explicitly labelled comparison option.
    legacy = ROOT / 'outputs/knife_finetune/best.pt'
    models['knife_finetune'] = {
        'name': 'Knife - earlier final-folder fine-tune',
        'description': 'Earlier knife experiment; not the audited gallery default.',
        'checkpoint': str(legacy), 'available': legacy.is_file(),
        'threat': 'knife', 'recommended': False,
    }
    return {'models': models, 'default': DEFAULT_MODEL,
            'defaults_by_threat': {'knife': 'pocket_knife_fresh_42', 'wrench': 'wrench_transfer_42'}}


MAX_UPLOAD_BYTES = 50 * 1024 * 1024


async def read_upload(upload, mode):
    contents = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image exceeds the 50MB upload limit")
    try:
        with Image.open(io.BytesIO(contents)) as image:
            return np.asarray(image.convert(mode)).copy()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, "Upload must be a valid image") from exc


async def run_colorization(image, mask, model_type, use_auto_mask, threat=None):
    catalog = (await list_models())["models"]
    if model_type not in catalog or not catalog[model_type]["available"]:
        raise HTTPException(404, "Selected model is unavailable")
    if threat is not None and threat not in {'knife', 'wrench'}:
        raise HTTPException(400, 'Unknown threat')
    model_threat = catalog[model_type].get('threat')
    if threat and model_threat and threat != model_threat:
        raise HTTPException(400, 'Selected model does not match the threat. Select its specialist and run again.')
    rgb = await read_upload(image, "RGB")
    if mask is not None:
        mask_array = await read_upload(mask, "L")
        if mask_array.shape != rgb.shape[:2] or not np.isin(mask_array, [0, 255]).all():
            raise HTTPException(400, "Mask must be 0/255 binary with same dimensions as image")
        mask_bool = mask_array == 255
    elif use_auto_mask:
        try:
            mask_bool = await run_in_threadpool(cleaned_ct_mask, rgb)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
    else:
        raise HTTPException(400, "Either provide a mask or enable auto mask")
    if not mask_bool.any() or mask_bool.all():
        raise HTTPException(400, "Mask must contain both foreground and background")
    try:
        model, config = await run_in_threadpool(load_model, Path(catalog[model_type]["checkpoint"]), DEVICE)
        result, meta = await run_in_threadpool(infer, model, rgb, mask_bool, config['size'], DEVICE)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return result, {"model": model_type, "model_name": catalog[model_type]['name'], "threat": threat or model_threat,
                    "checkpoint": catalog[model_type]['checkpoint'],
                    "checkpoint_sha256": catalog[model_type].get('sha256'),
                    "preprocessing": "Audited tight ROI, mask-weighted resize, original luminance/background preserved",
                    "device": str(DEVICE), "input_shape": rgb.shape,
                    "mask_shape": mask_bool.shape, "roi": meta['box'], "config": config}


@app.post("/colorize", response_model=ColorizeResponse)
async def colorize(image: UploadFile = File(...), mask: Optional[UploadFile] = File(None),
                   model_type: str = Form(DEFAULT_MODEL), use_auto_mask: bool = Form(True), threat: Optional[str] = Form(None)):
    import base64
    result, metadata = await run_colorization(image, mask, model_type, use_auto_mask, threat)
    return ColorizeResponse(success=True, message="Colorization complete",
                            colorized_image=base64.b64encode(array_to_bytes(result)).decode('ascii'),
                            metadata=metadata)


@app.post("/colorize/file")
async def colorize_file(image: UploadFile = File(...), mask: Optional[UploadFile] = File(None),
                        model_type: str = Form(DEFAULT_MODEL), use_auto_mask: bool = Form(True), threat: Optional[str] = Form(None)):
    result, _ = await run_colorization(image, mask, model_type, use_auto_mask, threat)
    return StreamingResponse(io.BytesIO(array_to_bytes(result)), media_type="image/png",
                             headers={"Content-Disposition": 'attachment; filename="colorized.png"'})


def matching_sample_mask(image_path, mask_path):
    # The supplied paired masks belong to X-rays, not differently sized CT views.
    if not mask_path.is_file():
        return False
    with Image.open(image_path) as image, Image.open(mask_path) as mask:
        return image.size == mask.size


@app.get("/sample-images")
async def list_sample_images():
    """List available sample images for testing."""
    samples = {"ct": [], "xray": []}
    
    # CT samples
    ct_dir = ROOT / 'paired_data' / 'projections'
    if ct_dir.exists():
        curated_knife = json.loads(Path(__file__).with_name('knife_demo_samples.json').read_text())
        for example in curated_knife['samples']:
            img_path = ct_dir / example['filename']
            if not img_path.is_file():
                continue
            mask_path = ROOT / 'paired_data' / 'masks' / img_path.name
            samples["ct"].append({
                "id": img_path.stem,
                "threat": "knife",
                "image": f"/sample-image/ct/{img_path.name}",
                "mask": f"/sample-image/mask/{img_path.name}" if matching_sample_mask(img_path, mask_path) else None
            })
    
    # Local wrench CT views use auto masking, not the knife/X-ray masks.
    wrench_dir = ROOT / 'CT_Volumes' / 'wrench-images'
    curated = json.loads(Path(__file__).with_name('wrench_demo_samples.json').read_text())
    for example in curated['samples']:
        img_path = wrench_dir / example['filename']
        if not img_path.is_file():
            continue
        samples['ct'].append({
            'id': f'wrench-{img_path.stem}',
            'threat': 'wrench',
            'image': f'/sample-image/wrench/{img_path.name}',
            'mask': None,
        })

    # X-ray samples
    xray_dir = ROOT / 'paired_data' / 'xrays'
    if xray_dir.exists():
        for img_path in sorted(xray_dir.glob("*.png"))[:20]:
            mask_path = ROOT / 'paired_data' / 'masks' / img_path.name
            samples["xray"].append({
                "id": img_path.stem,
                "image": f"/sample-image/xray/{img_path.name}",
                "mask": f"/sample-image/mask/{img_path.name}" if matching_sample_mask(img_path, mask_path) else None
            })
    
    return samples


@app.get("/sample-image/{type}/{filename}")
async def get_sample_image(type: str, filename: str):
    """Serve a sample image."""
    if Path(filename).name != filename or "\\" in filename or filename in {".", ".."}:
        raise HTTPException(400, "Invalid filename")
    if type == "ct":
        path = ROOT / 'paired_data' / 'projections' / filename
    elif type == "wrench":
        path = ROOT / 'CT_Volumes' / 'wrench-images' / filename
    elif type == "xray":
        path = ROOT / 'paired_data' / 'xrays' / filename
    elif type == "mask":
        path = ROOT / 'paired_data' / 'masks' / filename
    else:
        raise HTTPException(404, "Invalid type")
    
    if not path.is_file():
        raise HTTPException(404, "Image not found")
    
    return FileResponse(path, media_type="image/png")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
