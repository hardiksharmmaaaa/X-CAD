from contextlib import asynccontextmanager
from io import BytesIO
import multiprocessing
import os
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from . import store
from .imaging import MAX_BYTES, bounds, candidate_mask, decode, digest, preview, save_png
from .worker import CHECKPOINT, run


@asynccontextmanager
async def lifespan(app):
    store.initialize()
    worker = None
    if os.environ.get('BAGGAGE_NO_WORKER') != '1':
        worker = multiprocessing.get_context('spawn').Process(target=run, daemon=True)
        worker.start()
    app.state.worker = worker
    yield
    if worker:
        worker.terminate()
        worker.join(timeout=5)


app = FastAPI(title='Baggage Studio', lifespan=lifespan)


@app.middleware('http')
async def local_requests(request, call_next):
    origin = request.headers.get('origin')
    if origin and origin not in {'http://127.0.0.1:8000', 'http://localhost:8000',
                                  'http://127.0.0.1:5173', 'http://localhost:5173'}:
        return JSONResponse(status_code=403, content={'detail': 'Use the local Baggage Studio page.'})
    if int(request.headers.get('content-length', '0')) > MAX_BYTES + 1024 * 1024:
        return JSONResponse(status_code=413, content={'detail': 'Upload exceeds the 20 MB image limit.'})
    return await call_next(request)


@app.exception_handler(ValueError)
async def value_error(request, exc):
    return JSONResponse(status_code=422, content={'detail': str(exc)})


@app.get('/api/health')
def health():
    worker = getattr(app.state, 'worker', None)
    return dict(ready=CHECKPOINT.is_file() and bool(worker and worker.is_alive()),
                model='Knife X-ray U-Net', style='knife_xray', local=True)


@app.post('/api/assets')
def upload(role: Literal['threat', 'baggage'] = Form(...), file: UploadFile = File(...)):
    data = file.file.read(MAX_BYTES + 1)
    rgb, alpha = decode(data)
    identifier = store.new_id()
    folder = store.directory(identifier)
    folder.mkdir()
    (folder / 'original.bin').write_bytes(data)
    save_png(folder / 'normalized.png', rgb)
    preview(folder / 'preview.png', rgb)
    metadata = dict(id=identifier, role=role, name=(file.filename or 'image')[:180],
                    width=rgb.shape[1], height=rgb.shape[0], has_alpha=alpha is not None)
    store.put_asset(identifier, metadata)
    if role == 'threat':
        mask = alpha if alpha is not None else candidate_mask(rgb)
        if not np.any(mask):
            mask = np.full(rgb.shape[:2], 255, np.uint8)
        metadata['mask'] = make_mask(identifier, mask)
    return metadata


def make_mask(source_id, mask):
    bbox = bounds(mask)
    identifier = store.new_id()
    folder = store.directory(identifier)
    folder.mkdir()
    save_png(folder / 'mask.png', mask)
    metadata = dict(id=identifier, role='mask', source_id=source_id, bounds=bbox,
                    width=mask.shape[1], height=mask.shape[0])
    store.put_asset(identifier, metadata)
    return metadata


@app.post('/api/masks')
def update_mask(source_id: str = Form(...), method: str = Form('auto'), file: UploadFile = File(None)):
    source = store.asset(source_id)
    if source['role'] != 'threat':
        raise ValueError('Choose a threat image for the cutout.')
    if file:
        data = file.file.read(MAX_BYTES + 1)
        rgb, _ = decode(data)
        if rgb.shape[:2] != (source['height'], source['width']):
            raise ValueError('Cutout dimensions must match the threat image.')
        mask = rgb[..., 0]
    else:
        if method not in ('auto', 'white', 'black', 'grabcut', 'full'):
            raise ValueError('Unknown cutout method.')
        rgb = np.asarray(Image.open(store.directory(source_id) / 'normalized.png').convert('RGB'))
        mask = candidate_mask(rgb, method)
    return make_mask(source_id, mask)


class ColorRequest(BaseModel):
    asset_id: str


@app.post('/api/colorizations', status_code=202)
def colorize(body: ColorRequest):
    source = store.asset(body.asset_id)
    if source['role'] != 'threat':
        raise ValueError('Choose a threat image to colorize.')
    # Reuse successful output, including across reloads, without loading the model again.
    with store.connection() as db:
        import json
        for row in db.execute("SELECT id,data FROM assets WHERE json_extract(data,'$.role')='colorized'"):
            cached = json.loads(row['data'])
            if cached['source_id'] == source['id'] and cached['checkpoint_sha256'] == digest(CHECKPOINT):
                return store.get_job(cached['id'])
    return store.new_job('colorize', body.model_dump())


class Transform(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra='forbid')
    x: float = Field(ge=0, le=8192)
    y: float = Field(ge=0, le=8192)
    scale: float = Field(gt=0, le=100)
    rotation: float = Field(ge=-180, le=180)


class RenderRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra='forbid')
    color_id: str
    baggage_id: str
    mask_id: str
    transform: Transform
    mode: Literal['xray', 'overlay'] = 'xray'
    strength: float = Field(default=1, ge=0, le=1)
    softness: float = Field(default=1, ge=0, le=3)
    revision: int = Field(ge=0)


@app.post('/api/renders', status_code=202)
def render(body: RenderRequest):
    color = store.asset(body.color_id)
    mask = store.asset(body.mask_id)
    baggage = store.asset(body.baggage_id)
    if color['role'] != 'colorized' or mask['role'] != 'mask' or baggage['role'] != 'baggage':
        raise ValueError('Invalid source types for this composition.')
    if color['source_id'] != mask['source_id']:
        raise ValueError('The cutout belongs to a different threat image.')
    return store.new_job('render', body.model_dump())


@app.get('/api/jobs/{identifier}')
def job(identifier: str):
    return store.get_job(identifier)


@app.get('/api/assets/{identifier}/{filename}')
def content(identifier: str, filename: str):
    asset = store.asset(identifier)
    allowed = {'preview.png', 'normalized.png'} if asset['role'] in ('threat', 'baggage') else (
        {'mask.png'} if asset['role'] == 'mask' else {'preview.png', 'image.png'})
    if asset['role'] == 'render':
        allowed |= {'mask.png', 'cutout.png', 'recipe.json', 'project.zip'}
    if filename not in allowed:
        raise HTTPException(404, 'Artifact not found.')
    path = store.directory(identifier) / filename
    if not path.is_file():
        raise HTTPException(404, 'Artifact not ready.')
    download = filename in ('project.zip', 'recipe.json', 'image.png')
    return FileResponse(path, filename=f'baggage-{identifier[:8]}.{filename.split(".")[-1]}' if download else None)


dist = store.ROOT / 'dist'
if dist.exists():
    app.mount('/', StaticFiles(directory=dist, html=True), name='frontend')
