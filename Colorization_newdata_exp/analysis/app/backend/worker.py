"""One durable local worker. Model remains loaded between requests."""
import json
import os
from pathlib import Path
import sys
import time
import traceback
import zipfile

import numpy as np
from PIL import Image
from . import store
from .imaging import bounds, composite, digest, preview, save_png

CHECKPOINT = Path(os.environ.get('COLORIZATION_CHECKPOINT', store.ROOT.parents[1] / 'outputs/knife_scratch_256_seed42/best.pt'))
SOURCE = Path(os.environ.get('COLORIZATION_SOURCE', store.ROOT.parents[2] / '2D_colorization'))
_model = None
_config = None
_device = None


def colorize(rgb):
    global _model, _config, _device
    if str(SOURCE) not in sys.path:
        sys.path.insert(0, str(SOURCE))
    import torch
    from colorization.learned_colors import load_checkpoint, infer_image
    if _model is None:
        torch.set_num_threads(4)
        _device = 'cuda' if torch.cuda.is_available() else 'cpu'
        _model, checkpoint = load_checkpoint(CHECKPOINT)
        _config = checkpoint['config']
        _model.to(_device).eval()
    if 'knife_xray' not in _config['styles']:
        raise ValueError('The configured checkpoint does not contain the knife_xray style.')
    return infer_image(_model, rgb, _config['size'], _config['styles'].index('knife_xray'), _device)


def process(job):
    p = json.loads(job['payload'])
    identifier = job['id']
    out = store.directory(identifier)
    out.mkdir(exist_ok=True)
    if job['kind'] == 'colorize':
        source = store.asset(p['asset_id'])
        src = store.directory(source['id'])
        rgb = np.asarray(Image.open(src / 'normalized.png').convert('RGB'))
        result = colorize(rgb)
        save_png(out / 'image.png', result)
        preview(out / 'preview.png', result)
        metadata = dict(id=identifier, role='colorized', source_id=source['id'], width=source['width'],
                        height=source['height'], name='Colorized threat', checkpoint_sha256=digest(CHECKPOINT),
                        style='knife_xray', device=_device)
        store.put_asset(identifier, metadata)
        return metadata
    color_asset = store.asset(p['color_id'])
    mask_asset = store.asset(p['mask_id'])
    bag_asset = store.asset(p['baggage_id'])
    color = np.asarray(Image.open(store.directory(color_asset['id']) / 'image.png').convert('RGB'))
    mask = np.asarray(Image.open(store.directory(mask_asset['id']) / 'mask.png').convert('L'))
    baggage = np.asarray(Image.open(store.directory(bag_asset['id']) / 'normalized.png').convert('RGB'))
    result, placed = composite(baggage, color, mask, p['transform'], p['mode'], p['strength'], p['softness'])
    save_png(out / 'image.png', result)
    preview(out / 'preview.png', result, 1536)
    save_png(out / 'mask.png', placed)
    x0, y0, x1, y1 = bounds(mask)
    save_png(out / 'cutout.png', np.dstack([color[y0:y1, x0:x1], mask[y0:y1, x0:x1]]))
    recipe = dict(schema_version=1, synthetic=True, compositor='linear_rgb_roi_v1',
                  checkpoint_sha256=color_asset['checkpoint_sha256'], style=color_asset['style'],
                  coordinate_system='canvas_edges_center_xy_clockwise_degrees',
                  baggage_sha256=digest(store.directory(bag_asset['id']) / 'normalized.png'),
                  threat_sha256=digest(store.directory(color_asset['source_id']) / 'normalized.png'),
                  mask_sha256=digest(store.directory(mask_asset['id']) / 'mask.png'),
                  colorized_sha256=digest(store.directory(color_asset['id']) / 'image.png'),
                  created=time.time(), **p)
    (out / 'recipe.json').write_text(json.dumps(recipe, indent=2), encoding='utf-8')
    with zipfile.ZipFile(out / 'project.zip', 'w', zipfile.ZIP_DEFLATED) as bundle:
        for filename in ('image.png', 'mask.png', 'cutout.png', 'recipe.json'):
            bundle.write(out / filename, filename)
        bundle.write(store.directory(bag_asset['id']) / 'normalized.png', 'baggage.png')
        bundle.write(store.directory(color_asset['id']) / 'image.png', 'colorized.png')
        bundle.write(store.directory(mask_asset['id']) / 'mask.png', 'source-mask.png')
    metadata = dict(id=identifier, role='render', width=bag_asset['width'], height=bag_asset['height'],
                    name='Synthetic composite', revision=p['revision'])
    store.put_asset(identifier, metadata)
    return metadata


def run():
    sys.dont_write_bytecode = True
    store.initialize()
    store.recover()
    while True:
        job = store.claim()
        if job is None:
            time.sleep(.15)
            continue
        try:
            store.finish(job['id'], result=process(job))
        except Exception as exc:
            traceback.print_exc()
            message = str(exc) if isinstance(exc, ValueError) else 'Processing failed. Check the server log and retry.'
            store.finish(job['id'], error=message)
