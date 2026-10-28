"""One durable local worker. Model remains loaded between requests."""
import json
import importlib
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

SOURCE = Path(os.environ.get('REGION_COLORIZATION_SOURCE', store.ROOT.parents[2] / 'threat_colorization')).resolve()
CHECKPOINT = Path(os.environ.get('COLORIZATION_CHECKPOINT', SOURCE / 'outputs/region_scratch_256_seed42/final.pt'))
SAM_CHECKPOINT = Path(os.environ.get('SAM_CHECKPOINT', SOURCE / 'weights/sam_vit_b_01ec64.pth'))
MODEL_ID = 'region_knife_52_epoch150'
_model = None
_config = None
_device = None
_helpers = None
_sam = None
_checkpoint_epoch = None


def region_helpers():
    global _helpers
    if _helpers is not None:
        return _helpers
    package_root = SOURCE / 'src'
    if not (package_root / 'threat_colorization' / 'cli.py').is_file():
        raise ValueError('Set REGION_COLORIZATION_SOURCE to the threat_colorization package directory.')
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))
    # run.py is now only a CLI entry point. Reuse the real package implementation.
    _helpers = importlib.import_module('threat_colorization.cli')
    return _helpers


def colorize(rgb, mask):
    global _model, _config, _device, _checkpoint_epoch
    helpers = region_helpers()
    import torch
    if _model is None:
        torch.set_num_threads(4)
        _device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
        if checkpoint.get('format') != 'region_lab_unet_v1':
            raise ValueError('Configure the region-trained U-Net checkpoint for this workspace.')
        _config = checkpoint['config']
        _checkpoint_epoch = checkpoint.get('epoch')
        _model = helpers.RegionUNet(_config['base_channels'])
        _model.load_state_dict(checkpoint['state_dict'], strict=True)
        _model.to(_device).eval()
    return helpers.infer(_model, rgb, mask >= 128, _config['size'], _device)[0]


def segment(rgb, box):
    global _sam
    import torch
    import cv2
    if _sam is None:
        from segment_anything import SamPredictor, sam_model_registry
        _sam = SamPredictor(sam_model_registry['vit_b'](checkpoint=str(SAM_CHECKPOINT)).to(
            'cuda' if torch.cuda.is_available() else 'cpu'))
    _sam.set_image(rgb)
    masks, scores, _ = _sam.predict(box=np.asarray(box, np.float32), multimask_output=True)
    mask = masks[int(np.argmax(scores))].astype(np.uint8)
    count, components, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count > 1:
        mask = (components == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))).astype(np.uint8)
    if not mask.any() or mask.all():
        raise ValueError('SAM could not isolate this threat. Adjust the box or use the correction brushes.')
    return mask * 255


def process(job):
    p = json.loads(job['payload'])
    identifier = job['id']
    out = store.directory(identifier)
    out.mkdir(exist_ok=True)
    if job['kind'] == 'segment':
        source = store.asset(p['asset_id'])
        rgb = np.asarray(Image.open(store.directory(source['id']) / 'normalized.png').convert('RGB'))
        mask = segment(rgb, p['box'])
        save_png(out / 'mask.png', mask)
        metadata = dict(id=identifier, role='mask', source_id=source['id'], width=source['width'],
                        height=source['height'], bounds=bounds(mask), method='sam_box',
                        mask_sha256=digest(out / 'mask.png'))
        store.put_asset(identifier, metadata)
        return metadata
    if job['kind'] == 'colorize':
        source = store.asset(p['asset_id'])
        src = store.directory(source['id'])
        rgb = np.asarray(Image.open(src / 'normalized.png').convert('RGB'))
        mask_asset = store.asset(p['mask_id'])
        mask = np.asarray(Image.open(store.directory(mask_asset['id']) / 'mask.png').convert('L'))
        result = colorize(rgb, mask)
        save_png(out / 'image.png', result)
        save_png(out / 'rgba.png', np.dstack([result, mask]))
        helpers = region_helpers()
        light = helpers.rgb_to_lab(rgb)
        light[..., 1:] = 0
        gray = np.rint(helpers.lab_to_rgb(light) * 255).astype(np.uint8)
        gray[mask < 128] = 255
        save_png(out / 'input.png', gray)
        preview(out / 'preview.png', result)
        metadata = dict(id=identifier, role='colorized', source_id=source['id'], width=source['width'],
                        height=source['height'], name='Colorized threat', checkpoint_sha256=digest(CHECKPOINT),
                        style='region_knife', model_id=MODEL_ID, device=str(_device),
                        mask_id=mask_asset['id'], mask_sha256=digest(store.directory(mask_asset['id']) / 'mask.png'),
                        training_images=_config.get('training_images'), model_format='region_lab_unet_v1',
                        preprocessing='tight ROI; mask-weighted resize; Lab L/50-1 and binary mask; a,b/128; white outside',
                        checkpoint_epoch=_checkpoint_epoch)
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
