"""Experiment B / C blend: blurred CT transmission projections through the
frozen pocket-knife colorization U-Nets.

Inputs
    pocketknife-images/PocketKnife2.vol              raw float32 CT (GridSize 308 x 2186 x 2265)
    pocketknife-images/PocketKnife2.vgl              VGStudio project (geometry + units)
    threat_colorization/outputs/.../final.pt         region U-Net (52 knife regions)
    Colorization_newdata_exp/outputs/.../best.pt     whole-image knife U-Net

What it does
    1.  Read the volume as little-endian float32 ZYX (2265, 2186, 308).
    2.  Find the foreground bounding box, crop, convert to relative attenuation.
    3.  Generate parallel-beam transmission projections at several views.
    4.  Blur the brightness channel (model-space sigmas 0/0.5/1/2 at 256 and
        projection-space sigmas 0/1/2/4 at detector resolution) using a
        mask-normalized Gaussian, so background does not leak into the threat.
    5.  Colorize each variant with the frozen checkpoints (region + whole image).
    6.  Save colorized images, a metrics table, index.htm, and observations.md.

The projections are an appearance baseline (unit spacing, relative attenuation),
not calibrated scanner output. Numbers here describe appearance and stability,
not material identification or measured X-ray color accuracy.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
import torch

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
THREAT_PROJECT = PROJECT / 'threat_colorization'
sys.path.insert(0, str(THREAT_PROJECT / 'src'))
from threat_colorization.data import lab_to_rgb, pack_region, read_image, rgb_to_lab, resize_plane
from threat_colorization.model import RegionUNet
from threat_colorization.cli import device_for

sys.path.insert(0, str(ROOT.parent / '2D_colorization'))
from colorization.ct_projection import project, to_attenuation
from colorization.learned_colors import ColorUNet, load_checkpoint, pack_image, infer_image

VOLUME = PROJECT / 'pocketknife-images' / 'PocketKnife2.vol'
VGL = PROJECT / 'pocketknife-images' / 'PocketKnife2.vgl'
REGION_CKPT = THREAT_PROJECT / 'outputs' / 'region_scratch_256_seed42' / 'final.pt'
KNIFE_CKPT = PROJECT / 'Colorization_newdata_exp' / 'outputs' / 'knife_scratch_256_seed42' / 'best.pt'
TRAIN_DIR = THREAT_PROJECT
MASKS_DIR = TRAIN_DIR / 'masks'

MODEL_SPACE_SIGMAS = [0.0, 0.5, 1.0, 2.0]
PROJECTION_SPACE_SIGMAS = [0.0, 1.0, 2.0, 4.0]
TARGET_A99 = 3.0

VIEWS = [
    dict(id='x_front', axis='x', angles=(0, 0, 0), note='parallel rays along X (308-voxel axis); face view'),
    dict(id='y_side', axis='y', angles=(0, 0, 0), note='parallel rays along Y; side view'),
    dict(id='z_top', axis='z', angles=(0, 0, 0), note='parallel rays along Z; top view'),
    dict(id='x_rot30', axis='x', angles=(0, 30, 0), note='X rays, plus 30 deg about Y'),
    dict(id='x_rot60', axis='x', angles=(0, 60, 0), note='X rays, plus 60 deg about Y'),
]


# ---------------------------------------------------------------- volume I/O
def grid_meta(vgl):
    xml = zlib.decompressobj(16 + 15).decompress(Path(vgl).read_bytes()).decode('utf-8', 'replace')
    dims = [int(x) for x in xml.split('<property name="GridSize" type="vector4">', 1)[1]
            .split('</vector4>', 1)[0].split('<vector4>', 1)[1].split()[:3]]
    marker = '<property name="DataMappingRawRange" type="floatpair">'
    floats = re.findall(r'-?\d+\.?\d*(?:[eE][+-]?\d+)?',
                        xml.split(marker, 1)[1].split('</floatpair>', 1)[0])
    return dims, [float(v) for v in floats[:2]]


def load_volume():
    dims, data_range = grid_meta(VGL)
    flat = np.memmap(VOLUME, dtype='<f4', mode='r')
    if flat.size != int(np.prod(dims)):
        raise ValueError(f'File holds {flat.size} floats; GridSize holds {np.prod(dims)}.')
    z, y, x = dims[2], dims[1], dims[0]      # X-fastest storage -> numpy ZYX
    return flat.reshape((z, y, x)), dict(grid_size=dims, numpy_shape_zyx=[z, y, x],
                                         data_mapping_raw_range=data_range)


def foreground_box(vol, thr, stride=6):
    sample = vol[::stride, ::stride, ::stride]
    hit = sample > thr
    if not hit.any():
        return None, float(np.mean(sample > thr * 0.25))
    zz, yy, xx = np.where(hit)
    lo = (np.array([zz.min(), yy.min(), xx.min()]) * stride)
    hi = (np.array([zz.max(), yy.max(), xx.max()]) * stride + stride)
    return lo, hi, float(hit.mean())


def pick_threshold(vol):
    sample = vol[::6, ::6, ::6]
    for thr in (0.02, 0.05, 0.1, 0.15):
        occ = float(np.mean(sample > thr))
        if 0.002 <= occ <= 0.08:
            return thr, occ
    raise ValueError(f'No threshold produces a knife-like occupancy (got {occ:.4f}).')


# ------------------------------------------------------------------- blur
def blur_inputs(inputs, sigma):
    """Mask-normalized Gaussian on the packed L channel (model 256-space)."""
    if not sigma:
        return inputs.copy()
    m = inputs[1].astype(np.float32)
    num = ndimage.gaussian_filter(np.where(m > 0.5, inputs[0], 0.0), sigma, truncate=3.0)
    den = ndimage.gaussian_filter(m, sigma, truncate=3.0)
    out = np.where(den > 1e-4, num / np.maximum(den, 1e-4), 1.0)
    out = np.where(m > 0.5, out, 1.0)
    packed = inputs.copy()
    packed[0] = out.astype(np.float32)
    return packed


def blur_gray(gray, mask, sigma):
    """Mask-normalized Gaussian on the projection gray image (native resolution)."""
    if not sigma:
        return gray.copy()
    m = mask.astype(np.float32)
    g = gray.astype(np.float32) / 255.0
    num = ndimage.gaussian_filter(g * m, sigma, truncate=3.0)
    den = ndimage.gaussian_filter(m, sigma, truncate=3.0)
    out = np.where(den > 1e-4, num / np.maximum(den, 1e-4), 1.0)
    out = np.where(m > 0.5, out, 1.0)
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- region U-Net
def region_colorize(model, inputs, rgb, mask, size, device):
    """Mirror of threat_colorization.cli.infer, but inputs are pre-packed
    so the blurred L channel reaches the network unchanged."""
    left, top, w, h = pack_region(rgb, mask, size)[2]['packed']
    with torch.inference_mode():
        predicted = model(torch.from_numpy(inputs)[None].to(device))[0].cpu().numpy()
    support = inputs[1, top:top + h, left:left + w]
    ys, xs = np.where(mask)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    coverage = resize_plane(support, x1 - x0, y1 - y0)
    ab = np.stack([resize_plane(predicted[c, top:top + h, left:left + w] * support, x1 - x0, y1 - y0)
                   / np.maximum(coverage, 1e-8) for c in range(2)], axis=-1) * 128
    lab = rgb_to_lab(rgb[y0:y1, x0:x1])
    lab[..., 1:] = ab
    color = np.rint(lab_to_rgb(lab) * 255).astype(np.uint8)
    result = np.full_like(rgb, 255)
    local = mask[y0:y1, x0:x1]
    result[y0:y1, x0:x1][local] = color[local]
    return result


# ---------------------------------------------------------------- metrics
def hsv_blue_fraction(rgb, mask):
    h = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[mask]
    saturated = h[:, 1] >= 50
    if not saturated.any():
        return 0.0
    return float(np.mean(saturated & (h[:, 0] >= 95) & (h[:, 0] < 135)))


def mean_blue_rgb(rgb, mask):
    h = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[mask]
    sat = (h[:, 1] >= 50) & (h[:, 0] >= 95) & (h[:, 0] < 135)
    if not sat.any():
        return [None, None, None]
    return [round(float(v), 1) for v in rgb[mask][sat].mean(0).tolist()]


def appearance(rgb, mask):
    lab = rgb_to_lab(rgb)[mask].astype(np.float64)
    return dict(mean_lab=lab.mean(0).tolist(), mean_rgb=rgb[mask].mean(0).round(1).tolist(),
                blue_fraction=hsv_blue_fraction(rgb, mask), mean_blue_rgb=mean_blue_rgb(rgb, mask))


def color_distance(a, b, key='mean_lab'):
    da, db = a[key][1] - b[key][1], a[key][2] - b[key][2]
    return float(np.hypot(da, db))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    args = ap.parse_args()
    device = device_for(args.device)
    torch.set_num_threads(4)

    proj_dir = ROOT / 'outputs' / 'projections'
    res_dir = ROOT / 'outputs' / 'results'
    for d in (proj_dir, res_dir):
        d.mkdir(parents=True, exist_ok=True)

    # ---- volume
    vol, vol_meta = load_volume()
    thr, occ = pick_threshold(vol)
    lo, hi, _ = foreground_box(vol, thr)
    z0, y0, x0 = [int(v) for v in lo]
    z1, y1, x1 = [int(v) + 1 for v in hi]
    z0, y0, x0 = [max(0, v - 8) for v in (z0, y0, x0)]
    z1, y1, x1 = [v + 8 for v in (z1, y1, x1)]
    cropped = np.ascontiguousarray(vol[z0:z1, y0:y1, x0:x1])
    volume_report = dict(grid_size=vol_meta['grid_size'], numpy_shape_zyx=vol_meta['numpy_shape_zyx'],
                         data_mapping_raw_range=vol_meta['data_mapping_raw_range'],
                         threshold=thr, occupancy=occ, bbox=[[z0, y0, x0], [z1, y1, x1]],
                         bbox_shape_zyx=list(cropped.shape))

    mu, support, calibration = to_attenuation(cropped, 'relative', background=0.0,
                                              scale=1.0, foreground_threshold=thr)
    del cropped

    # ---- projections
    projections = {}
    for view in VIEWS:
        if all(a % 360 == 0 for a in view['angles']):
            integral, _, silhouette, geometry = project(mu, support, (1, 1, 1), view['angles'],
                                                        view['axis'])
        else:
            integral, _, silhouette, geometry = project(mu, support, (1, 1, 1), view['angles'],
                                                        view['axis'], output_step=2.0)
        projections[view['id']] = dict(integral=integral, silhouette=silhouette,
                                       geometry=geometry, view=view)

    # Scale so the primary front view has A ~= 3 at its foreground p99.
    front = projections['x_front']
    values = front['integral'][front['silhouette']]
    scale = TARGET_A99 / float(np.percentile(values, 99)) if values.size else 1.0

    saved_views = []
    for vid, p in projections.items():
        T = np.exp(-(scale * p['integral']).astype(np.float64)).astype(np.float32)
        gray = np.clip(np.rint(T * 255), 0, 255).astype(np.uint8)
        gray[~p['silhouette']] = 255
        mask = np.zeros_like(gray, bool)
        mask |= p['silhouette']
        mask |= gray < 240
        folder = proj_dir / vid
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.rint(T * 65535).astype(np.uint16)).save(folder / 'transmission16.png')
        Image.fromarray(gray).save(folder / 'grayscale.png')
        Image.fromarray(mask.astype(np.uint8) * 255).save(folder / 'mask.png')
        np.savez_compressed(folder / 'projection.npz', line_integral=p['integral'],
                            transmission=T, silhouette=p['silhouette'].astype(np.uint8))
        ys, xs = np.where(mask)
        meta = dict(view=vid, note=p['view']['note'], angles=p['view']['angles'],
                    projection_axis=p['view']['axis'], detector_shape=list(gray.shape),
                    bbox_xy=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                    aspect_ratio=float((xs.max() - xs.min() + 1) / max(1, ys.max() - ys.min() + 1)))
        saved_views.append(meta)
        print(f'projection {vid}: {meta["detector_shape"]}  A p99={float(np.percentile(scale*p["integral"][mask],99)):.3f}',
              flush=True)

    # ---- X-ray reference palette from the 52 training regions
    ref = dict(n=0, mean_lab=[50, 0, 0], mean_rgb=[128, 128, 128], blue_fraction=0.0,
               mean_blue_rgb=[None, None, None])
    per_image = []
    knife_xray = ROOT.parent / 'Colorization_newdata_exp' / 'knife-xray'
    for mask_path in sorted(MASKS_DIR.glob('*.png'), key=lambda p: int(re.search(r'\d+', p.stem).group())):
        image = knife_xray / f'{mask_path.stem}.jpg'
        if not image.is_file():
            continue
        rgb = read_image(image)
        mask = np.asarray(Image.open(mask_path).convert('L'))
        if mask.shape != rgb.shape[:2]:
            mask = np.asarray(Image.open(mask_path).convert('L').resize((rgb.shape[1], rgb.shape[0])))
        mask = mask == 255
        if not mask.any():
            continue
        per_image.append(appearance(rgb, mask))
    if per_image:
        ref = dict(n=len(per_image),
                   mean_lab=np.mean([a['mean_lab'] for a in per_image], axis=0).tolist(),
                   mean_rgb=np.round(np.mean([a['mean_rgb'] for a in per_image], axis=0), 1).tolist(),
                   blue_fraction=float(np.mean([a['blue_fraction'] for a in per_image])),
                   mean_blue_rgb=np.round(np.mean(
                       [a['mean_blue_rgb'] for a in per_image if a['mean_blue_rgb'][0] is not None], axis=0),
                       1).tolist() if any(a['mean_blue_rgb'][0] is not None for a in per_image) else [None] * 3)
    print('reference', ref, flush=True)

    # ---- models
    region_ck = torch.load(REGION_CKPT, map_location='cpu', weights_only=True)
    region_model = RegionUNet(region_ck['config']['base_channels']).to(device).eval()
    region_model.load_state_dict(region_ck['state_dict'], strict=True)
    knife_model, knife_ck = load_checkpoint(KNIFE_CKPT)
    knife_model.to(device).eval()
    knife_style = knife_ck['config']['styles'].index('knife_xray')

    rows = []
    for vid, p in projections.items():
        T = np.exp(-(scale * p['integral']).astype(np.float64)).astype(np.float32)
        gray = np.clip(np.rint(T * 255), 0, 255).astype(np.uint8)
        gray[~p['silhouette']] = 255
        mask = p['silhouette'].copy()
        mask |= gray < 240
        rgb = np.dstack([gray] * 3)
        inputs, _, meta = pack_region(rgb, mask, region_ck['config']['size'])
        grid = []
        for sigma in MODEL_SPACE_SIGMAS:
            grid.append(('model', sigma, blur_inputs(inputs, sigma)))
        for sigma in PROJECTION_SPACE_SIGMAS[1:]:
            blurred = blur_gray(gray, mask, sigma)
            grid.append(('projection', sigma, pack_region(np.dstack([blurred] * 3), mask,
                                                          region_ck['config']['size'])[0]))
        for blur_type, sigma, packed in grid:
            result = region_colorize(region_model, packed, rgb, mask, region_ck['config']['size'], device)
            app = appearance(result, mask)
            sigma_key = f'{sigma:g}'.replace('.', 'p')
            out = res_dir / f'{vid}__region__{blur_type}__s{sigma_key}'
            out.mkdir(parents=True, exist_ok=True)
            Image.fromarray(result).save(out / 'colorized_white.png')
            Image.fromarray(np.dstack([result, mask.astype(np.uint8) * 255])).save(out / 'colorized_rgba.png')
            lab = np.zeros((*packed.shape[1:], 3), np.float32)
            lab[..., 0] = np.clip((packed[0] + 1) * 50, 0, 100)
            packed_preview = np.rint(lab_to_rgb(lab) * 255).astype(np.uint8)
            Image.fromarray(packed_preview).save(out / 'blurred_input.png')
            rows.append(dict(view=vid, model='region', blur_type=blur_type, sigma=sigma,
                             mask_pixels=int(mask.sum()), **app,
                             de_ref=color_distance(app, ref)))

    for vid in ('x_front',):
        p = projections[vid]
        T = np.exp(-(scale * p['integral']).astype(np.float64)).astype(np.float32)
        gray = np.clip(np.rint(T * 255), 0, 255).astype(np.uint8)
        gray[~p['silhouette']] = 255
        mask = p['silhouette'].copy() | (gray < 240)
        rgb = np.dstack([gray] * 3)
        for sigma in PROJECTION_SPACE_SIGMAS:
            g = blur_gray(gray, mask, sigma)
            colored = infer_image(knife_model, np.dstack([g] * 3), knife_ck['config']['size'],
                                  knife_style, device)
            app = appearance(colored, mask)
            sigma_key = f'{sigma:g}'.replace('.', 'p')
            out = res_dir / f'{vid}__knife__projection__s{sigma_key}'
            out.mkdir(parents=True, exist_ok=True)
            Image.fromarray(colored).save(out / 'colorized_white.png')
            Image.fromarray(np.dstack([colored, mask.astype(np.uint8) * 255])).save(out / 'colorized_rgba.png')
            rows.append(dict(view=vid, model='knife', blur_type='projection', sigma=sigma,
                             mask_pixels=int(mask.sum()), **app, de_ref=color_distance(app, ref)))

    observations = dict(volume=volume_report, reference=ref, rows=rows,
                        model_space_sigmas=MODEL_SPACE_SIGMAS,
                        projection_space_sigmas=PROJECTION_SPACE_SIGMAS,
                        projections=saved_views, scale=float(scale),
                        checkpoints=dict(region=str(REGION_CKPT.resolve()),
                                         knife=str(KNIFE_CKPT.resolve())))
    (ROOT / 'outputs' / 'metrics.json').write_text(json.dumps(observations, indent=2) + '\n', encoding='utf-8')
    print(f'Done: {res_dir}')


if __name__ == '__main__':
    main()
