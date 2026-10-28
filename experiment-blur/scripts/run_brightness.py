"""Brightness-calibration experiment: make the CT-projection foreground look as
bright as the training X-ray foreground, then colorize with the frozen U-Nets.

Test imagery is ONLY the PocketKnife2 CT volume (never used in training), so the
demonstration cannot be overfit. Training X-rays appear only as an appearance
reference (palette + thumbnails).

Two brightness layers are applied to each projection, both in L* (the exact
quantity the networks consume -- pack_region feeds L*/50-1, infer_image feeds L):
  1. exposure : per-view attenuation scale s chosen so the foreground median L*
                equals the training foreground median L* (auto-exposure).
  2. stretch  : full percentile (rank) transfer of the foreground L* onto the
                training foreground L* distribution (histogram matching).

Both then colorize with region_region_scratch_256_seed42_final.pt and
knife_scratch_256_seed42_best.pt. A third "orig" gray (the shared front-view
scale) is kept for comparison.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import rankdata
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
sys.path.insert(0, str(SCRIPTS))
import run_experiment as base  # reuse volume/projection/metric machinery
from threat_colorization.data import pack_region, read_image
from threat_colorization.cli import device_for
sys.path.insert(0, str(ROOT.parent / '2D_colorization'))
from colorization.learned_colors import infer_image, load_checkpoint

TRAIN_DIR = ROOT.parent / 'threat_colorization'
MASKS_DIR = TRAIN_DIR / 'masks'
KNIFE_XRAY = ROOT.parent / 'Colorization_newdata_exp' / 'knife-xray'
OUT = ROOT / 'outputs' / 'brightness'
PERCENTILES = np.linspace(0, 100, 401)


def train_foreground_L(mask):
    image = KNIFE_XRAY / f'{mask.stem}.jpg'
    rgb = read_image(image)
    m = np.asarray(Image.open(mask).convert('L'))
    if m.shape != rgb.shape[:2]:
        m = np.asarray(Image.open(mask).convert('L').resize((rgb.shape[1], rgb.shape[0])))
    m = m == 255
    return base.rgb_to_lab(rgb)[m].astype(np.float64)


def build_gray_lut():
    """L* for each display gray value 0..255 (monotone lookup + inverse)."""
    v = np.arange(256, dtype=np.uint8)
    lut = np.empty(256, np.float64)
    for i in range(256):
        lut[i] = float(base.rgb_to_lab(np.full((1, 1, 3), v[i], np.uint8))[0, 0, 0])
    return lut


def l_to_gray(lut, lab):
    return np.clip(np.searchsorted(lut, np.clip(lab, 0, 100)), 0, 255).astype(np.uint8)


def exposure_scale(integral, mask, target_median_L, lut, lo=0.0, hi=40.0, iters=48):
    def median_l(s):
        t = np.exp(-(s * integral).astype(np.float64))
        g = np.clip(np.rint(t * 255), 0, 255).astype(np.uint8)
        g = g[mask]
        return float(np.median(lut[g]))

    if median_l(lo) <= target_median_L or median_l(hi) >= target_median_L:
        return None, median_l(lo), median_l(hi)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if median_l(mid) < target_median_L:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi), median_l(lo), median_l(hi)


def percentile_match(lab_fg, train_q):
    ranks = (rankdata(lab_fg) - 0.5) / lab_fg.size * 100.0
    return np.interp(ranks, PERCENTILES, train_q)


def make_gray(img, mask, background=255):
    gray = np.full(mask.shape, background, np.uint8)
    if img.ndim == 2:
        gray[mask] = img[mask]
    else:
        gray[mask] = img
    return gray


def save_row(folder, names, arrays):
    folder.mkdir(parents=True, exist_ok=True)
    for name, arr in zip(names, arrays):
        Image.fromarray(arr).save(folder / name)


def grey_rgb(gray):
    return np.dstack([gray] * 3)


def main():
    ap = base.argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    args = ap.parse_args()
    device = device_for(args.device)
    torch.set_num_threads(4)

    for d in (OUT, OUT / 'views', OUT / 'results', OUT / 'training'):
        d.mkdir(parents=True, exist_ok=True)

    # ---- training reference (foreground Lab values over all 52 masks)
    all_v = np.concatenate([train_foreground_L(p)
                            for p in sorted(MASKS_DIR.glob('*.png'),
                                            key=lambda p: int(re.search(r'\d+', p.stem).group()))])
    all_l = all_v[:, 0]
    train_q = np.percentile(all_l, PERCENTILES)
    ref = dict(n=len(all_l), median_l=float(np.median(all_l)),
               median_gray=0, p10_p90_l=[float(np.percentile(all_l, 10)),
                                         float(np.percentile(all_l, 90))],
               mean_lab=all_v.mean(0).tolist())
    lut = build_gray_lut()
    ref['median_gray'] = int(l_to_gray(lut, ref['median_l']))
    print('training foreground L*: median', round(ref['median_l'], 1),
          ' p10-p90', [round(v, 1) for v in ref['p10_p90_l']], flush=True)

    # ---- volume / projections identical to run_experiment (shared scale -> 'orig')
    vol, vol_meta = base.load_volume()
    thr, occ = base.pick_threshold(vol)
    lo, hi, _ = base.foreground_box(vol, thr)
    z0, y0, x0 = [max(0, int(v) - 8) for v in lo]
    z1, y1, x1 = [int(v) + 9 for v in hi]
    cropped = np.ascontiguousarray(vol[z0:z1, y0:y1, x0:x1])
    mu, support, _ = base.to_attenuation(cropped, 'relative', background=0.0,
                                         scale=1.0, foreground_threshold=thr)
    del cropped
    projections = {}
    for view in base.VIEWS:
        kw = {} if all(a % 360 == 0 for a in view['angles']) else dict(output_step=2.0)
        integral, _, silhouette, geometry = base.project(mu, support, (1, 1, 1),
                                                         view['angles'], view['axis'], **kw)
        projections[view['id']] = dict(integral=integral, silhouette=silhouette, view=view)
    front = projections['x_front']
    shared = base.TARGET_A99 / float(np.percentile(front['integral'][front['silhouette']], 99))

    # ---- models (pretrained checkpoints only)
    region_ck = torch.load(base.REGION_CKPT, map_location='cpu', weights_only=True)
    region_model = base.RegionUNet(region_ck['config']['base_channels']).to(device).eval()
    region_model.load_state_dict(region_ck['state_dict'], strict=True)
    knife_model, knife_ck = load_checkpoint(base.KNIFE_CKPT)
    knife_model.to(device).eval()
    knife_style = knife_ck['config']['styles'].index('knife_xray')

    rows, views_meta = [], []
    for vid, p in projections.items():
        integral, silhouette = p['integral'], p['silhouette']
        viewdir = OUT / 'views' / vid
        viewdir.mkdir(parents=True, exist_ok=True)

        # original gray (shared front-view scale) and its mask
        t0 = np.exp(-(shared * integral).astype(np.float64)).astype(np.float32)
        gray0 = np.clip(np.rint(t0 * 255), 0, 255).astype(np.uint8)
        gray0[~silhouette] = 255
        mask = silhouette.copy() | (gray0 < 240)
        lab0 = base.rgb_to_lab(grey_rgb(gray0))[..., 0]
        Image.fromarray(gray0).save(viewdir / 'gray_orig.png')
        Image.fromarray(mask.astype(np.uint8) * 255).save(viewdir / 'mask.png')

        variants = {}

# 1) exposure: per-view absolute scale on the line integral matching median L*
        s, med_lo, med_hi = exposure_scale(integral, mask, ref['median_l'], lut)
        if s is not None:
            t = np.exp(-(s * integral).astype(np.float64)).astype(np.float32)
            g = np.clip(np.rint(t * 255), 0, 255).astype(np.uint8)
            variants['exposure'] = (make_gray(g, mask), s)
        else:
            variants['exposure'] = (None, None)
            print(f'{vid}: exposure no bracket ({med_lo:.1f}/{med_hi:.1f})', flush=True)

        # 2) stretch: percentile transfer in L* on the foreground
        if variants['exposure'][0] is not None:
            g = variants['exposure'][0]
        else:
            g = gray0.copy()
        lab = base.rgb_to_lab(grey_rgb(g))[..., 0]
        matched = percentile_match(lab[mask], train_q)
        gray_s = make_gray(l_to_gray(lut, matched), mask)
        variants['stretch'] = (gray_s, None)

        for name in ('orig', 'exposure', 'stretch'):
            g = gray0 if name == 'orig' else variants[name][0]
            if g is None:
                continue
            Image.fromarray(g).save(viewdir / f'gray_{name}.png')

        for variant, (g, s_used) in variants.items():
            if g is None:
                continue
            rgb = grey_rgb(g)
            inputs, _, meta = pack_region(rgb, mask, region_ck['config']['size'])
            result = base.region_colorize(region_model, inputs, rgb, mask,
                                          region_ck['config']['size'], device)
            knife = infer_image(knife_model, rgb, knife_ck['config']['size'], knife_style, device)
            for model, colored in (('region', result), ('knife', knife)):
                out = OUT / 'results' / f'{vid}__{model}__{variant}'
                out.mkdir(parents=True, exist_ok=True)
                Image.fromarray(colored).save(out / 'colorized_white.png')
                Image.fromarray(np.dstack([colored, mask.astype(np.uint8) * 255])).save(
                    out / 'colorized_rgba.png')
                Image.fromarray(g).save(out / 'input_gray.png')
                app = base.appearance(colored, mask)
                median_l = float(np.median(base.rgb_to_lab(colored)[..., 0][mask]))
                rows.append(dict(view=vid, model=model, variant=variant,
                                 scale=round(float(s_used), 4) if s_used else None,
                                 median_l=median_l, mask_pixels=int(mask.sum()), **app,
                                 de_ref=base.color_distance(app, ref)))
        views_meta.append(dict(view=vid, detector=list(gray0.shape),
                               note=p['view']['note'], shared_scale=round(float(shared), 4),
                               variants={k: (round(float(v[1]), 4) if v[1] else None)
                                         for k, v in variants.items()}))

    # ---- training thumbnails for the gallery (appearance reference only)
    samples = []
    for mask_path in sorted(MASKS_DIR.glob('*.png'),
                            key=lambda p: int(re.search(r'\d+', p.stem).group()))[:4]:
        image = KNIFE_XRAY / f'{mask_path.stem}.jpg'
        rgb = Image.open(image).convert('RGB')
        rgb.thumbnail((320, 320))
        m = np.asarray(Image.open(mask_path).convert('L').resize(rgb.size)) == 255
        overlay = np.array(rgb).copy()
        overlay[m] = [255, 64, 64]
        target = OUT / 'training' / f'{mask_path.stem}'
        target.mkdir(parents=True, exist_ok=True)
        rgb.save(target / 'xray.png')
        Image.fromarray(overlay).save(target / 'mask.png')
        samples.append(dict(stem=mask_path.stem,
                            xray=f'training/{mask_path.stem}/xray.png',
                            mask=f'training/{mask_path.stem}/mask.png'))

    result = dict(reference=ref, views=views_meta, rows=rows, samples=samples,
                  checkpoints=dict(region=str(base.REGION_CKPT.resolve()),
                                   knife=str(base.KNIFE_CKPT.resolve())))
    (OUT / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    write_report(result)
    print(f'Done: {OUT}', flush=True)


def write_report(o):
    ref = o['reference']
    md = ['# Brightness-calibration experiment', '',
          'Test imagery: PocketKnife2 CT projections only (never used in training). '
          'Training X-rays appear as appearance reference only.',
          '',
          f'Training foreground L*: median {ref["median_l"]:.1f} '
          f'(gray {ref["median_gray"]}), p10-p90 {ref["p10_p90_l"]}.',
          '',
          '| view | model | variant | scale | median L* | blue frac | mean Lab | dE(ref) |',
          '|---|---|---|---|---|---|---|---|']
    for r in o['rows']:
        s = f'{r["scale"]:.3f}' if r['scale'] is not None else '-'
        md.append(f'| {r["view"]} | {r["model"]} | {r["variant"]} | {s} | {r["median_l"]:.1f} | '
                  f'{r["blue_fraction"]:.3f} | L {r["mean_lab"][0]:.1f} a {r["mean_lab"][1]:+.1f} '
                  f'b {r["mean_lab"][2]:+.1f} | {r["de_ref"]:.1f} |')
    (OUT / 'report.md').write_text('\n'.join(md) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
