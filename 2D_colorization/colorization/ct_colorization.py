"""Inspect scalar TIFF volumes, project them, and export reproducible false color.

Colors use an attenuation-weighted CT-value proxy, NOT material identification.
Run: python run.py project --data Data/CT_input
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from . import PROJECT_ROOT as ROOT
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tifffile

from .ct_projection import load_volume, to_attenuation, project, save_projection

VIEWS = [(0, 0, 0), (0, 30, 0), (0, 60, 0), (0, 90, 0), (0, 120, 0), (20, 45, 15)]
PROXY_ANCHORS = [0.1, 0.5, 1.5]
PALETTE = [[235, 135, 35], [65, 160, 85], [45, 70, 175]]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def inspect_data(data_dir):
    """Inventory every image without pretending TIFF resolution tags give mm."""
    data_dir = Path(data_dir)
    report = {'volumes': [], 'reference_images': [], 'other_files': []}
    for path in sorted(data_dir.rglob('*')):
        if not path.is_file():
            continue
        relative = path.relative_to(data_dir).as_posix()
        if path.suffix.lower() in ('.tif', '.tiff'):
            volume, info = load_volume(path)
            with tifffile.TiffFile(path) as tif:
                tags = tif.pages[0].tags
                info['tiff_metadata'] = {name: str(tags[name].value) for name in
                    ('ImageDescription', 'Software', 'XResolution', 'YResolution', 'ResolutionUnit')
                    if name in tags}
            info.update(relative_path=relative, bytes=path.stat().st_size,
                        negative_voxels=int(np.count_nonzero(volume < 0)),
                        fraction_above_0_1=float(np.mean(volume > 0.1)),
                        percentiles_extended=dict(zip(['p0','p1','p50','p90','p95','p99','p99_9','p100'],
                            map(float, np.percentile(volume, [0,1,50,90,95,99,99.9,100])))),
                        spacing_status='unknown; TIFF unit NONE is not physical spacing',
                        units_status='unknown; no HU or attenuation calibration supplied')
            report['volumes'].append(info)
            del volume
        elif path.suffix.lower() in ('.jpg', '.jpeg', '.png'):
            with Image.open(path) as im:
                im.load()
                report['reference_images'].append({'path': relative, 'size_wh': list(im.size),
                    'mode': im.mode, 'bytes': path.stat().st_size})
        else:
            report['other_files'].append(relative)
    return report


def colorize(integral, weighted_value, anchors=PROXY_ANCHORS, palette=PALETTE,
             display_gamma=0.65):
    """Fixed hue from sum(v^2)/sum(v), opacity from the line integral.

    Both sums use identical geometry and the same thresholded volume. The proxy
    reduces thickness dependence but cannot recover materials in overlapping rays.
    Display gamma affects only PNG visualization; NPZ arrays are unchanged.
    """
    anchors = np.asarray(anchors, dtype=float)
    palette = np.asarray(palette, dtype=float)
    if anchors.shape != (3,) or not np.isfinite(anchors).all() or np.any(np.diff(anchors) <= 0):
        raise ValueError('Provide three increasing finite proxy anchors.')
    if palette.shape != (3, 3) or not np.isfinite(palette).all() or np.any((palette < 0) | (palette > 255)):
        raise ValueError('Palette must have three RGB colors in [0,255].')
    if not np.isfinite(display_gamma) or display_gamma <= 0:
        raise ValueError('Display gamma must be positive.')
    if integral.shape != weighted_value.shape or not np.isfinite(integral).all() or np.any(integral < 0):
        raise ValueError('Integral and proxy must be aligned finite arrays with nonnegative attenuation.')
    if not np.isfinite(weighted_value).all():
        raise ValueError('Proxy contains nonfinite values.')
    hue = np.stack([np.interp(weighted_value, anchors, palette[:, c] / 255.)
                    for c in range(3)], axis=-1)
    opacity = np.power(-np.expm1(-integral.astype(np.float64)), display_gamma)
    # Very thick paths become dark; the mapping is identical for every view.
    hue *= np.exp(-0.15 * integral[..., None])
    rgb = 1 - opacity[..., None] + opacity[..., None] * hue
    return np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def overview(output, records):
    fig, axes = plt.subplots(2, len(records), figsize=(3 * len(records), 9), squeeze=False)
    limit = max(max(np.asarray(r['shape']) * np.asarray(r['spacing'])) / 2 for r in records)
    for col, record in enumerate(records):
        h, w = record['shape']; dy, dx = record['spacing']
        extent = (-w*dx/2, w*dx/2, h*dy/2, -h*dy/2)
        for row, name in enumerate(('preview', 'color')):
            with Image.open(output / record[name]) as im:
                axes[row, col].imshow(np.asarray(im), cmap='gray', vmin=0, vmax=255, extent=extent)
            axes[row, col].set_xlim(-limit, limit)
            axes[row, col].set_ylim(limit, -limit)
            axes[row, col].set_aspect('equal')
            axes[row, col].axis('off')
        axes[0,col].set_title('XYZ = ' + str(record['angles']), fontsize=10)
    fig.suptitle(output.name + '\nGrayscale relative transmission / CT-value proxy false color (not material labels)')
    fig.tight_layout()
    fig.savefig(output / 'overview.png', dpi=140)
    plt.close(fig)


def run(data_dir=ROOT / 'Data' / 'CT_input', output=None, threshold=0.1, scale=None,
        spacing=None, views=VIEWS, anchors=PROXY_ANCHORS):
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError('Threshold must be finite and nonnegative.')
    physical_spacing = spacing is not None
    spacing = tuple(spacing) if physical_spacing else (1., 1., 1.)
    if len(spacing) != 3 or not np.isfinite(spacing).all() or min(spacing) <= 0:
        raise ValueError('Spacing must contain three positive finite values.')
    if scale is not None and (not np.isfinite(scale) or scale <= 0):
        raise ValueError('Scale must be finite and positive.')
    views = [tuple(map(float, pose)) for pose in views]
    if not views or any(len(p) != 3 or not np.isfinite(p).all() for p in views):
        raise ValueError('Views must contain XYZ triples.')
    colorize(np.zeros((1,1)), np.zeros((1,1)), anchors=anchors)
    output = Path(output) if output else ROOT / 'outputs' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Choose a new or empty output directory: ' + str(output))
    print('Inspecting input data...', flush=True)
    report = inspect_data(data_dir)
    if not report['volumes']:
        raise ValueError('No scalar TIFF volumes found under ' + str(data_dir))
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'data_inventory.json', report)

    # A single exposure for ALL objects and views, estimated from unrotated X rays.
    # This is display-oriented relative scaling, never a physical calibration.
    reference_values = []
    for info in report['volumes']:
        volume, _ = load_volume(info['source'])
        v = np.where(volume > threshold, volume, 0).astype(np.float32)
        baseline = v.sum(axis=2, dtype=np.float64) * spacing[2]
        if np.any(baseline > 0):
            reference_values.append(float(np.percentile(baseline[baseline > 0], 99)))
        del volume, v
    if not reference_values:
        raise ValueError('No foreground remains; review the threshold.')
    auto_scale = 3.0 / max(reference_values)
    scale = auto_scale if scale is None else scale
    manifest = {'completed': False, 'inventory': 'data_inventory.json',
                'method': 'relative parallel-beam projection',
                'spacing_zyx': list(spacing),
                'spacing_status': 'user_supplied_mm' if physical_spacing else 'assumed_unit_voxels',
                'threshold': threshold, 'relative_scale': scale,
                'auto_scale_candidate': auto_scale,
                'scale_rule': 'shared scale: target A=3 at largest object baseline-X foreground p99',
                'colorization': {'method': 'attenuation-weighted CT-value proxy',
                    'proxy_formula': 'project(v*v)/project(v); v=raw where raw>threshold, else 0',
                    'anchors': list(anchors), 'palette_rgb': PALETTE, 'display_gamma': 0.65,
                    'material_labels': False, 'scanner_calibrated': False,
                    'limitations': 'Colors are heuristic. Overlap mixes proxy values. JPEGs are unpaired visual references.'},
                'objects': []}
    write_json(output / 'manifest.json', manifest)
    for info in report['volumes']:
        path = Path(info['source'])
        # Preserve subdirectory identity; files may contain multiple physical items.
        object_id = '__'.join(Path(info['relative_path']).with_suffix('').parts)
        object_dir = output / object_id
        volume, _ = load_volume(path)
        mu, support, calibration = to_attenuation(volume, 'relative', scale=scale,
                                                  foreground_threshold=threshold)
        moment = mu * volume.astype(np.float32)
        del volume
        records = []
        for index, angles in enumerate(views):
            print(f'{path.stem}: view {index+1}/{len(views)} {angles}', flush=True)
            integral, transmission, mask, geometry = project(mu, support, spacing, angles)
            moment_integral, _, _unused_mask, _ = project(moment, support, spacing, angles)
            proxy = np.divide(moment_integral, integral, out=np.zeros_like(integral), where=integral > 0)
            stem = f'view_{index:03d}'
            metadata = save_projection(object_dir, stem, integral, transmission, mask,
                {'input': info, 'object_id': object_id, 'calibration': calibration,
                 'geometry': geometry, 'spacing_status': manifest['spacing_status'],
                 'colorization': manifest['colorization']})
            color_name = stem + '_color.png'
            proxy_name = stem + '_proxy.npz'
            Image.fromarray(colorize(integral, proxy, anchors)).save(object_dir / color_name)
            np.savez_compressed(object_dir / proxy_name, ct_value_proxy=proxy)
            metadata['outputs'].update(color=color_name, proxy=proxy_name)
            write_json(object_dir / (stem + '.json'), metadata)
            records.append({'index': index, 'angles': list(angles), 'shape': list(integral.shape),
                            'spacing': geometry['detector_pixel_spacing'],
                            **metadata['outputs']})
        overview(object_dir, records)
        write_json(object_dir / 'manifest.json', {'completed': True, 'views': records,
                                                'settings': {k:v for k,v in manifest.items() if k not in ('objects', 'completed')}})
        manifest['objects'].append({'object_id': object_id, 'source': info['relative_path'],
                                    'directory': object_id, 'views': len(records)})
        write_json(output / 'manifest.json', manifest)
        del mu, moment, support
    manifest['completed'] = True
    write_json(output / 'manifest.json', manifest)
    print('Done: ' + str(output.resolve()), flush=True)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(prog='run.py project', description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='Folder containing only scalar 3D CT TIFFs')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--threshold', type=float, default=0.1)
    parser.add_argument('--scale', type=float, help='One relative scale shared by all objects/views')
    parser.add_argument('--spacing', type=float, nargs=3, metavar=('DZ', 'DY', 'DX'))
    parser.add_argument('--views', nargs='+', help='XYZ triples, for example 0,0,0 0,45,0')
    parser.add_argument('--proxy-anchors', type=float, nargs=3, default=PROXY_ANCHORS)
    args = parser.parse_args(argv)
    try:
        run(args.data, args.output, args.threshold, args.scale, args.spacing,
            [v.split(',') for v in args.views] if args.views else VIEWS, args.proxy_anchors)
    except (ValueError, OSError, MemoryError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 2
    return 0
