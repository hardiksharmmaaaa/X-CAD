"""Colorize existing viewer screenshots; no new 3D projection.

Run: python run.py colorize
Designed for Data/Images-spanner: surface renders and slice-view screenshots.
Output keeps original image dimensions, removes viewer annotations, and applies
a chosen color while retaining the supplied display shading.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from . import PROJECT_ROOT as ROOT
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def read_render(path):
    with Image.open(path) as im:
        if getattr(im, 'n_frames', 1) != 1 or im.mode not in ('RGB', 'RGBA', 'L'):
            raise ValueError(f'{path}: expected a single 8-bit RGB/RGBA/grayscale render, '
                             'not a scalar CT volume. Use the CT workflow for volumes.')
        return np.asarray(im.convert('RGB')).copy()


def validate_settings(threshold, color):
    if not np.isfinite(threshold) or not 0 <= threshold < 255:
        raise ValueError('Threshold must be in [0,255).')
    color = np.asarray(color, dtype=float)
    if color.shape != (3,) or not np.isfinite(color).all() or np.any((color < 0) | (color > 255)):
        raise ValueError('Color must contain three RGB values in [0,255].')
    return color


def colorize_render(rgb, threshold=8, color=(45, 70, 175)):
    """Extract foreground from either of the two supplied viewer layouts.

    Black canvas: keep the largest bright component (one surface-rendered object).
    Gray canvas: fill the largest black panel to locate the slice viewport, then
    retain ALL foreground components inside it (slices can be disconnected).
    This is a screenshot layout heuristic, not a general CT segmentation.
    """
    rgb = np.asarray(rgb)
    color = validate_settings(threshold, color)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError('Input must be an H x W x 3 uint8 image.')
    gray = np.rint(rgb.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32)).astype(np.uint8)
    structure = np.ones((3, 3), dtype=np.uint8)
    labels, count = ndimage.label(gray > threshold, structure=structure)
    if count == 0:
        raise ValueError('No foreground found. Check the image and --threshold.')
    areas = np.bincount(labels.ravel())
    areas[0] = 0
    corners = rgb[[0, 0, -1, -1], [0, -1, 0, -1]]
    gray_canvas = np.count_nonzero(np.all(corners == [48, 48, 48], axis=1)) >= 3
    if gray_canvas:
        dark_labels, dark_count = ndimage.label(gray == 0, structure=structure)
        if dark_count == 0:
            raise ValueError('Gray canvas has no black image panel; unsupported viewer layout.')
        dark_areas = np.bincount(dark_labels.ravel())
        dark_areas[0] = 0
        panel = ndimage.binary_fill_holes(dark_labels == int(dark_areas.argmax()))
        mask = panel & (gray > threshold)
        # Some exported black panels touch a scale-bar backing. Remove only
        # components wholly in the bottom 24 pixels, preserving object parts
        # that extend into this footer from higher in the image.
        pieces, _ = ndimage.label(mask, structure=structure)
        for label_id, bounds in enumerate(ndimage.find_objects(pieces), start=1):
            if bounds is not None and bounds[0].start >= gray.shape[0] - 24:
                mask[pieces == label_id] = False
        extraction = 'gray canvas: all foreground inside largest black slice panel'
    else:
        mask = labels == int(areas.argmax())
        extraction = 'black canvas: largest foreground component'
    if not mask.any():
        raise ValueError('No object found inside the viewer panel; review --threshold and layout.')
    # A constant chosen hue avoids treating surface lighting as material data.
    # The supplied shading modulates brightness; pixels outside the mask are white.
    shaded = (0.25 + 0.75 * gray.astype(np.float32) / 255.0)[..., None] * color
    colored = np.full_like(rgb, 255)
    colored[mask] = np.rint(shaded[mask]).astype(np.uint8)
    grayscale = np.full(gray.shape, 255, dtype=np.uint8)
    grayscale[mask] = gray[mask]
    ys, xs = np.nonzero(mask)
    info = {
        'size_wh': [int(rgb.shape[1]), int(rgb.shape[0])],
        'foreground_pixels': int(mask.sum()),
        'foreground_fraction': float(mask.mean()),
        'bbox_xyxy_exclusive': [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
        'components_found': int(count),
        'extraction_method': extraction,
        'discarded_foreground_pixels': int(areas.sum() - mask.sum()),
        'foreground_gray_min': int(gray[mask].min()),
        'foreground_gray_max': int(gray[mask].max()),
    }
    return grayscale, colored, mask, info


def make_contact_sheet(output, records, name):
    columns = min(5, len(records))
    cell_w, cell_h = 300, 220
    rows = (len(records) + columns - 1) // columns
    canvas = Image.new('RGB', (columns * cell_w, rows * cell_h + 40), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 12), 'COLORIZED EXISTING VIEWS - chosen display tint', fill='black')
    for index, record in enumerate(records):
        path = output / record['outputs']['color']
        with Image.open(path) as original:
            im = original.convert('RGB')
            im.thumbnail((cell_w - 12, cell_h - 28))
            x = (index % columns) * cell_w
            y = (index // columns) * cell_h + 40
            canvas.paste(im, (x + (cell_w - im.width) // 2, y + 22))
        draw.text((x + 8, y + 4), record['relative_path'], fill='black')
    canvas.save(output / name)


def run(data_dir=ROOT / 'Data' / 'Images-spanner', output=None, threshold=8, color=(45, 70, 175)):
    validate_settings(threshold, color)
    data_dir = Path(data_dir).resolve()
    if not data_dir.is_dir():
        raise ValueError(f'Input folder does not exist: {data_dir}')
    output = (Path(output) if output else ROOT / 'outputs' /
              ('spanner_2d_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f'))).resolve()
    if output == data_dir or data_dir in output.parents:
        raise ValueError('Choose an output folder outside the input folder.')
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f'Choose a new or empty output directory: {output}')
    files = sorted(p for p in data_dir.rglob('*') if p.is_file() and
                   p.suffix.lower() in ('.tif', '.tiff', '.png', '.jpg', '.jpeg'))
    if not files:
        raise ValueError(f'No supported image files found under {data_dir}')
    # Validate the entire input before authoring any output.
    for path in files:
        read_render(path)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        'completed': False, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'input_directory': str(data_dir), 'output_directory': str(output),
        'script': Path(__file__).name, 'input_type': '2D viewer screenshots (surface and slice views)',
        'new_3d_projections_generated': False,
        'method': 'viewer-layout foreground extraction; chosen tint multiplied by source display shading',
        'threshold_8bit': threshold, 'chosen_color_rgb': list(color),
        'background_rgb': [255, 255, 255],
        'color_formula': 'round(chosen_color_rgb * (0.25 + 0.75 * luminance/255)) inside mask',
        'limitations': [
            'These are colorized viewer screenshots, not newly computed X-ray transmission images.',
            'Color is user-chosen; no material identification or CT calibration.',
            'Black canvas keeps one object; gray-canvas slice panel keeps all foreground components.',
            'Panel extraction targets these viewer layouts; review masks for other images.',
            'Gray-canvas components wholly in the bottom 24 pixels are removed as viewer scale labels.',
            'Camera poses and physical dimensions are unknown; filenames do not establish angles.',
        ], 'images': [],
    }
    write_json(output / 'manifest.json', manifest)
    for index, path in enumerate(files):
        relative = path.relative_to(data_dir)
        # Keep the original suffix in the stem to avoid collisions (e.g. a.tif/a.png).
        base = relative.parent / relative.name
        names = {kind: base.as_posix() + suffix for kind, suffix in (
            ('grayscale', '_grayscale.png'), ('color', '_color.png'),
            ('mask', '_mask.png'), ('metadata', '.json'))}
        rgb = read_render(path)
        gray, colored, mask, info = colorize_render(rgb, threshold, color)
        (output / base).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(gray).save(output / names['grayscale'])
        Image.fromarray(colored).save(output / names['color'])
        Image.fromarray(mask.astype(np.uint8) * 255).save(output / names['mask'])
        record = {'source': str(path), 'relative_path': relative.as_posix(),
                  'source_bytes': path.stat().st_size, **info, 'outputs': names}
        write_json(output / names['metadata'], record)
        manifest['images'].append(record)
        write_json(output / 'manifest.json', manifest)
        print(f'[{index + 1}/{len(files)}] {relative.as_posix()}', flush=True)
    manifest['contact_sheets'] = []
    for group in sorted({Path(r['relative_path']).parent.as_posix() for r in manifest['images']}):
        records = [r for r in manifest['images'] if Path(r['relative_path']).parent.as_posix() == group]
        group_name = 'main' if group == '.' else group.replace('/', '__')
        name = f'overview_{group_name}.png'
        make_contact_sheet(output, records, name)
        manifest['contact_sheets'].append(name)
    manifest['image_count'] = len(files)
    manifest['completed'] = True
    write_json(output / 'manifest.json', manifest)
    print(f'Done: {output}', flush=True)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(prog='run.py colorize', description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'Data' / 'Images-spanner')
    parser.add_argument('--output', type=Path, help='New or empty folder; default is a timestamped run')
    parser.add_argument('--threshold', type=float, default=8, help='Black-background cutoff in [0,255)')
    parser.add_argument('--color', type=int, nargs=3, default=[45, 70, 175], metavar=('R', 'G', 'B'))
    args = parser.parse_args(argv)
    try:
        run(args.data, args.output, args.threshold, args.color)
    except (ValueError, OSError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 2
    return 0
