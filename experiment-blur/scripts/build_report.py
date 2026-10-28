"""Generate OBSERVATIONS.md and outputs/index.htm from outputs/metrics.json.

This never touches the volume or the models; it only re-formats the results
produced by run_experiment.py so the report / gallery can be iterated cheaply.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / 'outputs' / 'metrics.json'
INDEX = ROOT / 'outputs' / 'index.htm'
OBS = ROOT / 'OBSERVATIONS.md'

MODEL_LABEL = {'region': 'Region U-Net (52 knife regions)', 'knife': 'Whole-image knife U-Net'}
BLUR_LABEL = {'model': 'model-space (packed 256 L)', 'projection': 'projection-space (native gray)'}


def fmt_grid_lab(v):
    return f'L* {v[0]:.1f}, a* {v[1]:+.1f}, b* {v[2]:+.1f}'


def fmt_rgb(v):
    return f'({v[0]:.0f}, {v[1]:.0f}, {v[2]:.0f})' if v else 'n/a'


def img_tag(src, alt):
    return f'<img src="{html.escape(src)}" alt="{html.escape(alt)}">'


def sigma_key(s):
    return f'{s:g}'.replace('.', 'p')


def variant_dir(row):
    return f'{row["view"]}__{row["model"]}__{row["blur_type"]}__s{sigma_key(row["sigma"])}'


def result_images(row):
    d = variant_dir(row)
    return {
        'colorized_white.png': img_tag(f'results/{d}/colorized_white.png',
                                       f'{row["model"]} {row["blur_type"]} s{row["sigma"]} colorized'),
        'colorized_rgba.png': img_tag(f'results/{d}/colorized_rgba.png',
                                      f'{row["model"]} {row["blur_type"]} s{row["sigma"]} on transparent'),
        'blurred_input.png': img_tag(f'results/{d}/blurred_input.png',
                                     f'{row["model"]} {row["blur_type"]} s{row["sigma"]} packed L input'),
    }


def projection_images(view):
    return {
        'grayscale.png': img_tag(f'projections/{view}/grayscale.png', f'{view} grayscale'),
        'transmission16.png': img_tag(f'projections/{view}/transmission16.png', f'{view} transmission (16-bit preview)'),
        'mask.png': img_tag(f'projections/{view}/mask.png', f'{view} foreground mask'),
    }


def build_md(o):
    v = o['volume']
    ref = o['reference']
    lines = []
    lines.append('# PocketKnife2 CT volume colorization - blur experiment')
    lines.append('')
    lines.append('## Volume')
    lines.append('')
    lines.append(f"- Source: `../pocketknife-images/PocketKnife2.vol`, raw little-endian float32, headerless.")
    lines.append(f"- VGStudio grid `GridSize {v['grid_size']}` (X fastest); loaded as NumPy ZYX "
                 f"`{tuple(v['numpy_shape_zyx'])}`.")
    lines.append(f"- Raw data range {v['data_mapping_raw_range'][0]:.4f} .. "
                 f"{v['data_mapping_raw_range'][1]:.4f} (units are relative).")
    lines.append(f"- Foreground threshold {v['threshold']:g} (occupancy {v['occupancy']:.3f}); crop "
                 f"bbox {v['bbox']} -> shape {tuple(v['bbox_shape_zyx'])} (Z,Y,X); 8-voxel margin.")
    lines.append('- Projections use parallel rays, unit spacing, and relative attenuation; the '
                 'numbers below describe appearance and stability, not material identification or '
                 'scanner color calibration.')
    lines.append('')
    lines.append('## Reference palette (training X-rays)')
    lines.append('')
    lines.append(f'- {ref["n"]} knife regions from `threat_colorization/masks`: mean Lab '
                 f'{fmt_grid_lab(ref["mean_lab"])}, mean RGB {fmt_rgb(ref["mean_rgb"])}, '
                 f'blue fraction {ref["blue_fraction"]:.3f}, blue RGB {fmt_rgb(ref["mean_blue_rgb"])}.')
    lines.append(f'- dE(ref) below is the Lab-plane distance to those mean a*, b* values.')
    lines.append('')
    lines.append('## Blur')
    lines.append('')
    lines.append('- Model-space: Gaussian on the packed 256x256 L channel (mask-normalized): '
                 f'sigmas {o["model_space_sigmas"]}.')
    lines.append('- Projection-space: Gaussian on the native-resolution gray projection '
                 f'(mask-normalized): sigmas {o["projection_space_sigmas"]}.')
    lines.append('- Background is excluded from the blur so it does not leak into the knife '
                 '(denominator clamped, outside forced to plate). The displayed brightness is the '
                 'unblurred projection; only the color predictor sees the blurred input.')
    lines.append('')
    lines.append('## Projections')
    lines.append('')
    for p in o['projections']:
        lines.append(f"- {p['view']}: detector {p['detector_shape']}, "
                     f"aspect {p['aspect_ratio']:.2f}; {p['note']}.")
    lines.append(f"- Scale: multiplier {o['scale']:.4f}, so front-view foreground attenuation "
                 f"A99 = 3.000; orthogonal views carry the same multiplier and over-saturate "
                 f"(y_side A99 ~ 7.4, z_top ~ 13.1), so their color is edge-dominated.")
    lines.append('')
    lines.append('## Results')
    lines.append('')
    lines.append('| view | model | blur | sigma | blue fraction | mean Lab | mean RGB | dE(ref) |')
    lines.append('|---|---|---|---|---|---|---|---|')
    for r in o['rows']:
        lines.append(f"| {r['view']} | {r['model']} | {r['blur_type']} | {r['sigma']:g} | "
                     f"{r['blue_fraction']:.3f} | {fmt_grid_lab(r['mean_lab'])} | "
                     f"{fmt_rgb(r['mean_rgb'])} | {r['de_ref']:.1f} |")
    lines.append('')
    return '\n'.join(lines) + '\n'


def build_html(o):
    v = o['volume']
    ref = o['reference']
    h = []
    h.append('<!DOCTYPE html>')
    h.append('<html lang="en">')
    h.append('<head>')
    h.append('<meta charset="utf-8">')
    h.append('<title>PocketKnife2 CT blur colorization</title>')
    h.append('<style>')
    h.append('body { font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 1100px; '
             'color: #223; background: #f8f9fa; }')
    h.append('h1, h2 { color: #103; } table { border-collapse: collapse; width: 100%; '
             'font-size: 13px; }')
    h.append('th, td { border: 1px solid #ccc; padding: 4px 8px; text-align: left; '
             'vertical-align: top; }')
    h.append('th { background: #ecf0f6; } img { max-width: 100%; border: 1px solid #bbb; '
             'background: #fff; }')
    h.append('.thumb { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); '
             'gap: 0.75rem; margin-bottom: 0.5rem; }')
    h.append('.thumb figure { margin: 0; } figcaption { font-size: 11px; color: #556; }')
    h.append('.row { background: #fff; border: 1px solid #d5dbe2; border-radius: 6px; padding: '
             '0.75rem 1rem; margin-bottom: 1.25rem; }')
    h.append('</style>')
    h.append('</head>')
    h.append('<body>')
    h.append('<h1>PocketKnife2 CT volume colorization - blur experiment</h1>')
    h.append(f"<p>Volume <code>{v['grid_size']}</code> ZYX {tuple(v['numpy_shape_zyx'])}, threshold "
             f"{v['threshold']:g} (occupancy {v['occupancy']:.3f}), scale "
             f"<code>{o['scale']:.3f}</code>. Projections are an appearance baseline (unit spacing, "
             f"relative attenuation), not calibrated scanner output.</p>")

    h.append('<h2>Projections</h2>')
    h.append('<div class="row">')
    h.append('<div class="thumb">')
    for vid in [p['view'] for p in o['projections']]:
        h.append('<figure>')
        h.append(projection_images(vid)['grayscale.png'])
        h.append('<figcaption>' + html.escape(vid) + ' - gray (click for 16-bit T and mask)</figcaption>')
        h.append('</figure>')
    h.append('</div>')
    h.append('</div>')

    h.append('<h2>Summary</h2>')
    h.append('<table>')
    h.append('<tr><th>view</th><th>model</th><th>blur</th><th>sigma</th><th>blue fraction</th>'
             '<th>mean Lab</th><th>mean RGB</th><th>dE(ref)</th></tr>')
    for r in o['rows']:
        h.append(f"<tr><td>{r['view']}</td><td>{MODEL_LABEL[r['model']]}</td>"
                 f"<td>{BLUR_LABEL[r['blur_type']]}</td><td>{r['sigma']:g}</td>"
                 f"<td>{r['blue_fraction']:.3f}</td>"
                 f"<td>{fmt_grid_lab(r['mean_lab'])}</td><td>{fmt_rgb(r['mean_rgb'])}</td>"
                 f"<td>{r['de_ref']:.1f}</td></tr>")
    h.append('</table>')

    h.append('<p>Reference palette: ' + str(ref['n']) + ' training knife regions, mean Lab '
             + fmt_grid_lab(ref['mean_lab']) + ', mean RGB ' + fmt_rgb(ref['mean_rgb'])
             + ', blue fraction ' + f'{ref["blue_fraction"]:.3f}' + '.</p>')

    h.append('<h2>Variants</h2>')
    for r in o['rows']:
        imgs = result_images(r)
        title = f"{r['view']} - {MODEL_LABEL[r['model']]} - {BLUR_LABEL[r['blur_type']]} - sigma {r['sigma']:g}"
        h.append(f'<div class="row"><h3>{html.escape(title)}</h3><div class="thumb">')
        for path in ('colorized_white.png', 'blurred_input.png', 'colorized_rgba.png'):
            h.append(f'<figure>{imgs[path]}<figcaption>{html.escape(path)}</figcaption></figure>')
        h.append('</div>')
        h.append(f'<p>blue fraction {r["blue_fraction"]:.3f}, mean Lab {fmt_grid_lab(r["mean_lab"])}, '
                 f'mean RGB {fmt_rgb(r["mean_rgb"])} (blue pixels {fmt_rgb(r["mean_blue_rgb"])}), '
                 f'dE(ref) {r["de_ref"]:.1f}.</p></div>')

    h.append('</body>')
    h.append('</html>')
    return '\n'.join(h) + '\n'


def main():
    o = json.loads(METRICS.read_text(encoding='utf-8'))
    OBS.write_text(build_md(o), encoding='utf-8')
    INDEX.write_text(build_html(o), encoding='utf-8')
    print(f'Wrote {OBS}')
    print(f'Wrote {INDEX}')


if __name__ == '__main__':
    main()
