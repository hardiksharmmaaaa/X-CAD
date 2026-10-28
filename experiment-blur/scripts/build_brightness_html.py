"""Gallery for the brightness-calibration experiment.

Shows: training X-rays as appearance reference, our CT threat projections
(orig / exposure / stretch), and the colorized threat from both frozen U-Nets.
Everything colorized is a PocketKnife2 CT projection (never used in training).
"""
from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs' / 'brightness'
METRICS = OUT / 'metrics.json'
INDEX = OUT / 'index.htm'

MODEL_LBL = {'region': 'Region U-Net', 'knife': 'Whole-image knife U-Net'}


def img(src, alt):
    return f'<img src="{html.escape(src)}" alt="{html.escape(alt)}">'


def grey(src, alt):
    return f'<img class="grey" src="{html.escape(src)}" alt="{html.escape(alt)}">'


def build(o):
    h = ['<!DOCTYPE html>', '<html lang="en">', '<head>', '<meta charset="utf-8">',
         '<title>PocketKnife2 CT - brightness calibration</title>', '<style>']
    h.append('body { font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 1200px; '
             'color: #223; background: #f8f9fa; }')
    h.append('h1 { color: #103; } h2 { color: #203; border-bottom: 2px solid #cdd5de; '
             'padding-bottom: 2px; }')
    h.append('table { border-collapse: collapse; width: 100%; font-size: 13px; }')
    h.append('th, td { border: 1px solid #ccc; padding: 4px 8px; text-align: left; }')
    h.append('th { background: #e8edf3; } .card { background: #fff; border: 1px solid #d5dbe2; '
             'border-radius: 6px; padding: 0.75rem 1rem; margin: 0 0 1.25rem 0; }')
    h.append('.strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); '
             'gap: 0.5rem; }')
    h.append('figure { margin: 0; } img { width: 100%; background: #fff; border: 1px solid #bcc; }')
    h.append('img.grey { border-color: #556; } figcaption { font-size: 11px; color: #556; }')
    h.append('.lbl { font-weight: 600; margin: 0.5rem 0 0.25rem; }')
    h.append('</style></head><body>')
    h.append('<h1>PocketKnife2 CT volume - brightness calibration</h1>')
    ref = o['reference']
    h.append(f'<p>Training foreground L* median <b>{ref["median_l"]:.1f}</b> '
             f'(gray <b>{ref["median_gray"]}</b>), p10-p90 {ref["p10_p90_l"][0]:.1f}..'
             f'{ref["p10_p90_l"][1]:.1f}. '
             f'Variants: <b>exposure</b> = per-view scale s chosen so the foreground median L* '
             f'matches training; <b>stretch</b> = full histogram (percentile) transfer onto the '
             f'training L* distribution. Test imagery is the CT volume only (never trained on).</p>')

    h.append('<h2>Training reference (appearance only)</h2>')
    h.append('<div class="card"><div class="strip">')
    for s in o['samples']:
        h.append(f'<figure>{img(s["xray"], s["stem"])}'
                 f'<figcaption>X-ray {s["stem"]}</figcaption>'
                 f'{img(s["mask"], s["stem"] + " mask")}'
                 f'<figcaption>+ mask (red)</figcaption></figure>')
    h.append('</div></div>')

    h.append('<h2>Summary</h2>')
    h.append('<div class="card"><table>')
    h.append('<tr><th>view</th><th>model</th><th>variant</th><th>scale s</th><th>median L*</th>'
             '<th>blue frac</th><th>mean Lab</th><th>dE(ref)</th></tr>')
    for r in o['rows']:
        s = f'{r["scale"]:.3f}' if r['scale'] is not None else '-'
        h.append(f'<tr><td>{r["view"]}</td><td>{MODEL_LBL[r["model"]]}</td><td>{r["variant"]}</td>'
                 f'<td>{s}</td><td>{r["median_l"]:.1f}</td><td>{r["blue_fraction"]:.3f}</td>'
                 f'<td>L {r["mean_lab"][0]:.1f}, a {r["mean_lab"][1]:+.1f}, b {r["mean_lab"][2]:+.1f}</td>'
                 f'<td>{r["de_ref"]:.1f}</td></tr>')
    h.append('</table></div>')

    h.append('<h2>Our threat, then the colorized threat</h2>')
    for view_row in o['views']:
        vid = view_row['view']
        h.append(f'<div class="card"><h3>{vid}</h3><div class="strip">')
        for name, label in (('orig', 'threat projection (orig shared scale)'),
                            ('exposure', 'threat + exposure (median L* -> 50.4)'),
                            ('stretch', 'threat + stretch (histogram -> training)')):
            h.append(f'<figure>{grey(f"views/{vid}/gray_{name}.png", vid + " " + name)}'
                     f'<figcaption>{label}</figcaption></figure>')
        h.append(f'<figure>{grey(f"views/{vid}/mask.png", vid + " mask")}'
                 f'<figcaption>foreground mask</figcaption></figure>')
        h.append('</div><div class="strip">')
        for model in ('region', 'knife'):
            for variant in ('exposure', 'stretch'):
                row = next(r for r in o['rows']
                           if r['view'] == vid and r['model'] == model and r['variant'] == variant)
                color = html.escape(f'results/{vid}__{model}__{variant}/colorized_white.png')
                src = html.escape(f'results/{vid}__{model}__{variant}/input_gray.png')
                h.append(f'<figure>{img(color, model + " " + variant)}'
                         f'<figcaption>{MODEL_LBL[model]} - {variant}</figcaption>'
                         f'{grey(src, model + " " + variant + " input")}'
                         f'<figcaption>input; dE {row["de_ref"]:.1f}, blue {row["blue_fraction"]:.3f}'
                         f'</figcaption></figure>')
        h.append('</div></div>')

    h.append('</body></html>')
    return '\n'.join(h) + '\n'


def main():
    o = json.loads(METRICS.read_text(encoding='utf-8'))
    INDEX.write_text(build(o), encoding='utf-8')
    print(f'Wrote {INDEX}')


if __name__ == '__main__':
    main()