"""Sanity checks for evaluation output: HTML links, panels, metrics.

Usage: python check_outputs.py [path/to/result.html] [dir-of-metrics.json]
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

html_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'result.html'
html_path = html_path.resolve()
html = html_path.read_text(encoding='utf-8')

# 1) every <img src> resolves relative to the HTML file
srcs = re.findall(r'<img src="([^"]+)"', html)
missing = [s for s in srcs if not (html_path.parent / s).exists()]
print(f'img tags: {len(srcs)} | missing files: {len(missing)}')
assert not missing, missing
assert srcs, 'no images linked'

# 2) required structure: 3 panels per figure. The input-panel label depends on the
# reference mode (color ground truth vs grayscale CT slice), so accept either.
figures = html.count('<figure class="triptych">')
input_labels = ('Threat (ground truth)', 'CT slice (input)')
for label in ('Pretrained U-Net', 'Fresh U-Net'):
    assert label in html, f'missing panel label: {label}'
n_pre = html.count('<span>Pretrained U-Net</span>')
n_fresh = html.count('<span>Fresh U-Net</span>')
assert n_pre == figures, f'Pretrained labels: {n_pre} vs {figures} figures'
assert n_fresh == figures, f'Fresh labels: {n_fresh} vs {figures} figures'
n_input = sum(html.count(f'<span>{lbl}</span>') for lbl in input_labels)
assert n_input == figures, f'input labels: {n_input} vs {figures} figures'
found = [lbl for lbl in input_labels if f'<span>{lbl}</span>' in html]
print(f'triptych figures: {figures} | panels per figure: 3 | input labels: {", ".join(found)}')

# 3) metrics.json for this result
if len(sys.argv) > 2:
    metrics_path = Path(sys.argv[2]).resolve()
else:
    candidate = ROOT / 'reports' / 'comparison' / 'pocket_knife' / 'metrics.json'
    metrics_path = candidate if candidate.exists() else None
if metrics_path and metrics_path.exists():
    m = json.loads(metrics_path.read_text(encoding='utf-8'))
    if m.get('reference') == 'none':
        for k in ('input_mean_chroma', 'pretrained_mean_chroma', 'fresh_mean_chroma',
                  'mean_disagreement'):
            assert k in m, f'metrics missing {k}'
        assert m['input_mean_chroma'] < 2.0, 'CT inputs should be grayscale'
        print(f"metrics[CT]: images={m['images']} split={m['split']} "
              f"input_chroma={m['input_mean_chroma']:.3f} "
              f"pretrained={m['pretrained_mean_chroma']:.1f} fresh={m['fresh_mean_chroma']:.1f} "
              f"disagreement={m['mean_disagreement']:.1f} best={m['best_model']}")
    else:
        for k in ('pretrained_mean_ab_mae', 'fresh_mean_ab_mae', 'grayscale_mean_ab_mae', 'best_model'):
            assert k in m, f'metrics missing {k}'
        print(f"metrics[color]: images={m['images']} split={m['split']} "
              f"pretrained={m['pretrained_mean_ab_mae']:.5f} fresh={m['fresh_mean_ab_mae']:.5f} "
              f"gray={m['grayscale_mean_ab_mae']:.5f} best={m['best_model']}")

print('ALL SANITY CHECKS PASSED')
