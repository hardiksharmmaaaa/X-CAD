"""Smoke test for the result.html writer: synthetic rows for both reference modes."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_comparison as ev

out = Path(__file__).resolve().parent / 'reports' / '_html_smoke'
(out / 'images').mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)


def make_rows(prefix, mode):
    rows = []
    for i in range(3):
        files = {}
        for key in ('threat', 'pretrained', 'fresh'):
            arr = rng.integers(0, 255, (60, 80, 3), dtype=np.uint8)
            name = f'{prefix}{i:03d}_{key}.jpg'
            Image.fromarray(arr).save(out / 'images' / name, 'JPEG', quality=90)
            files[key] = str((out / 'images' / name).resolve())
        if mode == 'color':
            rows.append(dict(id=f'{i:03d}', image=f'fake_{i}.jpg', split='test', files=files,
                             pretrained_ab_mae=0.01 * i, fresh_ab_mae=0.02,
                             grayscale_ab_mae=0.05,
                             winner='fresh' if i == 1 else 'pretrained'))
        else:
            rows.append(dict(id=f'{i:03d}', image=f'ct_{i:03d}.png', split='test', files=files,
                             pretrained_chroma=12.0 + i, fresh_chroma=11.0,
                             disagreement=5.0, winner=None))
    return rows


color_metrics = dict(threat='color_threat', split='test', images=3, reference='color',
                     pretrained_mean_ab_mae=0.01, fresh_mean_ab_mae=0.02,
                     grayscale_mean_ab_mae=0.05, pretrained_wins=2, fresh_wins=1, ties=0,
                     best_model='pretrained', note='synthetic', generated='now')

ct_metrics = dict(threat='wrench', split='test', images=3, reference='none',
                  input_mean_chroma=0.02, pretrained_mean_chroma=12.5,
                  fresh_mean_chroma=11.5, mean_disagreement=5.0,
                  best_model='visual', note='synthetic', generated='now')

target = out / 'result_test.html'
ev.write_result_html(target, [
    ('color_threat', color_metrics, make_rows('color_', 'color')),
    ('wrench', ct_metrics, make_rows('ct_', 'none')),
])
html_text = target.read_text(encoding='utf-8')

assert html_text.count('<figure class="triptych">') == 6, 'expected 6 triptych figures'
assert html_text.count('<span>CT slice (input)</span>') == 3, 'CT section input labels'
assert html_text.count('<span>Threat (ground truth)</span>') == 3, 'color section input labels'
assert html_text.count('<span>Pretrained U-Net</span>') == 6
assert 'Best: PRETRAINED' in html_text, 'color mode winner badge'
assert 'Compare visually' in html_text, 'CT mode visual badge'
assert 'winner-visual' in html_text, 'visual badge style'
assert '<td>0.01000 MAE</td>' in html_text, 'MAE cell in overview'
assert '<td>12.5 chroma</td>' in html_text, 'chroma cell in overview'
for src in ('color_000_threat', 'ct_000_pretrained', 'ct_002_fresh'):
    assert (out / 'images' / f'{src}.jpg').exists(), f'missing panel {src}'

print('HTML builder smoke test PASSED: both modes (color MAE + CT visual), 6 figures x 3 panels')
