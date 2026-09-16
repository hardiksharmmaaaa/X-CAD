"""Verify the generated review artifacts and confirm input hashes are unchanged."""
from pathlib import Path
import hashlib
import json
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
output = ROOT / 'outputs' / 'threats_colorized_adjusted_20260916'
provenance = json.loads((output / 'provenance.json').read_text())
assert provenance['completed'], 'Batch is incomplete'
records = []
for group, settings in provenance['groups'].items():
    manifest = json.loads((output / group / 'manifest.json').read_text())
    assert manifest['completed']
    assert len(manifest['objects']) == len(settings['inputs'])
    for item in settings['inputs']:
        source = Path(provenance['source']) / item['relative_path']
        assert hashlib.sha256(source.read_bytes()).hexdigest() == item['sha256']
    for obj in manifest['objects']:
        directory = output / group / obj['directory']
        details = json.loads((directory / 'manifest.json').read_text())
        assert details['completed'] and len(details['views']) == 6
        Image.open(directory / 'overview.png').verify()
        for view in details['views']:
            for key in ('quantitative', 'transmission', 'preview', 'mask', 'metadata', 'color', 'proxy'):
                assert (directory / view[key]).is_file()
            with Image.open(directory / view['color']) as image:
                rgb = np.asarray(image)
            with Image.open(directory / view['preview']) as image:
                gray = np.asarray(image)
            assert rgb.shape == (*gray.shape, 3)
            assert list(gray.shape) == view['shape']
            assert np.any(rgb < 250), 'Blank color output'
            assert np.any(rgb[..., 0] != rgb[..., 2]), 'No color in output'
            with np.load(directory / view['quantitative']) as arrays:
                a, t, mask = arrays['line_integral'], arrays['transmission'], arrays['mask']
                assert a.shape == t.shape == mask.shape == gray.shape
                assert np.isfinite(a).all() and np.isfinite(t).all()
                assert np.all(a >= 0) and np.all((t >= 0) & (t <= 1))
                assert mask.any()
                np.testing.assert_allclose(t, np.exp(-a.astype(np.float64)), rtol=2e-6, atol=1e-7)
            with np.load(directory / view['proxy']) as arrays:
                assert arrays['ct_value_proxy'].shape == gray.shape
                assert np.isfinite(arrays['ct_value_proxy']).all()
            metadata = json.loads((directory / view['metadata']).read_text())
            assert Path(metadata['input']['source']).is_file()
        records.append({'source': obj['source'], 'group': group, 'views': 6,
                        'overview': str((directory / 'overview.png').relative_to(output))})
assert len(records) == 9
result = {'passed': True, 'volumes': 9, 'views': 54, 'source_hashes_unchanged': True,
          'checks': ['Complete manifests and all referenced artifacts', 'Nonblank colored PNGs',
                     'Aligned finite projection/proxy arrays', 'Transmission equals exp(-integral)',
                     'Persistent original source paths', 'Original input SHA256 hashes'],
          'objects': records}
(output / 'verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps(result, indent=2))
