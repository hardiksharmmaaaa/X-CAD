"""Reproduce the Threats_Volumes visual review using existing CT code."""
from pathlib import Path
import hashlib
import json
import os
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from colorization.ct_colorization import run


def main():
    source = ROOT / 'Data' / 'Threats_Volumes'
    output = ROOT / 'outputs' / 'threats_colorized_adjusted_20260916'
    output.mkdir(exist_ok=False)
    groups = {
        'original_range': (1.0, ['S2.tif', 'w2.tif', 'Updated/P3.tif', 'Updated/S2.tif']),
        'low_range': (255.0, ['Updated/K2.tif', 'Updated/K7.tif', 'Updated/P1.tif',
                              'Updated/P2.tif', 'Updated/w1.tif']),
    }
    provenance = {'source': str(source), 'completed': False, 'groups': {},
                  'note': 'Low-range thresholds and palette anchors are divided by 255 for visualization. '
                          'This is a display assumption, not confirmed acquisition normalization or material calibration. '
                          'Each group uses its own shared auto exposure; colors are not quantitatively comparable across groups. '
                          'TIFF pages are assumed sequential ZYX slices with unit voxel spacing.'}
    for name, (divisor, files) in groups.items():
        provenance['groups'][name] = {
            'threshold': 0.1 / divisor,
            'proxy_anchors': [x / divisor for x in (0.1, 0.5, 1.5)],
            'inputs': [{'relative_path': f, 'sha256': hashlib.sha256((source / f).read_bytes()).hexdigest()}
                       for f in files],
        }
    (output / 'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    for name, (divisor, files) in groups.items():
        # Temporary hard links select files without changing or duplicating source pixels.
        with tempfile.TemporaryDirectory(prefix='threats_review_', dir=ROOT / 'analysis') as temporary:
            staging = Path(temporary)
            for relative in files:
                target = staging / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                os.link(source / relative, target)
            run(staging, output / name, threshold=0.1 / divisor,
                anchors=[x / divisor for x in (0.1, 0.5, 1.5)])
            # Replace staging paths in saved metadata with persistent source paths.
            for metadata in (output / name).rglob('*.json'):
                data = metadata.read_text(encoding='utf-8')
                data = data.replace(json.dumps(str(staging))[1:-1], json.dumps(str(source))[1:-1])
                metadata.write_text(data, encoding='utf-8')
    provenance['completed'] = True
    (output / 'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    print('All groups complete:', output, flush=True)


if __name__ == '__main__':
    main()
