"""Verify moved data, entry points, one real prediction, and retained demo assets."""
from pathlib import Path
from html.parser import HTMLParser
import ast
import csv
import hashlib
import json
import os
import subprocess
import sys
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'audit'
hash_file = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
protected = json.loads((OUT / 'consolidation_protected_hashes.json').read_text())
changed = [name for name, digest in protected.items() if hash_file(ROOT / name) != digest]
assert not changed, changed
assert not (ROOT / 'Colorization_newdata_exp/colorization').exists()
assert not (ROOT / 'brag-output/copy_to_repo.py').exists()
for name in ('2D_colorization', 'Colorization_newdata_exp', 'brag-output', 'archive', 'audit', 'pitch-demo.mp4'):
    assert not (ROOT.parent / name).exists(), name

original_groups = json.loads((OUT / 'initial_duplicates.json').read_text())
video_hash = next(g['sha256'] for g in original_groups if 'pitch-demo.mp4' in g['paths'])
assert hash_file(ROOT / 'brag-output/brag.mp4') == video_hash

class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = []
    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name in ('src', 'poster', 'href') and value and not value.startswith(('http:', 'https:', '#', 'data:')):
                self.paths.append(value.split('?')[0])

missing_assets = []
for page in [ROOT/'brag-output/watch.html', ROOT/'brag-output/composition/index.html']:
    parser = Links()
    parser.feed(page.read_text(encoding='utf-8'))
    missing_assets += [str(page.parent/p) for p in parser.paths if not (page.parent/p).is_file()]
assert not missing_assets, missing_assets

syntax_checked = 0
for folder in ['2D_colorization', 'Colorization_newdata_exp']:
    for directory, dirs, files in os.walk(ROOT/folder):
        dirs[:] = [d for d in dirs if d not in ('.project_deps', '__pycache__', 'temp', '.venv')]
        for name in files:
            if name.endswith('.py'):
                path = Path(directory)/name
                ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
                syntax_checked += 1

def run(*args):
    result = subprocess.run([sys.executable, '-B', *args], cwd=ROOT, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    return result.stdout

for entry in ['2D_colorization/run.py', 'Colorization_newdata_exp/run.py']:
    assert 'predict-colors' in run(entry, '--help')
audit = json.loads(run('Colorization_newdata_exp/run.py', 'validate-colors', '--manifest',
                      'Colorization_newdata_exp/color_dataset/knife_manifest.csv'))
assert audit['counts']['knife_xray'] == {'train': 36, 'test': 8, 'val': 8}
csv_path = ROOT/'Colorization_newdata_exp/color_dataset/knife_manifest.csv'
with csv_path.open(newline='', encoding='utf-8') as handle:
    row = next(r for r in csv.DictReader(handle) if r['split']=='val')
with Image.open(csv_path.parent/row['image']) as image:
    gray = image.convert('L')
    gray.save(OUT/'consolidation_smoke_input.png')
result_dir = OUT/'consolidation_smoke_prediction'
if not result_dir.exists():
    run('Colorization_newdata_exp/run.py', 'predict-colors', '--checkpoint',
        'Colorization_newdata_exp/outputs/knife_scratch_256_seed42/best.pt',
        '--style', 'knife_xray', '--input', str(OUT/'consolidation_smoke_input.png'),
        '--output', str(result_dir), '--device', 'cpu')
manifest = json.loads((result_dir/'manifest.json').read_text())
assert manifest['completed']
with Image.open(result_dir/manifest['images'][0]['output']) as prediction:
    assert prediction.size == gray.size and prediction.mode == 'RGB'

report = {'protected_files_verified': len(protected), 'changed_protected_files': changed,
          'canonical_video_sha256': video_hash, 'demo_missing_assets': missing_assets,
          'python_files_syntax_checked': syntax_checked, 'both_cli_entrypoints_work': True,
          'knife_manifest_counts': audit['counts'], 'real_grayscale_prediction_passed': True,
          'old_outer_project_folders_absent': True, 'duplicate_experiment_package_absent': True}
(OUT/'consolidation_verification.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
print(json.dumps(report, indent=2))
