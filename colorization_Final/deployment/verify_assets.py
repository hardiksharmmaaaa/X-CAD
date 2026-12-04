"""Validate the actual deployable files, including the audited checkpoints."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
assets = json.loads((root / 'deployment/assets.json').read_text())
for asset in assets:
    path = root / asset['path']
    assert path.is_file(), f'Missing deployment asset: {path}'
    assert path.stat().st_size == asset['bytes'], f'Wrong asset size: {path}'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == asset['sha256'], f'Wrong asset hash: {path}'
registry = json.loads((root / 'backend/app/model_registry.json').read_text())
by_path = {asset['path']: asset for asset in assets}
for model in registry.values():
    assert by_path[model['checkpoint']]['sha256'] == model['sha256'], model['checkpoint']
print(f'Verified {len(assets)} deployment assets and {len(registry)} audited specialists.')
