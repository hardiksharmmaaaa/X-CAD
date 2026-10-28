"""Copy selected project source into an isolated checkout without altering staging."""
from pathlib import Path
import hashlib
import json
import shutil

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1]
TARGET = HERE / '.publish-2d-color-20260929'
assert (TARGET / '.git').is_dir(), 'Expected the isolated branch checkout.'
assert TARGET.resolve().parent == HERE.resolve()
selected = set()
for directory in ('2D_colorization/colorization', '2D_colorization/tests', '2D_colorization/docs'):
    for path in (SOURCE / directory).rglob('*'):
        if path.is_file() and path.suffix.lower() in {'.py', '.md'}:
            selected.add(path.relative_to(SOURCE))
for name in ('2D_colorization/.gitignore', '2D_colorization/README.md',
             '2D_colorization/requirements.txt', '2D_colorization/requirements-ml.txt',
             '2D_colorization/run.py', '2D_colorization/color_dataset/README.md',
             '2D_colorization/color_dataset/groups_template.csv', 'model_training_Unet.md',
             'run_training.cmd'):
    selected.add(Path(name))
for path in (SOURCE / 'Colorization_newdata_exp').iterdir():
    if path.is_file() and path.suffix in {'.py', '.md', '.txt', '.ps1'}:
        selected.add(path.relative_to(SOURCE))
selected.add(Path('Colorization_newdata_exp/color_dataset/knife_manifest.csv'))
for name in ('analyze_stcray_checkpoint.py', 'summarize_pocketknife_test.py',
             'experiment_protocol.json', 'results_summary.json', 'split_audit.json', 'code_sha256.json'):
    selected.add(Path('Colorization_newdata_exp/analysis') / name)
app = HERE / 'app'
for name in ('.gitignore', 'COLORIZATION_AUDIT.md', 'README.md', 'agents.md', 'architecure.md',
             'design.md', 'index.html', 'package.json', 'package-lock.json', 'playwright.config.ts',
             'requirements.txt', 'serve.py', 'start.ps1', 'tsconfig.json', 'vite.config.ts'):
    selected.add((app / name).relative_to(SOURCE))
for directory in ('backend', 'src', 'tests'):
    for path in (app / directory).rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts and path.suffix in {'.py', '.ts', '.tsx', '.css'}:
            selected.add(path.relative_to(SOURCE))
for relative in sorted(selected):
    source, destination = SOURCE / relative, TARGET / relative
    assert source.is_file(), source
    assert source.stat().st_size < 5_000_000, source
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    assert hashlib.sha256(source.read_bytes()).digest() == hashlib.sha256(destination.read_bytes()).digest()
print(json.dumps({'copied_files': len(selected), 'bytes': sum((SOURCE / p).stat().st_size for p in selected),
                  'local_index_sha256': hashlib.sha256((SOURCE / '.git/index').read_bytes()).hexdigest(),
                  'target': str(TARGET)}, indent=2))
