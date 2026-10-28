"""One-time, idempotent documentation updates for the workspace consolidation."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]


def replace(relative, old, new):
    path = ROOT / relative
    text = path.read_text(encoding='utf-8-sig')
    if new in text:
        return
    if old in text:
        path.write_text(text.replace(old, new), encoding='utf-8')
    elif new not in text:
        raise ValueError(f'Unexpected text in {relative}: {old[:60]}')


exp_readme = ROOT / 'Colorization_newdata_exp/README.md'
text = exp_readme.read_text(encoding='utf-8')
start = text.index('This experiment now lives')
end = text.index('The knife dataset and this experiment were moved')
intro = text[start:end]
first_paragraphs = intro.split('\n\n')[:2]
text = text[:start] + '\n\n'.join(first_paragraphs) + '\n\n' + text[end:]
exp_readme.write_text(text, encoding='utf-8')

replace('Colorization_newdata_exp/analysis/analyze_stcray_checkpoint.py',
        'from colorization.color_data import ColorDataset, lab_to_rgb\n',
        'from colorization.color_data import ColorDataset, lab_to_rgb, load_manifest\n')
replace('Colorization_newdata_exp/analysis/analyze_stcray_checkpoint.py',
        "knife_audit = json.loads((ROOT / 'analysis/split_audit.json').read_text())",
        "knife_audit = load_manifest(ROOT / 'color_dataset/knife_manifest.csv')")

replace('2D_colorization/README.md',
        '**Run everything through `run.py`.** Start by choosing the task below.\n',
        '**Run everything through `run.py`.** Start by choosing the task below.\n\n'
        'This is the sole shared implementation inside `X-CAD/`. The sibling '
        '`Colorization_newdata_exp/` contains the knife experiment and imports this package. '
        'Its trained knife checkpoint is available locally; STCray checkpoint/data locations '
        'in older reports refer to separately stored files.\n')
replace('2D_colorization/README.md',
        r'C:\Users\Hardik Sharma\Desktop\2D_Colorization\2D_colorization',
        r'D:\2D_Colorization\X-CAD\2D_colorization')
replace('2D_colorization/README.md',
        'After cloning the `2d-color` branch of `X-CAD`, enter its `2D_colorization` folder and install the dependencies:',
        'From the `X-CAD` repository root, enter its `2D_colorization` folder and install the dependencies:')
replace('2D_colorization/README.md', 'cd X-CAD/2D_colorization', 'cd 2D_colorization')
replace('2D_colorization/README.md',
        "Duplicate notebooks, unused dependency copies and development-only files were removed from the active project. A recovery copy is saved locally in the original workspace's `archive/before_cleanup_*.zip`; it is not included in the repository. Other projects in `X-CAD` have their own instructions.",
        'The project and experiment now share one implementation. Historical recovery files are stored in '
        '`../archive/`, and consolidation records are in `../audit/`. The demo is stored once in `../brag-output/`.')
replace('model_training_Unet.md',
        'All project-relative paths below refer to the active `2D_colorization/` folder, not the separate copy under `X-CAD/`.',
        'All project-relative paths below refer to `X-CAD/2D_colorization/`, the single shared implementation.')
replace('model_training_Unet.md',
        r'C:\Users\Hardik Sharma\Desktop\2D_Colorization\2D_colorization',
        r'D:\2D_Colorization\X-CAD\2D_colorization')

ignore = ROOT / '.gitignore'
text = ignore.read_text(encoding='utf-8')
if '# Consolidated local artifacts' not in text:
    text += ('\n# Consolidated local artifacts\narchive/\n.project_deps/\n.mplconfig/\n'
             'Colorization_newdata_exp/knife-xray/\nColorization_newdata_exp/outputs/\n'
             'Colorization_newdata_exp/temp/\n2D_colorization/STCray_data/\n')
    ignore.write_text(text, encoding='utf-8')
requirements = ROOT / 'requirements.txt'
recovery = ROOT / 'archive/consolidation_root_requirements.txt'
if not recovery.exists():
    recovery.write_bytes(requirements.read_bytes())
requirements.write_text('# Shared colorization dependencies; install in the intended PyTorch environment.\n'
                        '-r 2D_colorization/requirements.txt\n'
                        '-r 2D_colorization/requirements-ml.txt\n', encoding='utf-8')

(ROOT / 'audit/CONSOLIDATION.md').write_text('''# Workspace consolidation — 25 September 2026

The canonical project and Git root is now `D:/2D_Colorization/X-CAD`.

## What moved and what was removed

- Merged the active outer `2D_colorization/` into `X-CAD/2D_colorization/`. Retained the newer README and CLI, all unique files, data, and outputs. Removed byte-identical older copies.
- Merged both demo folders into `X-CAD/brag-output/`, retaining all unique assets and the existing `.gitignore`.
- Kept `X-CAD/brag-output/brag.mp4` as the final video; removed its verified-identical outer `pitch-demo.mp4` and `brag-output/brag.mp4` copies. `brag-render.mp4` is a separate render intermediate and remains.
- Moved `Colorization_newdata_exp`, `archive`, `audit`, `model_training_Unet.md`, `run_training.cmd`, and `skills-lock.json` inside X-CAD.
- Removed the knife experiment's nine hash-identical package modules and bytecode cache. Its small launcher imports `../2D_colorization/colorization`; its requirements files reference the shared requirements.
- Removed the obsolete `copy_to_repo.py` demo-copy script so it cannot recreate a nested duplicate.
- Retained the outer README as a pointer. The outer `.agents/` is protected workspace tooling metadata, not application source.

The original X-CAD Git directory/index was preserved. No staging, reset, commit, or publication was performed. `v1`, `v2`, and `project4_pseudo_colorization` were already absent before this move and were not restored or removed by this consolidation.

## Paths and compatibility

The knife manifest now points to `../knife-xray/<filename>` relative to its CSV. All 52 images retain their hashes, groups, and splits. Launch/preparation/inspection scripts resolve the shared package relative to their own location. The STCray comparison script accepts `--source` for a separately stored STCray checkpoint. Root requirements now refer to the shared colorization requirements instead of the absent v2 project.

Checkpoint resume now accepts changed absolute paths only when every decoded-image hash, dataset style, group, and split matches the saved checkpoint index exactly. A regression test checks successful relocation and rejection of changed group identities. Model architecture, training objective, and inference color computation are unchanged. Saved checkpoints were not rewritten.

Original recorded metrics, histories, logs, and experiment source hashes remain historical provenance and can contain old paths. `learned_colors.py` now includes the small resume-path compatibility change, so its current file hash differs from the original run's source hash. The pre-change source and manifest are preserved in the recovery record; validation predictions are unchanged.

## Verification

- 34 automated tests passed after consolidation, including the new relocation check.
- Knife data manifest loads successfully; all 52 source images match recorded hashes.
- Best checkpoint remains epoch 144 and last checkpoint epoch 150.
- CPU validation a/b MAE remains `0.01828607550967556`, equal to the pre-move check.
- `consolidation_protected_hashes.json` records checkpoint/image hashes for integrity verification.
- `consolidation_actions.json` records folder merges and duplicate removals.
- `../archive/consolidation_previous_files.json` preserves replaced README/CLI text.
- `../archive/consolidation_path_recovery.json` preserves files before import/path/resume updates.

`CODEBASE_REVIEW.md` is the earlier audit, not the current folder map. The current map is in `../README.md`. Do not rerun `consolidate_workspace.ps1`; it records a one-time migration of the former outer folders.
''', encoding='utf-8')
print('Updated documentation, root dependencies, and consolidation record.')
