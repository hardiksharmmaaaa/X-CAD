"""Check or package local demo assets for transfer to another X-CAD checkout.

No model or dataset is uploaded. Extract the resulting ZIP at the repository root.
Uses only the Python standard library, so no ML environment is needed.
"""
import argparse
import json
from pathlib import Path, PureWindowsPath
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
RUN = Path('UNET_exp/runs/stcray_v1')


def relative_source(value):
    parts = PureWindowsPath(value).parts
    if 'X-CAD' in parts:
        parts = parts[parts.index('X-CAD') + 1:]
    elif PureWindowsPath(value).is_absolute():
        raise ValueError(f'Unrecognized absolute asset path: {value}')
    result = Path(*parts)
    if '..' in result.parts:
        raise ValueError(f'Asset path cannot escape the workspace: {value}')
    return result


def required_assets():
    report = Path('colorization_Final/knife_four_way_comparison.htm')
    paths = {report, RUN / 'locked_checkpoints.json', RUN / 'target_manifests_reviewed.json',
             RUN / 'report/summary.json', Path('UNET_exp/data/threat_manifests/wrench_ct.json')}
    text = (WORKSPACE / report).read_text(encoding='utf-8')
    knife = json.loads(re.search(r'<script id="comparison-data" type="application/json">(.*?)</script>', text, re.S).group(1))
    paths.update(relative_source(row['source']) for row in knife['ct'])
    wrench = json.loads((WORKSPACE / 'UNET_exp/data/threat_manifests/wrench_ct.json').read_text())
    paths.update(relative_source(row['image']) for row in wrench['records'])
    references = json.loads((WORKSPACE / RUN / 'target_manifests_reviewed.json').read_text())
    for threat in ('pocket_knife', 'wrench'):
        for row in references[threat]:
            paths.update(relative_source(row[key]) for key in ('image', 'mask'))
        for kind in ('fresh', 'transfer'):
            paths.add(RUN / 'models' / f'{threat}_{kind}_42' / 'best.pt')
            paths.add(RUN / 'report' / f'curve_{threat}_{kind}_42.png')
    # Optional syringe prototype and original gallery regression tests.
    optional = [Path('colorization_Final/models/stcray_pretrain_best.pt'),
                RUN / 'models/stcray_pretrain/best.pt']
    optional.extend(RUN / 'report' / f"wrench_ct_{row['id']}.jpg" for row in wrench['records'])
    paths.update(path for path in optional if (WORKSPACE / path).is_file())
    return sorted(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Create a transfer ZIP; omit to check required files only.')
    args = parser.parse_args()
    try:
        paths = required_assets()
    except FileNotFoundError as exc:
        parser.exit(1, f'Missing demo asset: {exc.filename}\nCopy/extract the asset bundle from the original workstation first.\n')
    missing = [path for path in paths if not (WORKSPACE / path).is_file()]
    if missing:
        parser.exit(1, 'Missing assets:\n' + '\n'.join(str(p) for p in missing) + '\n')
    size = sum((WORKSPACE / p).stat().st_size for p in paths)
    print(f'Checked {len(paths)} files ({size / 1024**2:.1f} MiB).')
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation avoids replacing an existing transfer bundle.
        with zipfile.ZipFile(args.output, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for path in paths:
                archive.write(WORKSPACE / path, arcname=path.as_posix())
        print(f'Created {args.output.resolve()}')
        print('Transfer privately and extract into the laptop X-CAD repository root.')


if __name__ == '__main__':
    main()
