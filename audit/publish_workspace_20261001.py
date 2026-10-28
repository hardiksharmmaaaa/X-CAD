"""Overlay publishable workspace files onto the existing healthy branch checkout.

The primary workspace has an incomplete Git history/index. This script preserves
that index, existing remote-only files, and ignored datasets/runtime artifacts.
It copies files only; committing and pushing remain explicit Git operations.
"""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
CHECKOUT = ROOT / 'Colorization_newdata_exp/analysis/.publish-2d-color-20260929'
REPORT = ROOT / 'audit/publication_20261001.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert CHECKOUT.resolve().is_relative_to(ROOT)
    assert (CHECKOUT / '.git').is_dir()
    index_hash = digest(ROOT / '.git/index')
    git = ['git', '-c', 'safe.directory=' + CHECKOUT.as_posix(), '-C', str(CHECKOUT)]
    branch = subprocess.check_output(git + ['branch', '--show-current'], text=True).strip()
    assert branch == '2d-color', branch
    head = subprocess.check_output(git + ['rev-parse', 'HEAD'], text=True).strip()
    remote_head = subprocess.check_output(git + ['rev-parse', 'origin/2d-color'], text=True).strip()
    assert head == remote_head, 'Fetch and reconcile branch before preparing publication.'
    raw = subprocess.check_output(['git', '-c', 'safe.directory=' + ROOT.as_posix(),
                                  '--git-dir=' + str(CHECKOUT / '.git'), '--work-tree=' + str(ROOT),
                                  'ls-files', '--cached', '--others', '--exclude-standard', '-z'])
    names = sorted(set(p for p in raw.decode('utf-8').split('\0') if p))
    selected = []
    secret = re.compile(rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|github_pat_[A-Za-z0-9_]{30,}|ghp_[A-Za-z0-9]{30,}|sk-proj-[A-Za-z0-9_-]{30,}')
    for name in names:
        source = ROOT / name
        if source == REPORT:
            continue  # The generated inventory must not recursively hash itself.
        if not source.is_file():
            continue  # A missing workspace file is not authorization to delete a remote file.
        assert source.resolve().is_relative_to(ROOT), name
        assert not source.is_symlink(), name
        assert not source.resolve().is_relative_to(CHECKOUT), name
        assert source.stat().st_size < 100_000_000, f'File exceeds ordinary Git publication limit: {name}'
        assert source.suffix.lower() not in {'.pt', '.pth', '.vol', '.vgl', '.whl'}, name
        if source.stat().st_size < 5_000_000 and source.suffix.lower() in {'.py', '.md', '.json', '.js', '.ts', '.tsx', '.txt', '.ps1', '.cmd', '.yaml', '.yml'}:
            if secret.search(source.read_bytes()):
                raise ValueError(f'Possible embedded credential requires review: {name}')
        target = CHECKOUT / name
        if not target.is_file() or digest(source) != digest(target):
            selected.append(dict(path=name, bytes=source.stat().st_size, sha256=digest(source)))
    for row in selected:
        source = ROOT / row['path']
        target = CHECKOUT / row['path']
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        assert digest(source) == digest(target), row['path']
    # Inventory the complete publication, including files copied in earlier runs.
    changed = subprocess.check_output(git + ['diff', 'HEAD', '--name-only', '-z']).decode().split('\0')
    untracked = subprocess.check_output(git + ['ls-files', '--others', '--exclude-standard', '-z']).decode().split('\0')
    publication = []
    for name in sorted(set(changed + untracked)):
        target = CHECKOUT / name
        if not name or name == REPORT.relative_to(ROOT).as_posix() or not target.is_file():
            continue
        publication.append(dict(path=name, bytes=target.stat().st_size, sha256=digest(target)))
    report = dict(branch=branch, base_commit=head, workspace_index_sha256=index_hash,
                  publication_policy='Overlay current nonignored files; preserve remote-only files; no force push.',
                  excluded='Raw CT volumes, local image datasets, model weights, dependency caches, wheel downloads and app runtime storage.',
                  inventory_excludes_itself=True, changed_files=len(publication),
                  changed_bytes=sum(row['bytes'] for row in publication), files=publication)
    REPORT.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    destination = CHECKOUT / REPORT.relative_to(ROOT)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPORT, destination)
    assert digest(ROOT / '.git/index') == index_hash, 'Workspace index changed.'
    print(json.dumps({key: value for key, value in report.items() if key != 'files'}, indent=2))


if __name__ == '__main__':
    main()
