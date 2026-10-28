"""Read-only source inventory and exact file duplication audit (stdlib only)."""
from collections import Counter, defaultdict
from pathlib import Path
import ast
import hashlib
import json
import os
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
EXCLUDED = {'.git', '.agents', '.codex', '.venv', 'venv', 'node_modules',
            '.project_deps', '__pycache__', '.pytest_cache', '.mplconfig',
            'temp', 'audit'}
CODE = {'.py', '.ps1', '.cmd', '.ipynb', '.html', '.js', '.yaml', '.toml'}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    files, excluded, errors = [], [], []
    def walk_error(error):
        errors.append(str(error))
    for directory, folders, names in os.walk(ROOT, onerror=walk_error, followlinks=False):
        for name in folders[:]:
            path = Path(directory) / name
            if name in EXCLUDED or path.is_symlink():
                excluded.append(path.relative_to(ROOT).as_posix())
                folders.remove(name)
        for name in names:
            path = Path(directory) / name
            try:
                if path.is_symlink():
                    continue
                files.append((path, path.stat().st_size))
            except OSError as error:
                errors.append(str(error))
    by_size = defaultdict(list)
    for path, size in files:
        by_size[size].append(path)
    duplicate_groups = []
    for size, paths in by_size.items():
        if len(paths) < 2:
            continue
        by_hash = defaultdict(list)
        for path in paths:
            try:
                by_hash[sha(path)].append(path.relative_to(ROOT).as_posix())
            except OSError as error:
                errors.append(str(error))
        for digest, matches in by_hash.items():
            if len(matches) > 1:
                duplicate_groups.append(dict(bytes_each=size, sha256=digest, paths=sorted(matches)))
    duplicate_groups.sort(key=lambda g: (-g['bytes_each'] * (len(g['paths']) - 1), g['paths']))
    source_inventory, functions = [], defaultdict(list)
    for path, size in files:
        if path.suffix.lower() not in CODE:
            continue
        relative = path.relative_to(ROOT).as_posix()
        entry = dict(path=relative, bytes=size, sha256=sha(path))
        if path.suffix == '.py':
            try:
                source = path.read_text(encoding='utf-8-sig')
                tree = ast.parse(source)
                entry['lines'] = len(source.splitlines())
                entry['definitions'] = [dict(name=n.name, line=n.lineno) for n in tree.body
                                        if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef))]
                for node in tree.body:
                    if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.end_lineno - node.lineno >= 5:
                        functions[ast.dump(node, include_attributes=False)].append(
                            dict(path=relative, name=node.name, line=node.lineno))
            except (SyntaxError, UnicodeError) as error:
                entry['parse_error'] = str(error)
        if path.suffix == '.ipynb':
            notebook = json.loads(path.read_text(encoding='utf-8'))
            entry['code_cells'] = sum(c['cell_type'] == 'code' for c in notebook['cells'])
            target = OUT / ('notebook_' + path.stem + '.txt')
            target.write_text('\n\n'.join(''.join(c['source']) for c in notebook['cells']
                                         if c['cell_type'] == 'code'), encoding='utf-8')
        source_inventory.append(entry)
    status = subprocess.run(['git', '-c', 'safe.directory=' + ROOT.as_posix(),
                             '-C', str(ROOT), 'status', '--short'],
                            capture_output=True, text=True)
    (OUT/'git_status.txt').write_text(status.stdout + status.stderr, encoding='utf-8')
    summary = dict(files_scanned=len(files), bytes_scanned=sum(s for _, s in files),
                   source_files=len(source_inventory),
                   duplicate_groups=len(duplicate_groups),
                   redundant_file_copies=sum(len(g['paths'])-1 for g in duplicate_groups),
                   redundant_bytes=sum(g['bytes_each']*(len(g['paths'])-1) for g in duplicate_groups),
                   files_by_top_level=dict(Counter(p.relative_to(ROOT).parts[0] for p, _ in files)),
                   excluded_directories=sorted(excluded), errors=errors,
                   limitations=['Archives hashed as files, not unpacked.',
                                'Exact bytes only; visual similarity is not duplicate identity.',
                                'Redundant bytes are logical file sizes, not guaranteed physical disk savings.',
                                'No source, dataset, checkpoint, or Git state is modified.'])
    for name, value in [('inventory.json', source_inventory), ('duplicates.json', duplicate_groups),
                        ('duplicate_definitions.json', [v for v in functions.values() if len(v)>1]),
                        ('scan_summary.json', summary)]:
        (OUT/name).write_text(json.dumps(value, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k != 'excluded_directories'}, indent=2))


if __name__ == '__main__':
    main()
