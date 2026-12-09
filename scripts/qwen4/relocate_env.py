"""Relocate the PEAR Python environments extracted from a COS archive."""
import os
from pathlib import Path
import sys

runtime = Path(sys.argv[1]).resolve()
cos = Path(sys.argv[2]).resolve()
old_root = '/run/ti/genalyu/pear-rl'
if not (runtime / 'envs/verl/pyvenv.cfg').is_file():
    raise FileNotFoundError(runtime / 'envs/verl/pyvenv.cfg')
replacements = {
    old_root + '/src/pear-dfcd6610/3rdparty/verl/src': str(runtime.parent / 'verl'),
    old_root + '/src/pear-dfcd6610': str(cos / 'wm-pear'),
    old_root + '/src/LIBERO': str(cos / 'pear-rl/src/LIBERO'),
    old_root + '/src/VeOmni': str(cos / 'pear-rl/src/VeOmni'),
    old_root + '/datasets': str(cos / 'pear-rl/datasets'),
    old_root: str(runtime),
}

def relocate(value):
    for old, new in replacements.items():
        value = value.replace(old, new)
    return value

for path in (runtime / 'envs').rglob('*'):
    if path.is_symlink():
        target = os.readlink(path)
        fixed = relocate(target)
        if fixed != target:
            path.unlink()
            path.symlink_to(fixed)
    elif path.is_file():
        if (path.name in {'pyvenv.cfg', 'config.yaml'}
                or path.suffix == '.pth' or path.name.startswith('__editable___')):
            original = path.read_text()
            updated = relocate(original)
            if updated != original:
                path.write_text(updated)
        elif path.parent.name == 'bin':
            with path.open('rb') as file:
                first_line = file.readline(512)
                if first_line.startswith(b'#!' + old_root.encode()):
                    rest = file.read()
                else:
                    continue
            first_line = relocate(first_line.decode()).encode()
            path.write_bytes(first_line + rest)

bin_dir = runtime / 'bin'
bin_dir.mkdir(exist_ok=True)
p = bin_dir / 'libero-python'
p.write_text(relocate((cos / 'pear-rl/bin/libero-python').read_text()))
p.chmod(0o755)
