"""Refresh from the Git index, not the local venv or personal recordings."""
import hashlib
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
paths = subprocess.check_output(['git', '-C', str(root), 'ls-files', '-z']).decode('utf8').split(chr(0))
lines = []
for path in sorted(set(paths) - {'', 'SHA256.txt'}):
    h = hashlib.sha256()
    with (root / path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    lines.append(f'{h.hexdigest()}  {path}')
(root / 'SHA256.txt').write_bytes((chr(10).join(lines) + chr(10)).encode('utf8'))
print(f'{len(lines)} tracked paths hashed. Stage SHA256.txt too.')
