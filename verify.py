"""Offline integrity and demo check using only the Python standard library."""
import base64
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def require(ok, label):
    if not ok:
        raise ValueError(label)


def main():
    records = (ROOT / 'SHA256.txt').read_text(encoding='utf-8').splitlines()
    for record in records:
        expected, name = record.split('  ', 1)
        path = (ROOT / name).resolve()
        require(path.is_relative_to(ROOT), 'Invalid path')
        with path.open('rb') as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        require(digest.hexdigest() == expected, f'Checksum mismatch for {name}')
    print(f'{len(records)} files passed checksum verification.')
    with (ROOT / 'matched/episodes.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    index = {(r['condition'], r['method'], int(r['seed']), int(r['layout']),
              int(r['left_lit']), r['goal']): r for r in rows}
    require(len(rows) == len(index) == 6336, 'Missing or duplicated trials')
    for stem, kind, layout in [('RoomFlight', 'id', 0), ('RoomFlight-Compare', 'shift', 3)]:
        content = (ROOT / 'demos' / (stem + '.html')).read_text(encoding='utf-8')
        data, _ = json.JSONDecoder().raw_decode(content.split('const DATA=', 1)[1])
        require(len(data['episodes']) == 2, 'Expected two replays')
        for ep in data['episodes']:
            require(ep['layout'] == layout, 'Incorrect demo layout')
            method = {'BC + JEPA': 'jepa', 'BC': 'bc'}[ep['method']]
            key = (kind, method, 11, layout, ep['left_lit'], ep['goal'])
            ref = index[key]
            require(ref['reason'] == ep['reason'], f'Unexpected outcome {key}')
            require(abs(float(ref['last_x']) - ep['last_x']) < .01, f'Trajectory deviation {key}')
            audio = base64.b64decode(ep['wav'].split(',', 1)[1], validate=True)
            require(audio == (ROOT / 'voice' / (ep['goal'] + '.wav')).read_bytes(),
                    f'Unexpected audio {key}')
    print('6,336 unique trials. Both demos match the benchmark and synthetic voices.')


if __name__ == '__main__':
    main()
