"""Offline integrity and demo check using only the Python standard library."""
import base64
import csv
import hashlib
import json
from pathlib import Path
from itertools import product

ROOT = Path(__file__).resolve().parent


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read_table(name):
    with (ROOT / name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def verify_cases(rows, combos, layouts):
    tasks = set(product(range(layouts), (0, 1), ('lit', 'dark')))
    expected = {(c, m, s, *task) for c, m, s in combos for task in tasks}
    actual = {(r['condition'], r['method'], int(r['seed']), int(r['layout']),
               int(r['left_lit']), r['goal']) for r in rows}
    require(expected == actual and len(actual) == len(rows), 'Incomplete task grid')
    require(all(r['reason'] in ('success', 'wrong', 'timeout', 'collision') and
                int(r['success']) == (r['reason'] == 'success') for r in rows),
            'Inconsistent success flag')


def main():
    records = (ROOT / 'SHA256.txt').read_text(encoding='utf-8').splitlines()
    names = [line.split('  ', 1)[1] for line in records]
    require(len(names) == len(set(names)) and 'matched/episodes.csv' in names and
            'studies/forecast/pairs.csv' in names, 'Incomplete or duplicate checksum list')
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
    seeds = [11, 22, 33]
    primary = list(product(('id', 'shift'), ('bc', 'jepa', 'reg', 'shuffle', 'pixel'), seeds))
    verify_cases(rows, primary + [('mask', 'jepa', s) for s in seeds], 48)
    for seed in seeds:
        verify_cases(read_table(f'matched/stress-{seed}.csv'),
                     product(('plain', 'narrow', 'dim', 'both'), ('bc', 'jepa'), [seed]), 24)
    probe = read_table('matched/probe.csv')
    expected = set(product(('jepa', 'shuffle'), seeds, range(96)))
    require(len(probe) == len(expected) and expected ==
            {(r['method'], int(r['seed']), int(r['layout'])) for r in probe}, 'Bad action pairs')
    forecast = read_table('studies/forecast/pairs.csv')
    expected = set(product(('normal', 'dim'), (.5, 1.25, 1.8), (1, 2, 3), range(128)))
    require(len(forecast) == len(expected) and expected ==
            {(r['exposure'], float(r['speed']), int(r['steps']), int(r['layout']))
             for r in forecast}, 'Bad forecast grid')
    print('8,640 flights, 576 action pairs and 2,304 multi-step pairs cover their expected grids.')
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
