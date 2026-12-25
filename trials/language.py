"""Finite Mandarin intent grammar for independent RoomFlight episodes.

No microphone, external services, model weights or motion control. Real audio
and mid-flight replanning are deliberately outside this offline language test.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess

BASE = Path(__file__).resolve().parent
FILES = BASE / 'language'
GRAMMAR = FILES / 'grammar.json'
CASES = BASE / 'language_data.json'
METHODS = ('text_exact', 'text_rule', 'tts_exact', 'tts_rule')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, obj):
    path.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2) + '\n').encode('utf-8'))


class Mandarin:
    """The two-target vocabulary is shared by the text and speech parsers."""

    def __init__(self, spec):
        self.exact = {v: [k] for k, v in spec['exact'].items()}
        slots = spec['slots'].copy()
        self.targets = {word: k for k in ('lit', 'dark') for word in slots[k]}
        slots['target'] = list(self.targets)
        self.patterns = []
        for form, names in spec['forms'].items():
            pattern = ''
            for name in names:
                slot = name.rstrip('?')
                group = '(' if slot == 'target' else '(?:'
                pattern += group + '|'.join(map(re.escape, slots[slot])) + ')'
                if name.endswith('?'):
                    pattern += '?'
            self.patterns.append((form, re.compile(pattern)))

    def parse(self, text, method='rule'):
        text = re.sub(r'[\s，,。！!]', '', text)
        if method == 'exact':
            return self.exact.get(text, [])
        if method != 'rule':
            raise ValueError(method)
        # Reject ambiguity, including multiple conflicting parse trees.
        decisions = set()
        for form, pattern in self.patterns:
            hit = pattern.fullmatch(text)
            if not hit:
                continue
            goals = tuple(self.targets[x] for x in hit.groups())
            if form.startswith('reject_'):
                return []
            if form == 'negate_choose' and goals[0] == goals[1]:
                return []
            if form in ('revise', 'negate_choose'):
                goals = goals[-1:]
            decisions.add(goals)
        return list(decisions.pop()) if len(decisions) == 1 else []


def synthesize(rows, variant=None):
    # The synthesizer sees neither expected labels nor task categories.
    stdin = json.dumps([dict(id=r['id'], text=r['text']) for r in rows]).encode()
    if variant is None:
        extra = [str(FILES / 'speech.ps1')]
    else:
        babble, rate = variant
        extra = [str(FILES / 'speech_sensitivity.ps1'), '-BabbleSeconds', str(babble),
                 '-Rate', str(rate)]
    proc = subprocess.run(
        ['powershell.exe', '-NoProfile', '-NonInteractive', '-File',
         *extra, '-GrammarPath', str(GRAMMAR)],
        check=True, input=stdin, stdout=subprocess.PIPE, timeout=180,
    )
    return [json.loads(line) for line in proc.stdout.decode('utf8').splitlines() if line]


def predict(rows, transcripts):
    parser = Mandarin(read(GRAMMAR))
    if [r['id'] for r in rows] != [r['id'] for r in transcripts]:
        raise ValueError('Speech and command IDs differ')
    if len(set(r['text'] for r in rows)) != len(rows):
        raise ValueError('Duplicate utterance')
    result = []
    for row, heard in zip(rows, transcripts):
        update = row.copy()
        for method in ('exact', 'rule'):
            update['text_' + method] = parser.parse(row['text'], method)
            record = heard[method]
            update['tts_' + method] = parser.parse(
                record['transcript'] if record['accepted'] else '', method)
        result.append(update)
    return result


def evaluate(rows, method):
    valid = [r for r in rows if r['gold']]
    invalid = [r for r in rows if not r['gold']]
    return dict(n=len(rows), correct=sum(r[method] == r['gold'] for r in rows),
                valid=len(valid), valid_hit=sum(r[method] == r['gold'] for r in valid),
                wrong_accept=sum(bool(r[method]) and r[method] != r['gold'] for r in valid),
                false_reject=sum(not r[method] for r in valid),
                invalid=len(invalid), false_accept=sum(bool(r[method]) for r in invalid))


def summarize(rows, transcripts):
    summary = {}
    for split in ['dev', 'test']:
        selected = [r for r in rows if r['split'] == split]
        if not selected:
            continue
        totals = {m: evaluate(selected, m) for m in METHODS}
        for grammar in ('exact', 'rule'):
            times = [a[grammar]['ms'] for a, b in zip(transcripts, rows) if b['split'] == split]
            totals['tts_' + grammar]['median_asr_ms'] = round(statistics.median(times), 4)
        families = {}
        for family, n in Counter(r['family'] for r in selected).items():
            sub = [r for r in selected if r['family'] == family]
            families[family] = dict(n=n, **{m: evaluate(sub, m)['correct'] for m in METHODS})
        summary[split] = {'methods': totals, 'by_family': families}
    return summary


def hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (CASES, GRAMMAR, FILES / 'speech.ps1')}


VARIANTS = [(4, 0), (4, 0), (4, 0), (12, 0), (12, -2), (12, 2)]


def robustness(rows, batches):
    """Post-hoc timeout and speech-rate probes on exactly the same prompts."""
    if len(batches) != len(VARIANTS):
        raise ValueError("Missing speech sensitivity run")
    checks = hashes()
    checks["speech_sensitivity.ps1"] = hashlib.sha256((FILES / "speech_sensitivity.ps1").read_bytes()).hexdigest()
    output = {'sha256': checks, 'runs': []}
    for (timeout, rate), records in zip(VARIANTS, batches):
        preds = predict(rows, records)
        summary = summarize(preds, records)['test']
        output['runs'].append(dict(babble_seconds=timeout, rate=rate, summary=summary,
                                   records=records))
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--command', help='Parse one Mandarin instruction without audio')
    p.add_argument('--synthesize', action='store_true', help='Windows: regenerate synthetic audio in RAM')
    p.add_argument('--sensitivity', action='store_true', help='Also compare timeout and speech rate')
    p.add_argument('--output', type=Path, default=Path('runs/language'))
    args = p.parse_args()
    if args.command is not None:
        print(json.dumps(Mandarin(read(GRAMMAR)).parse(args.command)))
        return
    if args.output.resolve() == FILES:
        p.error('Write new experiments outside the reference directory')
    args.output.mkdir(parents=True, exist_ok=True)
    rows = read(CASES)
    if args.synthesize:
        archive = {'sha256': hashes(), 'records': synthesize(rows)}
    else:
        archive = read(FILES / 'speech.json')
        if archive['sha256'] != hashes():
            raise ValueError('Speech inputs have changed. Run --synthesize for these new inputs.')
    preds = predict(rows, archive['records'])
    report = summarize(preds, archive['records'])
    write(args.output / 'speech.json', archive)
    write(args.output / 'predictions.json', preds)
    write(args.output / 'summary.json', report)
    if args.sensitivity:
        if args.synthesize:
            batches = [synthesize(rows, v) for v in VARIANTS]
        else:
            stored = read(FILES / 'sensitivity.json')
            batches = [r['records'] for r in stored['runs']]
        results = robustness(rows, batches)
        if not args.synthesize and stored != results:
            raise ValueError('Speech sensitivity check differs from published results')
        write(args.output / 'sensitivity.json', results)
        for r in results['runs']:
            print(r['babble_seconds'], r['rate'], r['summary']['methods']['tts_rule'])
    print(json.dumps({k: v['methods'] for k, v in report.items()}, indent=2))


if __name__ == '__main__':
    main()
