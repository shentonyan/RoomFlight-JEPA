"""One fixed CPU GRU fit on synthetic Mandarin grammar strings, no test-derived vocabulary."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import time

import torch
from torch import nn

BASE = Path(__file__).resolve().parent
FILES = BASE / 'language'
GRAMMAR = FILES / 'grammar.json'
LABELS = [[], ['lit'], ['dark'], ['lit', 'lit'], ['lit', 'dark'], ['dark', 'lit'], ['dark', 'dark']]
SEED = 674291
TRAIN = 6144
EPOCHS = 7
BATCH = 128


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def save(path, obj):
    path.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2) + '\n').encode('utf8'))


def normalize(text):
    return re.sub(r'[\s，,。！!]', '', text)


def corpus():
    """Use the published grammar only. Never call the test reader from here."""
    g = read(GRAMMAR)
    rng = random.Random(SEED)
    names = list(g['forms'])
    weights = dict(sequence=40, single=12, negate_choose=12, revise=12,
                   reject_negative=6, reject_either=6, reject_stop=6, reject_cancel=6)
    result = []
    while len(result) < TRAIN:
        form = rng.choices(names, weights=[weights[n] for n in names])[0]
        words, goals = [], []
        for entry in g['forms'][form]:
            if entry.endswith('?') and rng.random() < .5:
                continue
            key = entry.rstrip('?')
            if key == 'target':
                key = rng.choice(('lit', 'dark'))
                goals.append(key)
            words.append(rng.choice(g['slots'][key]))
        if form.startswith('reject_') or (form == 'negate_choose' and goals[0] == goals[1]):
            goals = []
        elif form in ('negate_choose', 'revise'):
            goals = goals[-1:]
        result.append((''.join(words), LABELS.index(goals)))
    return result


class IntentNet(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.embedding = nn.Embedding(n, 24, padding_idx=0)
        self.encoder = nn.GRU(24, 48, batch_first=True)
        self.head = nn.Linear(48, len(LABELS))

    def forward(self, x):
        h, _ = self.encoder(self.embedding(x))
        end = (x != 0).sum(1).clamp_min(1) - 1
        return self.head(h[torch.arange(len(h)), end])


def tokens(texts, vocab):
    x = torch.zeros(len(texts), max(1, max(map(len, texts))), dtype=torch.long)
    for i, s in enumerate(texts):
        x[i, :len(s)] = torch.tensor([vocab.get(c, 1) for c in s], dtype=torch.long)
    return x


def train(dest):
    torch.manual_seed(SEED)
    rows = corpus()
    vocab = {c: i+2 for i, c in enumerate(sorted(set(''.join(x for x, _ in rows))))}
    x = tokens([x for x, _ in rows], vocab)
    y = torch.tensor([y for _, y in rows])
    model = IntentNet(len(vocab) + 2)
    opt = torch.optim.AdamW(model.parameters(), lr=.004)
    history = []
    start = time.perf_counter()
    for epoch in range(EPOCHS):
        correct = 0
        for batch in torch.randperm(TRAIN).split(BATCH):
            scores = model(x[batch])
            loss = nn.functional.cross_entropy(scores, y[batch])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            correct += int((scores.argmax(1) == y[batch]).sum())
        history.append(correct)
        print(epoch+1, correct, TRAIN, flush=True)
    elapsed = time.perf_counter() - start
    # NPZ weights avoid Python pickle and the repository's global *.pt exclusions.
    import numpy as np
    np.savez(dest / 'intent_weights.npz', **{k: v.detach().numpy() for k, v in model.state_dict().items()})
    save(dest / 'intent_fit.json', dict(seed=SEED, examples=TRAIN, unique=len(set(s for s,_ in rows)),
         epochs=EPOCHS, batch=BATCH, cpu_threads=torch.get_num_threads(), torch=str(torch.__version__),
         n_params=sum(p.numel() for p in model.parameters()), seconds=elapsed, online_hits=history,
         grammar_hash=hashlib.sha256(GRAMMAR.read_bytes()).hexdigest(), vocab=vocab, labels=LABELS))


class IntentParser:
    def __init__(self, directory=FILES):
        import numpy as np
        meta = read(Path(directory) / 'intent_fit.json')
        assert meta['labels'] == LABELS
        self.vocab = meta['vocab']
        self.net = IntentNet(len(self.vocab) + 2).eval()
        with np.load(Path(directory) / 'intent_weights.npz', allow_pickle=False) as ck:
            self.net.load_state_dict({k:torch.from_numpy(ck[k]) for k in ck.files})

    @torch.inference_mode()
    def __call__(self, text):
        x = tokens([normalize(text)], self.vocab)
        return LABELS[int(self.net(x).argmax())].copy()


def score(rows):
    valid = [r for r in rows if r['gold']]
    return dict(n=len(rows), correct=sum(r['gold']==r['text_net'] for r in rows),
                valid=len(valid), valid_hit=sum(r['gold']==r['text_net'] for r in valid),
                wrong_accept=sum(bool(r['text_net']) and r['text_net']!=r['gold'] for r in valid),
                false_reject=sum(not r['text_net'] for r in valid), invalid=len(rows)-len(valid),
                false_accept=sum(bool(r['text_net']) and not r['gold'] for r in rows))


def evaluate(source, dest):
    # The first access to held-out utterances is after fitting and saving.
    train_text = {s for s, _ in corpus()}
    infer = IntentParser(source)
    rows = read(BASE / 'language_data.json')
    timings = []
    for row in rows:
        text = normalize(row['text'])
        row['seen_train'] = text in train_text
        start = time.perf_counter()
        row['text_net'] = infer(text)
        timings.append(1000*(time.perf_counter()-start))
    data = [r for r in rows if r['split']=='test']
    report = dict(test=score(data), unseen=score([r for r in data if not r['seen_train']]),
                  overlap_ids=[r['id'] for r in data if r['seen_train']],
                  dev=score([r for r in rows if r['split']=='dev']),
                  median_parse_ms=statistics.median(timings),
                  test_by_family={f:score([r for r in data if r['family']==f])
                                  for f in sorted(set(r['family'] for r in data))})
    save(dest / 'intent_predictions.json', rows)
    save(dest / 'intent_summary.json', report)
    print(json.dumps(report, indent=2))


def main():
    torch.set_num_threads(2)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train', action='store_true')
    p.add_argument('--command')
    p.add_argument('--output', type=Path, default=Path('runs/intent'))
    args = p.parse_args()
    if args.output.resolve() == FILES:
        p.error('Use a separate directory')
    if args.command is not None:
        print(IntentParser()(args.command))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    if args.train:
        train(args.output)
    evaluate(args.output if args.train else FILES, args.output)


if __name__ == '__main__':
    main()
