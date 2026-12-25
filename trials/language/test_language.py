"""No recognizer, microphone or GPU is needed for the archived checks."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from language import (CASES, FILES, GRAMMAR, METHODS, Mandarin, hashes, predict,
                      read, robustness, summarize)


class TestLanguage(unittest.TestCase):
    def test_semantics(self):
        parse = Mandarin(read(GRAMMAR)).parse
        self.assertEqual(parse("先飞进亮灯的房间，然后再去关灯的房间"), ['lit', 'dark'])
        self.assertEqual(parse("去亮灯的房间，不对，改去暗的房间"), ['dark'])
        self.assertEqual(parse("不要去亮灯的房间，去暗的房间"), ['dark'])
        for s in ('别去亮的房间', '飞进关灯的房间？', '去关灯的房间，取消',
                  '不要去亮灯的房间，去开灯的房间', '去亮的房间或者去暗的房间'):
            self.assertEqual(parse(s), [])

    def test_main_scores(self):
        rows = read(CASES)
        self.assertEqual(len({r['id'] for r in rows}), len(rows))
        self.assertEqual(sum(r['split'] == 'test' for r in rows), 68)
        archive = read(FILES / 'speech.json')
        self.assertEqual(hashes(), archive['sha256'])
        out = predict(rows, archive['records'])
        self.assertEqual(out, read(FILES / 'predictions.json'))
        self.assertEqual(summarize(out, archive['records']), read(FILES / 'summary.json'))
        for row in out:
            for method in (*METHODS, 'gold'):
                self.assertLessEqual(len(row[method]), 2)
                self.assertTrue(set(row[method]) <= {'lit', 'dark'})

    def test_sensitivity(self):
        archive = read(FILES / 'sensitivity.json')
        records = [r['records'] for r in archive['runs']]
        self.assertEqual(robustness(read(CASES), records), archive)


    def test_frozen_gru_and_overlap(self):
        import torch
        from intent_net import IntentParser, corpus, normalize, score
        torch.set_num_threads(2)
        parse = IntentParser()
        train_set = {s for s, _ in corpus()}
        results = read(FILES / 'intent_predictions.json')
        original = read(CASES)
        self.assertEqual(len(results), len(original))
        for source, row in zip(original, results):
            self.assertEqual(source['id'], row['id'])
            self.assertEqual(source['gold'], row['gold'])
            self.assertEqual(parse(source['text']), row['text_net'])
            self.assertEqual(normalize(source['text']) in train_set, row['seen_train'])
        unseen = [r for r in results if r['split']=='test' and not r['seen_train']]
        self.assertEqual(len(unseen), 63)
        self.assertEqual(score(unseen), read(FILES / 'intent_summary.json')['unseen'])

if __name__ == '__main__':
    unittest.main()
