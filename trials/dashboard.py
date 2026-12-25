"""Compile the self-contained results reader from the archived records."""
import json
from pathlib import Path
from .summary import HERE, REFERENCE, read, summarize
from .confirm import analyze
from .summary import read_csv


def build():
    data = summarize(REFERENCE)
    data['confirm'] = analyze(read_csv(REFERENCE/'confirmation.csv'))
    data['timing'] = read(REFERENCE/'latency.json')['times']
    text = (HERE/'dashboard.tpl').read_text(encoding='utf8')
    blob = json.dumps(data,ensure_ascii=False,allow_nan=False).replace('<',r'\u003c')
    return text.replace('@@PAYLOAD@@',blob)


if __name__=='__main__':
    (REFERENCE/'dashboard.html').write_bytes(build().encode('utf8'))
