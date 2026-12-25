"""Build the GitHub edition, source index and local HTML (Python 3.10 + Pandoc 3)."""
import html
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import urlsplit, unquote

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'
LINK = re.compile(r'\[([^\]\n]+)\]\(([^)\s]+)\)')
TITLE = 'JEPA 发展与实验报告'


def read(path):
    return path.read_text(encoding='utf8')


def save(name, s):
    (DOCS / name).write_bytes((s.rstrip() + '\n').encode('utf8'))


def heading(s):
    return re.sub(r'^#\s*(?:\d\d[ 　·]+)?', '', s.splitlines()[0]).strip()


def category(url):
    host = urlsplit(url).netloc
    if host in ('github.com', 'raw.githubusercontent.com'):
        if '/issues/' in url or '/discussions/' in url or '/pull/' in url:
            return '讨论和变更记录'
        return '项目、源码与版本'
    if host in ('huggingface.co', 'hf.co'):
        return '模型库与数据卡'
    if host in ('x.com', 'teapawt.net', 'www.reddit.com', 'news.ycombinator.com'):
        return '讨论和变更记录'
    if any(x in host for x in ('arxiv', 'openreview', 'proceedings', 'cv-foundation', 'ieee',
                               'aclanthology', 'neurips', 'pmlr', 'hal.science', 'nature.com')):
        return '论文与预印本'
    return '研究机构、项目页及其他'


def paper_index():
    papers = json.loads(read(DOCS / 'papers.json'))
    lines = ['# 论文目录', '', '[报告](REPORT.md) · [BibTeX](references.bib) · [全部来源与讨论](SOURCES.md)', '',
             '本表收录正文中的 56 个不同 arXiv 编号及 LeCun 的 2022 年构想文稿。题名与作者按检索时的元数据整理。'
             '日期取首次提交日或所引文稿日期。BibTeX 以预印本身份著录，不替代正式出版记录。'
             '原文实验所用具体修订版与页码以各章引文为准。OpenReview 有时要求浏览器验证。', '']
    bib, year = [], ''
    for key, p in sorted(papers.items(), key=lambda kv: kv[0] if kv[0][0].isdigit() else '2206'):
        date = p['date']
        new_year = date[-4:]
        if year != new_year:
            year = new_year
            lines.extend(['', '## ' + year, ''])
        url = p.get('url', 'https://arxiv.org/abs/' + key)
        author = ' and '.join(p['authors'])
        first = p['authors'][0] + (' 等' if len(p['authors']) > 1 else '')
        title = p['title']
        tag = key if key[0].isalpha() else 'arXiv' + key.replace('.', '')
        lines.append(f"- [{title}]({url}) · {first} · {date} · `{tag}`")
        bib.extend(['@misc{' + tag + ',', '  title = {{' + title + '}},', '  author = {' + author + '},',
                    '  year = {' + year + '},'])
        if key[0].isdigit():
            bib.extend(['  eprint = {' + key + '},', '  archivePrefix = {arXiv},'])
        else:
            bib.append('  note = {Version ' + p['version'] + '},')
        bib.extend(['  url = {' + url + '}', '}', ''])
    save('PAPERS.md', '\n'.join(lines))
    save('references.bib', '\n'.join(bib))
    return papers


def source_index(chapters, papers):
    links = {}
    for index, name, content in chapters:
        section = name
        fence = False
        for line in content.splitlines():
            if line.startswith('```'):
                fence = not fence
            if fence:
                continue
            if line.startswith('##'):
                section = line.lstrip('# ').strip()
            for label, url in LINK.findall(line):
                if not url.startswith('http'):
                    continue
                entry = links.setdefault(url, dict(group=category(url), label=label, section=section, chapters=[]))
                if index not in entry['chapters']:
                    entry['chapters'].append(index)
    cited = set()
    for url, info in links.items():
        m = re.search(r'arxiv.org/(?:pdf|abs|html)/(\d{4}\.\d{4,5})', url)
        if m or 'openreview.net/pdf/315d43ba' in url:
            key = m[1] if m else 'LeCun2022'
            info['paper'] = key
            cited.add(key)
    if cited != set(papers):
        raise ValueError(f'Update papers.json for {cited ^ set(papers)}')
    lines = ['# JEPA 资料索引', '', '[返回报告](REPORT.md) · [论文题录](PAPERS.md) · [BibTeX](references.bib) · [机器可读 JSON](sources.json)', '',
             f'六章和导读合计 {len(links)} 个不同外链地址。同一论文的不同版本、图表定位和代码入口分别保留。'
             '数字不代表独立论文数量。章节列对应正文中的首次及后续引用，摘录的是首次出现的链接文字。'
             '分类按站点和路径生成，不能代替对研究质量、同行评议或许可证的判断。']
    for group in sorted({item['group'] for item in links.values()}):
        lines.extend(['', '## ' + group, '', '| 章节 | 阅读入口 | 小节 | 站点 |', '|---|---|---|---|'])
        for url, entry in links.items():
            if entry['group'] != group:
                continue
            label = entry['label'].replace('|', '/')
            section = entry['section'].replace('|', '/')
            lines.append(f"| {', '.join(entry['chapters'])} | [{label}]({url}) | {section} | {urlsplit(url).netloc} |")
    save('SOURCES.md', '\n'.join(lines))
    save('sources.json', json.dumps(links, indent=2, ensure_ascii=False))
    return links


def promote(s):
    """Convert local links from docs/chapters/ and shift ATX headings outside code."""
    def fix(m):
        label, url = m.groups()
        if url.startswith(('#', 'http')):
            return m.group(0)
        target = (DOCS / 'chapters' / unquote(url.split('#')[0])).resolve()
        if not target.is_file() or not target.is_relative_to(ROOT):
            raise ValueError(f'Missing source {url}')
        if url.startswith('../'):
            url = url[3:]
        else:
            url = 'chapters/' + url
        return f'[{label}]({url})'

    out = []
    fence = False
    for line in s.splitlines()[1:]:
        if line.startswith('```'):
            fence = not fence
        if not fence:
            line = LINK.sub(fix, line)
            if line.startswith('#'):
                line = '#' + line
        out.append(line)
    if fence:
        raise ValueError('Unclosed code fence')
    return '\n'.join(out).strip()


def pandoc(markdown):
    p = subprocess.run(['pandoc', '--from=gfm+tex_math_dollars', '--to=html5', '--math-method=mathml',
                        '--wrap=none', '--syntax-highlighting=none'], input=markdown, encoding='utf8',
                       capture_output=True, check=True)
    if p.stderr:
        raise ValueError(p.stderr)
    rendered = p.stdout
    # Short HTML tables should not force the page wider than a phone.
    rendered = rendered.replace('<table>', '<div class="table"><table>').replace('</table>', '</table></div>')
    rendered = re.sub(r'(<math [^>]*display="block".*?</math>)', r'<div class="formula">\1</div>', rendered, flags=re.S)
    return re.sub(r'<colgroup>.*?</colgroup>', '', rendered, flags=re.S)


def main():
    files = sorted((DOCS / 'chapters').glob('[0-9][0-9]-*.md'))
    assert [p.name[:2] for p in files] == [f'{i:02}' for i in range(7)]
    chapters = [(path.name[:2], heading(read(path)), read(path)) for path in files]
    papers = paper_index()
    links = source_index(chapters, papers)
    lead = [f'# {TITLE}', '',
            '2026-12-25 · RoomFlight-JEPA · 中文技术综述与可复核实验', '',
            '[离线交互版](JEPA.html) · [来源索引](SOURCES.md) · [论文题录](PAPERS.md) · [BibTeX](references.bib) · [复现实验](REPRODUCE.md) · [仓库](../README.md)', '',
            '在 GitHub 上可用目录按钮跳转，亦可单独打开以下各章。离线版需下载后用现代浏览器打开。', '']
    nav, sections = [], []
    for (index, name, content), file in zip(chapters, files):
        title = f'{index}　{name}'
        lead.append(f'- [{title}](chapters/{file.name})')
        nav.append(f'<a href="#c{index}"><b>{index}</b><span>{html.escape(name)}</span></a>')
        body = promote(content)
        page = f'## {title}\n\n{body}'
        sections.append(page)
    save('REPORT.md', '\n'.join(lead) + '\n\n' + '\n\n'.join(sections))
    data = read(ROOT / 'studies/forecast/results.json')
    panels = []
    for i, part in enumerate(sections):
        content = pandoc(part)
        if i == 6:
            chart = read(ROOT / 'tools/chart.tpl')
            pos = content.find('<table>', content.find('相同的模型，换一个预测跨度'))
            at = content.rfind('<div class="table">', 0, pos)
            if pos < 0 or at < 0:
                raise ValueError('Missing forecast table')
            content = content[:at] + chart + content[at:]
        panels.append(f'<section id="c{i:02}">{content}</section>')
    resources = []
    for url, item in links.items():
        title = ''
        if item.get('paper'):
            metadata = papers[item['paper']]
            title = ' · ' + metadata['title'] + ' / ' + ', '.join(metadata['authors'])
        resources.append('<li><small>' + html.escape('/'.join(item['chapters']) + ' · ' + urlsplit(url).netloc)
                         + '</small><a href="' + html.escape(url, quote=True) + '">'
                         + html.escape(item['label']) + '</a> · ' + html.escape(item['section']) + '<small>' + html.escape(title.lstrip(' ·')) + '</small></li>')
    page = read(ROOT / 'tools/reader.tpl')
    for k, v in {'NAV': '\n'.join(nav), 'CONTENT': '\n'.join(panels), 'TITLE': TITLE,
                 'COUNT': str(len(links)), 'LINKS': '\n'.join(resources), 'FORECAST': data}.items():
        page = page.replace('@@' + k + '@@', v)
    save('JEPA.html', page)
    print(f'Built {len(files)} sections, {len(links)} distinct URLs, {page.count("<math ")} math elements.')


if __name__ == '__main__':
    main()
