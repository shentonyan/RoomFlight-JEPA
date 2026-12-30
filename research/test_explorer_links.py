"""Optional browser regression checks for the self-contained explorer. No server required."""
import os
from pathlib import Path
import unittest

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None

HTML = Path(__file__).resolve().parent / 'results' / 'explorer.html'


@unittest.skipUnless(sync_playwright, 'Optional Playwright package not installed')
class ExplorerLinks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pw = sync_playwright().start()
        cls.addClassCleanup(pw.stop)
        cls.browser = pw.chromium.launch(channel=os.getenv('ROOMFLIGHT_BROWSER'))
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.page = p = self.browser.new_page()
        self.addCleanup(p.close)
        self.errors = []
        p.on('pageerror', lambda exc: self.errors.append(str(exc)))
        p.set_default_timeout(4000)
        # Never touch the user's clipboard, even on a local file.
        p.add_init_script("""Object.defineProperty(navigator, 'clipboard', {
          value: {writeText: async text => {window.copied = text}}
        })""")
        p.goto(HTML.as_uri())

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def snapshot(self):
        return self.page.evaluate("""() => [
          [...document.querySelectorAll('select')].map(s => s.value),
          ...['pairs','rows','batch','map','finding'].map(id => document.getElementById(id).innerHTML)
        ]""")

    def test_both_panels_reload_and_offline_transfer(self):
        p = self.page
        for key, value in dict(pc='shift', pl='42', pb='1', c='shift', t='32', l='47',
                               b='1', g='dark', model='kin', lam='1', outcome='p').items():
            p.select_option('#' + key, value)
        expected = self.snapshot()
        self.assertEqual(expected[0], ['shift', '42', '1', 'shift', '32', '47', '1',
                                       'dark', 'kin', '1', 'p'])
        code = p.evaluate('location.hash')
        self.assertTrue(code.startswith('#rf=1&'))
        p.reload()
        self.assertEqual(self.snapshot(), expected)
        p.click('#copyView')
        self.assertEqual(p.evaluate('window.copied'), code)
        self.assertNotIn('file:', code)
        p.click('#nextPair')
        self.assertNotEqual(p.evaluate('location.hash'), code)
        p.fill('#viewCode', code)
        p.press('#viewCode', 'Enter')
        self.assertEqual(self.snapshot(), expected)

    def test_default_anchor_bad_links_and_manual_copy(self):
        p = self.page
        original = self.snapshot()
        p.goto(HTML.as_uri() + '#pairPanel')
        p.reload()
        self.assertEqual(self.snapshot(), original)
        p.select_option('#model', 'raw')
        self.assertTrue(p.is_disabled('#lam'))
        p.evaluate("() => { navigator.clipboard.writeText = async () => {throw Error('blocked')} }")
        p.click('#copyView')
        code = p.input_value('#viewCode')
        self.assertEqual(code, p.evaluate('location.hash'))
        selected = self.snapshot()
        for bad in [code + '&pc=shift', code.replace('model=raw', 'model=unknown'),
                    '#rf=1&pc=shift', '#rf=99&pc=shift']:
            p.fill('#viewCode', bad)
            p.click('#loadView')
            self.assertEqual(self.snapshot(), selected)
            self.assertEqual(p.evaluate('location.hash'), code)
        p.goto(HTML.as_uri() + '#rf=1&pc=shift')
        p.reload()
        self.assertEqual(self.snapshot(), original)
        self.assertIn('默认样例', p.inner_text('#shareStatus'))

    def test_hosted_example_link_and_hash_navigation(self):
        p = self.page
        url = 'https://roomflight.invalid/experiment/view.html'
        p.route(url + '*', lambda route: route.fulfill(path=HTML, content_type='text/html'))
        p.goto(url + '?private=omitted')
        p.click('#example')
        self.assertIn('#rf=1&', p.url)
        p.click('#copyView')
        link = p.evaluate('window.copied')
        self.assertEqual(link, url + p.evaluate('location.hash'))
        expected = self.snapshot()
        p.goto(link)
        self.assertEqual(self.snapshot(), expected)
        p.click('#nextPair')
        self.assertNotEqual(self.snapshot(), expected)
        p.goto(link)
        p.wait_for_function("document.getElementById('pb').value === '0'")
        self.assertEqual(self.snapshot(), expected)


if __name__ == '__main__':
    unittest.main()
