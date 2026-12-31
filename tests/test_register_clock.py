import unittest
from types import SimpleNamespace

from contact.register_clock import configure, fixed_template


class ClockTests(unittest.TestCase):
    def setUp(self):
        self.marker = 'strftime_now("%d %B %Y")'
        self.tok = SimpleNamespace(chat_template="prefix " + self.marker + " suffix")

    def test_fixed_once(self):
        self.assertEqual(
            fixed_template(self.tok, "smol3"), 'prefix "28 December 2026" suffix'
        )
        self.assertEqual(
            fixed_template(self.tok, "smol3", 30), 'prefix "30 December 2026" suffix'
        )
        self.tok.chat_template += self.marker
        with self.assertRaises(AssertionError):
            fixed_template(self.tok, "smol3")

    def test_native_qwen_template(self):
        with self.assertRaises(AssertionError):
            fixed_template(self.tok, "q4")
        self.tok.chat_template = "unchanged"
        self.assertEqual(fixed_template(self.tok, "q4"), "unchanged")

    def test_restore_even_on_failure(self):
        def fail(tok, items):
            self.assertIn("28 December", tok.chat_template)
            raise ValueError("expected")

        driver = SimpleNamespace(tokenize=fail)
        saved = self.tok.chat_template
        configure(driver, "smol3")
        with self.assertRaises(ValueError):
            driver.tokenize(self.tok, [])
        self.assertEqual(saved, self.tok.chat_template)
