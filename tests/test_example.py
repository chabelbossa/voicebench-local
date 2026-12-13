import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from voicebench.cli import main
from voicebench.sample import load_example, metrics


class Example(unittest.TestCase):
    def test_numbers(self):
        a = load_example()
        by_mode = metrics(a)
        self.assertEqual(
            [round(x["p90_s"], 3) for x in by_mode],
            [1.622, 1.508, 2.663, 1.219, 1.272, 1.985, 1.047, 2.032],
        )
        for r, run in zip(by_mode, a["runs"]):
            self.assertAlmostEqual(r["wer"], 1 / 9)
            self.assertAlmostEqual(r["cer"], 16 / 670)
            self.assertEqual(r["same_as_first"], 20)
            self.assertEqual(len(run["rows"]), 20)
            for row in run["rows"]:
                self.assertEqual(
                    set(row),
                    {"seconds", "words", "characters", "word_edits", "char_edits"},
                )
        a["runs"][1]["rows"].pop()
        with self.assertRaises(ValueError):
            metrics(a)

    def test_demo_cli(self):
        with tempfile.TemporaryDirectory() as t:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main(["example"]), 0)
            self.assertEqual(len(json.loads(output.getvalue())), 8)
            target = Path(t) / "test.html"
            self.assertEqual(main(["example", "--out", str(target)]), 0)
            html = target.read_text()
            self.assertIn("140 of 140", html)
            self.assertIn("reversed configuration order", html)
            self.assertEqual(html.count("<details>"), 8)
            self.assertNotIn("bateesa-train-", html)
