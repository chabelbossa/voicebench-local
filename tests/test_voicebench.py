import contextlib
import copy
import io
import json
import math
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from voicebench.cli import main
from voicebench.core import compare, measure, model_hash, summary, validate
from voicebench.scores import edits, errors, normalize, summarize
from voicebench.views import comparison, render


class Scores(unittest.TestCase):
    def test_accents(self):
        self.assertEqual(normalize("  TO\u0301...Tò! "), "tó tò")
        self.assertEqual(errors("tó", "tò")["char_edits"], 1)

    def test_edit_distance(self):
        self.assertEqual(edits("kitten", "sitting"), 3)
        self.assertEqual(edits([], ["a"]), 1)
        self.assertEqual(errors("one", "a b c")["word_edits"], 3)
        self.assertEqual(errors("a b", "ab")["char_edits"], 0)
        self.assertEqual(errors("one", "")["word_edits"], 1)
        with self.assertRaises(ValueError):
            errors("!!!", "")

    def test_micro_rates_and_percentiles(self):
        a = [{"reference": "one", "text": "", "samples": 16000, "seconds": 1}]
        a.extend(
            {
                "reference": "one two three",
                "text": "one two three",
                "samples": 16000,
                "seconds": i,
            }
            for i in range(2, 11)
        )
        s = summarize(a)
        self.assertAlmostEqual(s["wer"], 1 / 28)
        self.assertEqual((s["p90_s"], s["p95_s"], s["median_s"]), (9, 10, 5.5))
        self.assertEqual(s["rtf"], 5.5)
        self.assertAlmostEqual(s["audio_per_s"], 1 / 5.5)


class Run(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        (self.root / "model").mkdir()
        (self.root / "model" / "test").write_bytes(b"test")
        self.config = {
            "model": "model",
            "manifest": "clips.json",
            "backend": "torch",
            "device": "cpu",
            "threads": 2,
            "repeats": 2,
            "language": "sw",
        }
        self.clips = [
            {"id": f"i{i}", "wav": f"{i}.wav", "reference": f"Reference {i}"}
            for i in range(3)
        ]
        self.clips[1]["reference"] = "<img src=x onerror=alert(1)>"
        self.write_manifest()
        for i in range(3):
            self.wav(i)
        self.a = self.run_stub()

    def wav(self, i, rate=16000, n=160):
        with wave.open(str(self.root / f"{i}.wav"), "wb") as f:
            f.setparams((1, 2, rate, n, "NONE", "NONE"))
            f.writeframes(bytes([i, 0]) * n)

    def write_manifest(self):
        (self.root / "clips.json").write_text(json.dumps(self.clips))

    def run_stub(self):
        return measure(
            self.config,
            self.root,
            lambda *_: lambda pcm: (f"<script>{pcm[0]}</script>", 3),
        )

    def test_cold_excluded(self):
        self.a["cold"]["seconds"] = 1e6
        self.assertEqual(summary(self.a)["n"], 4)
        self.assertLess(summary(self.a)["p95_s"], 1e6)
        self.assertEqual([x["id"] for x in self.a["rows"]], ["i1", "i2", "i1", "i2"])

    def test_reject_unpaired(self):
        for key, value in [
            ("samples", 161),
            ("id", "different"),
            ("pcm_sha256", "a" * 64),
            ("reference", "changed"),
        ]:
            b = copy.deepcopy(self.a)
            b["suite"][0][key] = value
            if key == "id":
                b["cold"]["id"] = value
            with self.assertRaises(ValueError):
                compare(self.a, b, True)
        for field, value in [("language", "en"), ("repeats", 3)]:
            b = self.run_stub() if field == "language" else None
            if b is None:
                self.config["repeats"] = 3
                b = self.run_stub()
            b["settings"][field] = value
            with self.assertRaises(ValueError):
                compare(self.a, b, True)

    def test_system_guard(self):
        b = copy.deepcopy(self.a)
        b["settings"]["threads"] = 3
        self.assertEqual(compare(self.a, b)["identical_text"], 4)
        b["settings"]["device"] = "mps"
        with self.assertRaises(ValueError):
            compare(self.a, b)
        b = copy.deepcopy(self.a)
        b["model_sha256"] = "a" * 64
        with self.assertRaises(ValueError):
            compare(self.a, b)
        self.assertEqual(compare(self.a, b, True)["changed"], ["model_sha256"])
        b = copy.deepcopy(self.a)
        b["host"]["os"] = "another"
        with self.assertRaises(ValueError):
            compare(self.a, b)
        (self.root / "model" / "another").write_text("more")
        self.assertNotEqual(model_hash(self.root / "model"), self.a["model_sha256"])

    def test_reject_corruption(self):
        for x in [math.nan, math.inf, -1, 0, True]:
            b = copy.deepcopy(self.a)
            b["rows"][0]["seconds"] = x
            with self.assertRaises(ValueError):
                validate(b)
        self.a["rows"].reverse()
        with self.assertRaises(ValueError):
            validate(self.a)
        self.a["rows"].pop()
        with self.assertRaises(ValueError):
            validate(self.a)

    def test_reject_bad_audio_or_id(self):
        self.wav(2, 8000)
        with self.assertRaises(ValueError):
            self.run_stub()
        self.wav(2, n=480001)
        with self.assertRaises(ValueError):
            self.run_stub()
        self.wav(2)
        self.clips[2]["id"] = "i1"
        self.write_manifest()
        with self.assertRaises(ValueError):
            self.run_stub()
        self.clips[2]["id"] = "i2"
        self.clips[2]["wav"] = "0.wav"
        self.write_manifest()
        with self.assertRaises(ValueError):
            self.run_stub()

    def test_html_escape(self):
        html = render(self.a)
        self.assertNotIn("<img", html)
        self.assertNotIn("<script>", html)
        self.assertIn("&lt;script&gt;", html)

    def test_pcm_precision_and_chunk_sizes(self):
        path = self.root / "2.wav"
        raw = path.read_bytes()

        def wrap(chunks):
            return b"RIFF" + (len(chunks) + 4).to_bytes(4, "little") + b"WAVE" + chunks

        # Odd-length ancillary chunk with a padding byte.
        path.write_bytes(wrap(b"JUNK\1\0\0\0Z\0" + raw[12:]))
        self.assertEqual(self.run_stub()["suite"], self.a["suite"])
        for malformed in (
            raw[:34] + b"\x0c" + raw[35:],
            raw[:40] + (319).to_bytes(4, "little") + raw[44:],
            raw[:-1],
            wrap(raw[12:] + raw[36:]),
            wrap(raw[12:36]),
        ):
            path.write_bytes(malformed)
            with self.assertRaises(ValueError):
                self.run_stub()

    def test_extensible_valid_bits(self):
        path = self.root / "2.wav"
        raw = path.read_bytes()
        # WAVE_FORMAT_EXTENSIBLE, mono front centre, PCM sub-format.
        ext = bytes.fromhex("1600 1000 04000000 0100000000001000800000aa00389b71")
        valid = (
            b"RIFF"
            + (len(raw) + 16).to_bytes(4, "little")
            + raw[8:16]
            + bytes.fromhex("28000000 feff")
            + raw[22:36]
            + ext
            + raw[36:]
        )
        path.write_bytes(valid)
        self.assertEqual(self.run_stub()["suite"], self.a["suite"])
        path.write_bytes(valid[:38] + b"\x0c" + valid[39:])
        with self.assertRaises(ValueError):
            self.run_stub()

    def test_comparison_report(self):
        other = copy.deepcopy(self.a)
        other["rows"][0]["text"] = '<img alt="test">'
        other["rows"][1]["seconds"] += 5
        other["host"]["os"] = '<div id="example">'
        result = compare(self.a, other, systems=True)
        html = comparison(self.a, other, result)
        self.assertIn("Descriptive only", html)
        self.assertIn("3 / 4", html)
        self.assertNotIn("<script>", html)
        self.assertNotIn("<img", html)
        self.assertNotIn('id="example"', html)
        self.assertIn("&lt;img", html)
        self.assertIn("2 / i1", html)

    def test_strict_artifacts(self):
        for change in [
            {"created": "invalid"},
            {"fake": None},
            {"created": "2026-01-01"},
        ]:
            with self.assertRaises(ValueError):
                validate(self.a | change)
        self.a["rows"][0]["reference"] = "not allowed"
        with self.assertRaises(ValueError):
            validate(self.a)
        (self.root / "clips.json").write_text('[{"id":"one","id":"two"}]')
        with self.assertRaisesRegex(ValueError, "Duplicate JSON"):
            self.run_stub()

    def test_cli(self):
        path = self.root / "cfg.yml"
        path.write_text(json.dumps(self.config))
        out = str(self.root / "report.json")
        args = ["run", "--config", str(path), "--out", out]
        with (
            patch("voicebench.inference.load", return_value=lambda pcm: ("text", 1)),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(main(args), 0)
            before = Path(out).read_bytes()
            self.assertEqual(main(args), 1)
            self.assertEqual(Path(out).read_bytes(), before)
            self.assertEqual(main(["report", out, "--out", out + ".html"]), 0)
            self.assertEqual(main(["compare", out, out]), 0)
            self.assertEqual(main(["report", out]), 0)
            pair = out + ".pair.html"
            self.assertEqual(main(["compare", out, out, "--out", pair]), 0)
            self.assertIn("Paired observations", Path(pair).read_text())
            self.assertEqual(main(["compare", out, out, "--out", pair]), 1)
            path.write_text("device: cpu\ndevice: mps\n")
            self.assertEqual(main([*args[:-1], out + ".bad"]), 1)
            self.assertFalse(Path(out + ".bad").exists())

    def test_invalid_settings(self):
        for key, value in [
            ("threads", 0),
            ("repeats", True),
            ("backend", "gpu"),
            ("device", "cuda"),
            ("extra", "oops"),
        ]:
            with self.assertRaises(ValueError):
                measure({**self.config, key: value}, self.root)
        with self.assertRaises(ValueError):
            measure({**self.config, "backend": "ct2", "device": "mps"}, self.root)
