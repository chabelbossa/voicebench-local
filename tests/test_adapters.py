"""Run the real engines on staged data. Separate processes isolate torch thread state."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from voicebench.core import compare, stage, summary
from voicebench.inference import decoder_prompt, load


@unittest.skipUnless(
    os.getenv("VOICEBENCH_INTEGRATION") == "1",
    "Set VOICEBENCH_INTEGRATION=1 with local models and clips",
)
class Live(unittest.TestCase):
    def test_checkpoint_languages(self):
        from transformers import WhisperProcessor
        from transformers.models.whisper.tokenization_whisper import (
            LANGUAGES,
            TO_LANGUAGE_CODE,
        )

        for folder in ["torch", "ct2"]:
            processor = WhisperProcessor.from_pretrained(
                Path("work/models") / folder, local_files_only=True
            )
            for language in [*LANGUAGES, *TO_LANGUAGE_CODE]:
                code = TO_LANGUAGE_CODE.get(language, language)
                with self.subTest(folder=folder, language=language):
                    if code == "yue":
                        with self.assertRaisesRegex(
                            ValueError, "compatible transcription"
                        ):
                            decoder_prompt(processor, language)
                        continue
                    name = "<|iw|>" if code == "he" else f"<|{code}|>"
                    prompt = decoder_prompt(processor, language)
                    self.assertEqual(
                        processor.tokenizer.convert_ids_to_tokens(prompt),
                        [
                            "<|startoftranscript|>",
                            name,
                            "<|transcribe|>",
                            "<|notimestamps|>",
                        ],
                    )
            with self.assertRaisesRegex(ValueError, "Unknown Whisper language"):
                decoder_prompt(processor, "zz")

    @patch.dict(os.environ, {"OMP_NUM_THREADS": "3"})
    def test_ct2_budget_and_feature_threads(self):
        import ctranslate2 as ct
        import torch
        from transformers import WhisperFeatureExtractor

        _, audio = stage(Path("work/clips.json"))
        long_clip = b"".join(audio[1:])[:960000]
        self.assertEqual(len(long_clip), 960000)
        config = {"backend": "ct2", "device": "cpu", "threads": 4, "language": "sw"}
        extract = WhisperFeatureExtractor.__call__
        pools = []

        def measure_threads(*args, **kwargs):
            pools.append((torch.get_num_threads(), torch.get_num_interop_threads()))
            return extract(*args, **kwargs)

        # A second pass suppresses EOS in the real engine to exercise the hard cap.
        whisper = ct.models.Whisper

        class BudgetProbe:
            force_limit = False

            def __init__(self, *args, **kwargs):
                self.engine = whisper(*args, **kwargs)

            def __getattr__(self, name):
                return getattr(self.engine, name)

            def generate(self, *args, **kwargs):
                if self.force_limit:
                    kwargs["suppress_tokens"] = [50257]  # multilingual Whisper EOS
                return self.engine.generate(*args, **kwargs)

        with (
            patch.object(ct.models, "Whisper", BudgetProbe),
            patch.object(WhisperFeatureExtractor, "__call__", measure_threads),
        ):
            run = load(config, Path("work/models/ct2"))
            _, count = run(long_clip)
            self.assertGreater(count, 66)
            self.assertLessEqual(count, 128)
            BudgetProbe.force_limit = True
            self.assertEqual(run(long_clip)[1], 128)
        self.assertEqual(pools, [(4, 1), (4, 1)])

    def test_unavailable_language_writes_no_run(self):
        import yaml

        with tempfile.TemporaryDirectory() as folder:
            for mode, language in (("cpu4", "yue"), ("ct2", "cantonese")):
                source = Path("examples") / (mode + ".yaml")
                config = yaml.safe_load(source.read_text())
                for name in ["model", "manifest"]:
                    config[name] = str((source.parent / config[name]).resolve())
                config["language"] = language
                target = Path(folder) / "invalid.yaml"
                target.write_text(json.dumps(config))
                result = Path(folder) / "bad.json"
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "voicebench",
                        "run",
                        "--config",
                        str(target),
                        "--out",
                        str(result),
                    ],
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 1)
                self.assertIn("compatible transcription prompt", proc.stderr)
                self.assertFalse(result.exists())

    def test_two_engines(self):
        with tempfile.TemporaryDirectory() as folder:
            data = []
            for mode in ("cpu4", "ct2"):
                path = Path(folder) / (mode + ".json")
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "voicebench",
                        "run",
                        "--config",
                        f"examples/{mode}.yaml",
                        "--out",
                        str(path),
                    ],
                    check=True,
                )
                data.append(json.loads(path.read_text()))
                self.assertGreater(summary(data[-1])["n"], 0)
                self.assertTrue(any(r["text"].strip() for r in data[-1]["rows"]))
            with self.assertRaises(ValueError):
                compare(*data)
            self.assertIn("backend", compare(*data, systems=True)["changed"])
