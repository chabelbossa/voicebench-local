"""Download the pinned Kinyarwanda checkpoint, then convert its weights locally."""

import argparse
import hashlib
import shutil
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, help="Model output folder")
    p.add_argument(
        "--offline",
        action="store_true",
        help="Convert a previously staged torch/ subdirectory",
    )
    args = p.parse_args()
    src = args.directory / "torch"
    dst = args.directory / "ct2"
    hashes = {
        "config.json": "524802a1cc29bf11ef86dd69619d8cf237be54e5d514e3126123ca7821dc1ebe",
        "merges.txt": "78f27f801feb4283ae969d4cadacb28fc051b655647402b1a252c7079ea11c46",
        "normalizer.json": "bf1c507dc8724ca9cf9903640dacfb69dae2f00edee4f21ceba106a7392f26dd",
        "preprocessor_config.json": "9b5cd03a36fbb8a627c64d98a5b5b126ead95a77720723944487311f0110b666",
        "pytorch_model.bin": "57b4385fc0b6df600c35de74aeec2f11747f0c6ad31393c1ff64447e67389146",
        "special_tokens_map.json": "87870d95726faac1641b583cbbb6d8a0c22deab726bcaeac9bb06c350bc638b1",
        "tokenizer_config.json": "96517041b75e6037309356564e6038c9f94554e140d1c3495ae64ab4ef6f006f",
        "vocab.json": "e2aa043ef015641d363d8288e7c241c85e36a5c761fb303598e0710233344387",
    }
    files = list(hashes)
    if not args.offline:
        from huggingface_hub import snapshot_download

        if src.exists():
            p.error("Choose a fresh directory or use --offline")
        snapshot_download(
            repo_id="DigitalUmuganda/whisper_small_kinyarwanda",
            revision="e29a6667dc1dad18ae9c2177492cd0022c6e5ad5",
            allow_patterns=files,
            local_dir=src,
        )
    unexpected = {x.name for x in src.iterdir()} - set(files) - {".cache"}
    if unexpected:
        p.error("Unexpected model files. Use an isolated directory.")
    for name, expected in hashes.items():
        if not (src / name).is_file():
            p.error("Missing file: " + name)
        with (src / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                p.error("Unexpected file digest: " + name)
    if dst.exists():
        p.error("ct2 directory already exists")
    from ctranslate2.converters import TransformersConverter

    TransformersConverter(str(src)).convert(str(dst), quantization="float32")
    for name in files:
        if name not in ("config.json", "pytorch_model.bin"):
            shutil.copyfile(src / name, dst / name)


if __name__ == "__main__":
    main()
