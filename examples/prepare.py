"""Make VoiceBench manifests from a staged Bateesa cohort, verifying every PCM digest."""

import argparse
import hashlib
import json
import os
import wave
from pathlib import Path


def prepare(data, output, count):
    data = Path(data).resolve()
    output = Path(output)
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf8"))
    if not 1 <= count <= len(manifest["evaluation"]):
        raise ValueError("Count exceeds the available cohort or is zero")
    rows = []
    for clip in [manifest["warmup"]] + manifest["evaluation"][:count]:
        path = data / "audio" / (clip["id"] + ".wav")
        with wave.open(str(path), "rb") as f:
            pcm = f.readframes(f.getnframes())
        if hashlib.sha256(pcm).hexdigest() != clip["pcm_sha256"]:
            raise ValueError("PCM changed: " + clip["id"])
        rows.append(
            {
                "id": clip["id"],
                "wav": os.path.relpath(path, output.parent),
                "reference": clip["reference"],
            }
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data")
    p.add_argument("output")
    p.add_argument("--count", type=int, default=10)
    args = p.parse_args()
    prepare(args.data, args.output, args.count)
