"""Project this example's paired runs onto an ordered, text-free timing and error table."""

import argparse
import hashlib
import json
from pathlib import Path

from voicebench.cli import encode, save
from voicebench.core import compare, joined, read_json
from voicebench.sample import PROFILES, metrics
from voicebench.scores import errors

COHORT = "ec9d5b6b7f3f6e5d10494313268554429c606846600156fa9c8cbede2043c3f6"


def build(directory):
    data = {"schema": "voicebench-local/example-1", "runs": []}
    first = None
    for direction, keys in [
        ("forward", list(PROFILES)),
        ("reverse", list(PROFILES)[::-1]),
    ]:
        for key in keys:
            run = read_json(directory / (direction + "-" + key + ".json"))
            rows = joined(run)
            if run["settings"] != PROFILES[key]:
                raise ValueError("Settings changed for " + key)
            if first is None:
                first = run
                if (
                    hashlib.sha256(
                        json.dumps(run["suite"], sort_keys=True).encode()
                    ).hexdigest()
                    != COHORT
                ):
                    raise ValueError("Expected the example cohort")
                data["samples"] = [row["samples"] for row in run["suite"][1:]]
            same = compare(first, run, systems=True)["identical_text"]
            data["runs"].append(
                {
                    "direction": direction,
                    "configuration": key,
                    "load_s": run["load_s"],
                    "first_s": run["cold"]["seconds"],
                    "peak_rss_bytes": run["peak_rss_bytes"],
                    "same_as_first": same,
                    "model_sha256": run["model_sha256"],
                    "rows": [
                        dict(seconds=r["seconds"], **errors(r["reference"], r["text"]))
                        for r in rows
                    ],
                }
            )
    metrics(data)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, help="The eight files from the walkthrough")
    p.add_argument("out", type=Path, help="A new JSON file")
    args = p.parse_args()
    save(args.out, encode(build(args.runs)))
