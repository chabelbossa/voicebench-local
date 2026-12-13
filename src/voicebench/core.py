"""Artifact contract and the measured path. Times in seconds, memory in bytes."""

import hashlib
import json
import math
import platform
import struct
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib import metadata

from . import __version__
from .scores import normalize, summarize

SCHEMA = "voicebench-local/1"
OPTIONS = {"backend", "device", "language", "threads", "repeats"}
COLUMNS = {"id", "samples", "pcm_sha256", "reference"}


def check(flag, message):
    if not flag:
        raise ValueError(message)


def integer(value, low, high):
    return type(value) is int and low <= value <= high


def positive(value):
    return type(value) in (float, int) and value > 0 and math.isfinite(value)


def string(value):
    return isinstance(value, str) and bool(value.strip())


def digest(value):
    return (
        string(value)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def validate_settings(s):
    check(
        isinstance(s, dict) and set(s) == OPTIONS,
        "Expected " + ", ".join(sorted(OPTIONS)),
    )
    check(s["backend"] in ("torch", "ct2"), "Use torch or ct2")
    check(
        s["device"] in ("cpu", "mps")
        and (s["device"] == "cpu" or s["backend"] == "torch"),
        "MPS requires torch. CT2 here is CPU only",
    )
    check(
        integer(s["threads"], 1, 256) and integer(s["repeats"], 1, 1000),
        "Invalid threads or repeats",
    )
    check(string(s["language"]), "Specify a Whisper decoder language")


def clip_valid(c):
    check(
        isinstance(c, dict)
        and set(c) == COLUMNS
        and string(c["id"])
        and string(c["reference"])
        and normalize(c["reference"])
        and integer(c["samples"], 1, 480000)
        and digest(c["pcm_sha256"]),
        "Invalid clip or reference",
    )


def validate_suite(suite):
    check(
        isinstance(suite, list) and len(suite) >= 2,
        "Need a cold clip and at least one timed clip",
    )
    for c in suite:
        clip_valid(c)
    for key in ["id", "pcm_sha256"]:
        check(len({c[key] for c in suite}) == len(suite), "Duplicate " + key)


def model_hash(directory):
    # Hash paths and contents, so a tokenizer or preprocessor change also invalidates pairing.
    check(directory.is_dir(), "Expected a local model directory")
    paths = sorted(
        f
        for f in directory.rglob("*")
        if f.is_file() and ".cache" not in f.relative_to(directory).parts
    )
    check(paths, "Model directory is empty")
    h = hashlib.sha256()
    for file in paths:
        with file.open("rb") as stream:
            h.update(file.relative_to(directory).as_posix().encode() + b"\0")
            h.update(hashlib.file_digest(stream, "sha256").digest())
    return h.hexdigest()


def wav(path):
    """Read little-endian PCM. Byte width alone cannot distinguish 12 and 16 bits."""
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(0)
        header = stream.read(12)
        check(header[:4] == b"RIFF" and header[8:] == b"WAVE", "Invalid RIFF WAV")
        end = 8 + int.from_bytes(header[4:8], "little")
        check(12 <= end <= size, "Truncated RIFF WAV")
        fmt_seen = False
        pcm = None
        while stream.tell() < end:
            check(stream.tell() + 8 <= end, "Truncated chunk header")
            kind, n = struct.unpack("<4sI", stream.read(8))
            next_chunk = stream.tell() + n + n % 2
            check(next_chunk <= end, "Truncated WAV chunk")
            if kind == b"fmt ":
                check(not fmt_seen and n >= 16, "Invalid WAV format chunk")
                fmt = stream.read(min(40, n))
                tag, channels, rate, byte_rate, align, bits = struct.unpack_from(
                    "<HHIIHH", fmt
                )
                if tag == 0xFFFE:
                    pcm_guid = bytes.fromhex("0100000000001000800000aa00389b71")
                    check(
                        n >= 40
                        and fmt[18:20] == b"\x10\0"
                        and fmt[24:40] == pcm_guid
                        and 22 <= int.from_bytes(fmt[16:18], "little") <= n - 18,
                        "Require extensible PCM with 16 valid bits",
                    )
                else:
                    check(tag == 1, "Require PCM audio")
                check(
                    (channels, rate, byte_rate, align, bits)
                    == (1, 16000, 32000, 2, 16),
                    "Require 16 kHz mono PCM16 WAV",
                )
                fmt_seen = True
            elif kind == b"data":
                check(fmt_seen and pcm is None, "Require one data chunk after fmt")
                check(
                    0 < n <= 960000 and n % 2 == 0,
                    "Require complete samples, up to 30 seconds",
                )
                pcm = stream.read(n)
                check(len(pcm) == n, "Truncated PCM")
            stream.seek(next_chunk)
        check(pcm is not None, "Missing WAV data")
        return pcm


def read_json(path):
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON field: {key}")
            result[key] = value
        return result

    return json.loads(path.read_text(encoding="utf8"), object_pairs_hook=unique)


def stage(manifest):
    clips = read_json(manifest)
    check(isinstance(clips, list), "Manifest must be a JSON list")
    suite = []
    audio = []
    for c in clips:
        check(
            isinstance(c, dict)
            and set(c) == {"id", "wav", "reference"}
            and string(c["wav"]),
            "Each clip needs id, wav and reference",
        )
        pcm = wav(manifest.parent / c["wav"])
        suite.append(
            {
                "id": c["id"],
                "samples": len(pcm) // 2,
                "pcm_sha256": hashlib.sha256(pcm).hexdigest(),
                "reference": c["reference"],
            }
        )
        audio.append(pcm)
    validate_suite(suite)
    return suite, audio


def cpu_label():
    if sys.platform == "darwin":
        return subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[-1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def measure(config, base, loader=None):
    check(sys.platform in ("darwin", "linux"), "RSS reporting supports macOS and Linux")
    import resource

    check(
        isinstance(config, dict) and set(config) == OPTIONS | {"model", "manifest"},
        "Invalid run keys",
    )
    check(
        string(config["manifest"]) and string(config["model"]),
        "Invalid model or manifest path",
    )
    s = {k: config[k] for k in sorted(OPTIONS)}
    validate_settings(s)
    suite, audio = stage(base / config["manifest"])
    path = base / config["model"]
    fingerprint = model_hash(path)
    if loader is None:
        from .inference import load as loader
    start = time.perf_counter()
    infer = loader(s, path)
    load_s = time.perf_counter() - start

    def request(i):
        t = time.perf_counter()
        text, tokens = infer(audio[i])
        elapsed = time.perf_counter() - t
        return {
            "id": suite[i]["id"],
            "text": text,
            "tokens": tokens,
            "seconds": elapsed,
        }

    cold = request(0)
    rows = [request(i) for _ in range(s["repeats"]) for i in range(1, len(suite))]
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )
    deps = {}
    for package in ("torch", "transformers", "ctranslate2", "numpy", "tokenizers"):
        try:
            deps[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    data = {
        "schema": SCHEMA,
        "version": __version__,
        "created": datetime.now(UTC).isoformat(),
        "host": {
            "os": platform.platform(),
            "arch": platform.machine(),
            "cpu": cpu_label(),
            "python": platform.python_version(),
            "packages": deps,
        },
        "settings": s,
        "model_sha256": fingerprint,
        "suite": suite,
        "load_s": load_s,
        "peak_rss_bytes": rss,
        "cold": cold,
        "rows": rows,
    }
    validate(data)
    return data


def validate(data):
    check(
        isinstance(data, dict)
        and data.get("schema") == SCHEMA
        and data.get("version") == __version__,
        "Unsupported artifact",
    )
    check(
        set(data)
        == {
            "schema",
            "version",
            "settings",
            "suite",
            "host",
            "created",
            "load_s",
            "peak_rss_bytes",
            "model_sha256",
            "cold",
            "rows",
        },
        "Invalid artifact fields",
    )
    check(
        string(data["created"])
        and datetime.fromisoformat(data["created"]).tzinfo is not None,
        "Timestamp needs an offset",
    )
    s = data["settings"]
    validate_settings(s)
    suite = data["suite"]
    validate_suite(suite)
    host = data["host"]
    check(
        isinstance(host, dict)
        and set(host) == {"os", "arch", "python", "cpu", "packages"}
        and all(string(host[k]) for k in ("os", "arch", "python", "cpu"))
        and isinstance(host["packages"], dict)
        and all(string(k) and string(v) for k, v in host["packages"].items()),
        "Invalid runtime metadata",
    )
    check(
        positive(data["load_s"])
        and integer(data["peak_rss_bytes"], 1, 2**63)
        and digest(data["model_sha256"]),
        "Invalid load time, RSS or model hash",
    )
    rows = data["rows"]
    check(
        isinstance(rows, list) and len(rows) == (len(suite) - 1) * s["repeats"],
        "Incomplete measurements",
    )
    for i, row in enumerate([data["cold"]] + rows):
        clip = suite[0 if i == 0 else (i - 1) % (len(suite) - 1) + 1]
        check(
            isinstance(row, dict)
            and set(row) == {"id", "seconds", "text", "tokens"}
            and row.get("id") == clip["id"]
            and positive(row["seconds"])
            and isinstance(row["text"], str)
            and integer(row["tokens"], 0, 128),
            "Invalid or unordered observation",
        )


def joined(data):
    validate(data)
    clips = data["suite"][1:]
    return [
        {**clips[i % len(clips)], **{k: r[k] for k in ("text", "seconds", "tokens")}}
        for i, r in enumerate(data["rows"])
    ]


def summary(data):
    metrics = summarize(joined(data))
    return {
        **metrics,
        "load_s": data["load_s"],
        "first_s": data["cold"]["seconds"],
        "peak_mib": data["peak_rss_bytes"] / 2**20,
        "at_token_limit": sum(r["tokens"] == 128 for r in data["rows"]),
    }


def compare(a, b, systems=False):
    left, right = joined(a), joined(b)
    check(a["suite"] == b["suite"], "Unpaired audio, order, cold clip or references")
    for k in ("language", "repeats"):
        check(a["settings"][k] == b["settings"][k], "Mismatched " + k)
    differences = [k for k in ("model_sha256", "host") if a[k] != b[k]]
    for key in ("backend", "device", "threads"):
        if a["settings"][key] != b["settings"][key]:
            differences.append(key)
    if not systems:
        check(
            set(differences) <= {"threads", "device"} and len(differences) <= 1,
            "Multiple factors or runtime/model changed. Use --systems for a descriptive comparison",
        )
    first, second = summary(a), summary(b)
    return {
        "kind": "whole systems" if systems else "paired settings",
        "changed": differences,
        "a": first,
        "b": second,
        "p90_difference_s": second["p90_s"] - first["p90_s"],
        "identical_text": sum(x["text"] == y["text"] for x, y in zip(left, right)),
        "faster_b": sum(y["seconds"] < x["seconds"] for x, y in zip(left, right)),
    }
