"""Corpus error rates use sums of edit counts, including insertions."""

import math
import unicodedata
from statistics import median


def normalize(text):
    # Retain accents and combining marks. Split at punctuation and symbols.
    return " ".join(
        "".join(
            c if unicodedata.category(c)[0] in "LMN" else " "
            for c in unicodedata.normalize("NFC", text.casefold())
        ).split()
    )


def edits(a, b):
    if len(a) > len(b):
        a, b = b, a
    prev = list(range(len(a) + 1))
    for j, y in enumerate(b, 1):
        cur = [j]
        for i, x in enumerate(a, 1):
            cur.append(min(prev[i] + 1, cur[-1] + 1, prev[i - 1] + (x != y)))
        prev = cur
    return prev[-1]


def errors(reference, hypothesis):
    a, b = normalize(reference), normalize(hypothesis)
    if not a:
        raise ValueError("Reference has no scoreable characters")
    ca, cb = a.replace(" ", ""), b.replace(" ", "")
    return {
        "words": len(a.split()),
        "characters": len(ca),
        "word_edits": edits(a.split(), b.split()),
        "char_edits": edits(ca, cb),
    }


def summarize(rows):
    ordered = sorted(row["seconds"] for row in rows)
    n = len(ordered)
    if not n:
        raise ValueError("No timed requests")
    duration = sum(row["samples"] for row in rows) / 16000
    total = sum(ordered)
    counts = [errors(r["reference"], r["text"]) for r in rows]

    def rate(num, den):
        return sum(c[num] for c in counts) / sum(c[den] for c in counts)

    return {
        "n": n,
        "median_s": median(ordered),
        "p90_s": ordered[math.ceil(0.9 * n) - 1],
        "p95_s": ordered[math.ceil(0.95 * n) - 1],
        "rtf": total / duration,
        "audio_per_s": duration / total,
        "requests_per_s": n / total,
        "wer": rate("word_edits", "words"),
        "cer": rate("char_edits", "characters"),
        "word_edits": sum(c["word_edits"] for c in counts),
        "words": sum(c["words"] for c in counts),
    }
