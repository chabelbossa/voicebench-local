"""Replay the published example from durations and edit counts. No model imports."""

from importlib.resources import files
from statistics import median

from .core import check, digest, integer, positive, read_json
from .views import HEAD

PROFILES = {
    name: {
        "backend": backend,
        "device": device,
        "threads": threads,
        "language": "sw",
        "repeats": 2,
    }
    for name, backend, device, threads in (
        ("cpu1", "torch", "cpu", 1),
        ("cpu4", "torch", "cpu", 4),
        ("metal", "torch", "mps", 4),
        ("ct2", "ct2", "cpu", 4),
    )
}


def load_example():
    return read_json(files("voicebench").joinpath("example.json"))


def metrics(data):
    check(data["schema"] == "voicebench-local/example-1", "Unexpected example version")
    samples = data["samples"]
    check(
        len(samples) == 10 and all(integer(x, 1, 480000) for x in samples),
        "Expected ten clips",
    )
    check(len(data["runs"]) == 8, "Expected eight runs")
    output = []
    for index, run in enumerate(data["runs"]):
        direction = "forward" if index < 4 else "reverse"
        name = list(PROFILES)[index if index < 4 else 7 - index]
        check(
            run["direction"] == direction and run["configuration"] == name,
            "Wrong example order",
        )
        rows = run["rows"]
        check(
            len(rows) == 20
            and digest(run["model_sha256"])
            and integer(run["same_as_first"], 0, 20),
            "Incomplete example",
        )
        check(
            positive(run["load_s"])
            and positive(run["first_s"])
            and integer(run["peak_rss_bytes"], 1, 2**63),
            "Bad runtime numbers",
        )
        for r in rows:
            check(
                positive(r["seconds"])
                and all(integer(r[k], 1, 10**8) for k in ("words", "characters"))
                and all(integer(r[k], 0, 10**8) for k in ("word_edits", "char_edits")),
                "Bad example row",
            )
        times = sorted(r["seconds"] for r in rows)

        def total(k, observed=rows):
            return sum(r[k] for r in observed)

        output.append(
            {
                "direction": direction,
                "configuration": name,
                "median_s": median(times),
                "p90_s": times[17],
                "p95_s": times[18],
                "rtf": sum(times) / (sum(samples) * 2 / 16000),
                "wer": total("word_edits") / total("words"),
                "cer": total("char_edits") / total("characters"),
                "same_as_first": run["same_as_first"],
                "peak_mib": run["peak_rss_bytes"] / 2**20,
            }
        )
    return output


def example_html(data):
    results = metrics(data)
    names = {
        "cpu1": "Torch CPU · 1T",
        "cpu4": "Torch CPU · 4T",
        "metal": "Torch MPS · 4T",
        "ct2": "CTranslate2 CPU · 4T",
    }
    out = [
        HEAD,
        "<h1>How stable is a latency comparison?</h1>",
        "<p>Stored measurements on a shared Apple M3 Pro. Whisper Small Kinyarwanda decoded ten Bateesa clips twice in each process. One extra clip ran first and stays out of these numbers.</p>",
        "<section><div><b>10</b>Distinct timed clips</div><div><b>160</b>Warm requests</div><div><b>2</b>Run orders</div></section>",
        '<h2>Same clip order, reversed configuration order</h2><div class="wrap"><table><thead><tr><th>Configuration</th><th>Order</th><th>Median (s)</th><th>p90 (s)</th><th>RTF</th><th>WER</th><th>CER</th></tr></thead><tbody>',
    ]
    largest = max(v["p90_s"] for v in results)
    for r in results:
        out.append(
            f'<tr><td>{names[r["configuration"]]}</td><td>{r["direction"]}</td><td>{r["median_s"]:.3f}</td><td><meter max="{largest}" value="{r["p90_s"]}"></meter> {r["p90_s"]:.3f}</td><td>{r["rtf"]:.3f}</td><td>{r["wer"]:.2%}</td><td>{r["cer"]:.2%}</td></tr>'
        )
    out.append(
        "</tbody></table></div><p>Each p90 is the 18th of 20 sorted times. RTF is elapsed time divided by audio duration. Smaller is faster. WER and CER pool word and character edits over references.</p>"
    )
    same = sum(r["same_as_first"] for r in results[1:])
    out.append(
        f"<p>{same} of 140 later requests returned exactly the same text as their counterpart in the first run. Timings include concurrent machine load. The two backends differ in more than the thread setting.</p>"
    )
    for run in data["runs"]:
        out.append(
            f"<details><summary>{names[run['configuration']]} · {run['direction']} · inspect the 20 requests</summary>"
        )
        out.append(
            f"<p>Load {run['load_s']:.3f} s · first clip {run['first_s']:.3f} s · peak process RSS {run['peak_rss_bytes'] / 2**20:.1f} MiB</p>"
        )
        out.append(
            '<div class="wrap"><table><thead><tr><th>Pass / clip</th><th>Audio (s)</th><th>Latency (s)</th><th>Edits / words</th><th>Edits / characters</th></tr></thead><tbody>'
        )
        for i, r in enumerate(run["rows"]):
            out.append(
                f"<tr><td>{i // 10 + 1} / {i % 10 + 1}</td><td>{data['samples'][i % 10] / 16000:.3f}</td><td>{r['seconds']:.3f}</td><td>{r['word_edits']} / {r['words']}</td><td>{r['char_edits']} / {r['characters']}</td></tr>"
            )
        out.append("</tbody></table></div></details>")
    out.append(
        "<small>December 2026 · Bateesa, Rw Tts Dataset. Digital Umuganda and Mbaza NLP, Whisper Small Kinyarwanda. Inputs are credited in the project README. This example omits recordings, references and output text.</small></html>"
    )
    return "".join(out)
