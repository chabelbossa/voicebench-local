"""Self-contained report. Keep untrusted strings out of script and style contexts."""

from html import escape

from .core import joined, summary
from .scores import errors

HEAD = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>VoiceBench Local | Measurement report</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1040px;padding:4vw;background:#f6f6f1;color:#192e38;font:16px/1.5 system-ui}
h1{font:normal clamp(28px,4vw,50px)/1.1 Georgia,serif;letter-spacing:-1px;margin:12px 0 22px}
header{letter-spacing:2px;font:bold 12px monospace;color:#07655a}
section{border-block:1px solid #aac5bd;padding:16px 0;display:flex;gap:30px;flex-wrap:wrap}
section b{display:block;font:normal 30px Georgia,serif;color:#006356}
small{overflow-wrap:anywhere}section div,small{color:#4c636a;font-size:14px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;text-align:right;font-size:15px}
td,th{border-bottom:1px solid #cdd6d2;padding:6px}td:first-child,th:first-child{text-align:left}
details,summary{margin:14px 0}summary{cursor:pointer;font-weight:600}
.wrap{overflow-x:auto}code,p,li{overflow-wrap:anywhere}li{padding-block:5px}meter{width:110px;accent-color:#07655a}
</style><header>VOICEBENCH LOCAL &nbsp; / &nbsp; 0.1.0</header>"""


def render(data):
    scores = summary(data)
    settings = data["settings"]
    rows = joined(data)
    cards = [
        ("Warm p90", f"{scores['p90_s']:.3f} s"),
        ("Word error rate", f"{scores['wer']:.1%}"),
        ("Character error rate", f"{scores['cer']:.1%}"),
        ("Audio seconds / s", f"{scores['audio_per_s']:.2f}"),
        ("Peak process RSS", f"{scores['peak_mib']:.1f} MiB"),
    ]
    out = [
        HEAD,
        "<h1>"
        + escape(
            " · ".join(
                [
                    settings["backend"],
                    settings["device"],
                    str(settings["threads"])
                    + (" threads" if settings["threads"] != 1 else " thread"),
                    settings["language"] + " decoder",
                ]
            )
        )
        + "</h1>",
        "<section>"
        + "".join(f"<div><b>{v}</b>{k}</div>" for k, v in cards)
        + "</section>",
        (
            f"<p>{len(data['suite']) - 1} distinct timed clips × {settings['repeats']} passes. "
            f"Load {scores['load_s']:.3f} s. First transcription {scores['first_s']:.3f} s on a separate clip.</p>"
        ),
        (
            f"<p>Warm median {scores['median_s']:.3f} s · p95 {scores['p95_s']:.3f} s · "
            f"real-time factor {scores['rtf']:.3f} · {scores['requests_per_s']:.2f} requests/s. "
            f"{scores['at_token_limit']} requests returned 128 IDs.</p>"
        ),
        "<small>Times include feature extraction, generation and text decoding. p90 and p95 use nearest ranks. RSS measures the process, including imports. It is not a GPU memory estimate. Repeats share audio.</small>",
        '<h2>Timed requests</h2><div class="wrap"><table><thead><tr><th>Clip</th><th>Audio (s)</th><th>Latency (s)</th><th>RTF</th><th>Edits / words</th></tr></thead><tbody>',
    ]
    slowest = max(r["seconds"] for r in rows)
    for r in rows:
        e = errors(r["reference"], r["text"])
        seconds = r["seconds"]
        length = r["samples"] / 16000
        out.append(
            f'<tr><td>{escape(r["id"])}</td><td>{length:.2f}</td><td><meter max="{slowest}" value="{seconds}"></meter> {seconds:.3f}</td><td>{seconds / length:.3f}</td><td>{e["word_edits"]} / {e["words"]}</td></tr>'
        )
    out.append(
        "</tbody></table></div><details><summary>Check references and predictions in run order</summary><ol>"
    )
    for r in rows:
        out.append(
            f"<li><b>{escape(r['id'])}</b><br>Reference · {escape(r['reference'])}<br>Prediction · {escape(r['text'])}</li>"
        )
    out.append(
        "</ol></details><p>Model directory SHA-256<br><code>"
        + data["model_sha256"]
        + "</code></p><small>"
        + escape(str(data["host"]))
        + "</small></html>"
    )
    return "".join(out)


def label(s):
    return escape(f"{s['backend']} / {s['device']} / {s['threads']}T")


def comparison(a, b, result):
    """Called after compare checks the complete pairing, including the first clip."""
    left, right = joined(a), joined(b)
    sa, sb = result["a"], result["b"]
    same = result["identical_text"]
    n = len(left)
    diff = result["p90_difference_s"]
    heading = escape(result["kind"].capitalize())
    changes = escape(", ".join(result["changed"]) or "no settings")
    output = [
        HEAD,
        "<h1>" + heading + "</h1>",
        f"<p>A &nbsp; {label(a['settings'])} &nbsp; → &nbsp; B &nbsp; {label(b['settings'])}. Changed fields · {changes}.</p>",
        f"<section><div><b>{diff * 1000:+.1f} ms</b>p90 of B minus p90 of A</div><div><b>{result['faster_b']} / {n}</b>B faster</div><div><b>{same} / {n}</b>Identical output text</div></section>",
        (
            f"<p>{len(a['suite']) - 1} timed clips × {a['settings']['repeats']} passes in matched order. Language setting · {escape(a['settings']['language'])}. "
            "Negative differences mean B was faster. Repeated clips share their references and audio.</p>"
        ),
    ]
    if result["kind"] == "whole systems":
        output.append(
            "<p><strong>Descriptive only.</strong> This comparison permits different backends, artifacts and hosts. No single factor is isolated.</p>"
        )
    output.append(
        '<div class="wrap"><table><thead><tr><th>Metric</th><th>A</th><th>B</th></tr></thead><tbody>'
    )
    for key, name, fmt in [
        ("median_s", "Warm median (s)", ".3f"),
        ("p90_s", "p90 (s)", ".3f"),
        ("p95_s", "p95 (s)", ".3f"),
        ("wer", "Word error rate", ".2%"),
        ("cer", "Character error rate", ".2%"),
        ("rtf", "Real-time factor", ".3f"),
        ("audio_per_s", "Audio seconds / s", ".2f"),
        ("peak_mib", "Peak process RSS (MiB)", ".1f"),
        ("load_s", "Model load (s)", ".3f"),
        ("first_s", "First clip (s)", ".3f"),
    ]:
        output.append(
            f"<tr><th>{name}</th><td>{sa[key]:{fmt}}</td><td>{sb[key]:{fmt}}</td></tr>"
        )
    output.append(
        '</tbody></table></div><h2>Paired observations</h2><div class="wrap"><table><thead><tr><th>Pass / clip</th><th>A (ms)</th><th>B (ms)</th><th>B minus A (ms)</th><th>Text</th></tr></thead><tbody>'
    )
    diffs = []
    for i, (x, y) in enumerate(zip(left, right)):
        identifier = str(1 + i // (len(a["suite"]) - 1)) + " / " + escape(x["id"])
        status = "same" if x["text"] == y["text"] else "changed"
        ta, tb = x["seconds"] * 1000, y["seconds"] * 1000
        output.append(
            f"<tr><td>{identifier}</td><td>{ta:.1f}</td><td>{tb:.1f}</td><td>{tb - ta:+.1f}</td><td>{status}</td></tr>"
        )
        if status == "changed":
            diffs.append(
                f"<li><b>{identifier}</b><br>Reference · {escape(x['reference'])}<br>A · {escape(x['text'])}<br>B · {escape(y['text'])}</li>"
            )
    output.append("</tbody></table></div>")
    if diffs:
        output.extend(
            [
                "<details><summary>Inspect changes in text</summary><ol>",
                *diffs,
                "</ol></details>",
            ]
        )
    for key, item in (("A", a), ("B", b)):
        output.append(
            f"<details><summary>{key} · Runtime and model fingerprint</summary><p>{escape(str(item['host']))}</p><code>{item['model_sha256']}</code></details>"
        )
    output.append(
        "<small>Peak RSS includes imports and is not a GPU memory estimate. Latency covers one request from PCM conversion through text decoding.</small></html>"
    )
    return "".join(output)
