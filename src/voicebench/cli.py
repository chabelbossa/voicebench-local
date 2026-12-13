import argparse
import json
import sys
from pathlib import Path

import yaml

from . import __version__
from .core import compare, measure, read_json, summary
from .views import comparison, render


class ConfigLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        out = super().construct_mapping(node, deep)
        if len(out) != len(node.value):
            raise ValueError("Duplicate configuration key")
        return out


def encode(data):
    return json.dumps(data, allow_nan=False, ensure_ascii=False, indent=2) + "\n"


def save(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as f:
        f.write(content)


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Run a local speech benchmark or inspect a saved JSON artifact."
    )
    p.add_argument("--version", action="version", version=__version__)
    subs = p.add_subparsers(required=True, dest="op")
    run = subs.add_parser("run", help="Measure a YAML configuration in a fresh process")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True, help="New JSON file")
    report = subs.add_parser(
        "report", help="Recompute scores and write offline HTML or print JSON"
    )
    report.add_argument("run", type=Path)
    report.add_argument(
        "--out", type=Path, help="New HTML file. Omit to print metrics as JSON"
    )
    pair = subs.add_parser("compare", help="Compare runs in the same clip order")
    pair.add_argument("a", type=Path)
    pair.add_argument("b", type=Path)
    pair.add_argument(
        "--systems",
        action="store_true",
        help="Allow model, backend and environment differences",
    )
    pair.add_argument(
        "--out", type=Path, help="Also save a self-contained HTML comparison"
    )
    example = subs.add_parser(
        "example",
        help="Recompute the included Kinyarwanda measurements without downloading a model",
    )
    example.add_argument("--out", type=Path, help="New HTML file. Omit for JSON")
    args = p.parse_args(argv)
    try:
        if args.op == "example":
            from .sample import example_html, load_example, metrics

            data = load_example()
            if args.out:
                save(args.out, example_html(data))
            else:
                print(encode(metrics(data)), end="")
        elif args.op == "run":
            if args.out.exists():
                raise ValueError("Choose a new output file")
            config = yaml.load(
                args.config.read_text(encoding="utf8"), Loader=ConfigLoader
            )
            data = measure(config, args.config.parent)
            stats = summary(data)
            save(args.out, encode(data))
            print(encode(stats), end="")
        elif args.op == "report":
            data = read_json(args.run)
            if args.out:
                save(args.out, render(data))
            else:
                print(encode(summary(data)), end="")
        else:
            a, b = read_json(args.a), read_json(args.b)
            result = compare(a, b, args.systems)
            if args.out:
                save(args.out, comparison(a, b, result))
            print(encode(result), end="")
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        ImportError,
        EOFError,
        OverflowError,
        IndexError,
        AttributeError,
        yaml.YAMLError,
    ) as exc:
        print(f"voicebench: {exc}", file=sys.stderr)
        return 1
    return 0
