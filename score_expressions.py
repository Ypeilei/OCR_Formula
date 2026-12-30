"""Compute strict token-level expression accuracy from saved ONNX predictions."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

LEXER = re.compile(r'\\[A-Za-z]+|\\[^ \t\r\n]|[^\s]')


def tokens(text):
    if not isinstance(text, str):
        raise ValueError("Expected a formula string")
    return LEXER.findall(text)


def score(rows, expected):
    if expected < 1:
        raise ValueError("Expected count must be positive")
    seen = set()
    models = None
    hits = Counter()
    for row in rows:
        index = row["index"]
        if type(index) is not int or not 0 <= index < expected or index in seen:
            raise ValueError("Duplicate or invalid index")
        seen.add(index)
        predictions = row["predictions"]
        if not isinstance(predictions, dict) or not predictions:
            raise ValueError("Missing model predictions")
        if models is None:
            models = set(predictions)
        if models != set(predictions):
            raise ValueError("Model list changed between samples")
        ref = tokens(row["reference"])
        for name, result in predictions.items():
            hits[name] += tokens(result["raw"]) == ref
    if len(seen) != expected:
        raise ValueError("Incomplete test set")
    return {name: {"count": expected, "exact": hits[name], "ExpRate": hits[name] / expected}
            for name in sorted(models)}


def read_rows(paths):
    for path in paths:
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                yield json.loads(line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--expected", required=True, type=int)
    args = parser.parse_args()
    try:
        print(json.dumps(score(read_rows(args.files), args.expected), indent=2))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, f"Scoring failed ({type(exc).__name__}). Check files, schema and index coverage.\n")
