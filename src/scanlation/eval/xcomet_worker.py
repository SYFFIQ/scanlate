"""xCOMET in its own process, started with the tools venv's Python (D7, D16).

unbabel-comet needs transformers 4, huggingface-hub below 1 and numpy below 2; the main
venv has transformers 5, so `eval/neural.py` runs this file with the tools venv's Python
(requirements-tools.txt), the way MetricX-24 runs from its clone. It imports nothing from
`scanlation`: the tools venv need not have the project.

Input: JSONL rows {"src", "mt"}, plus "ref" when scoring with references (all rows or
none: COMET collates the keys of the first row, and xCOMET switches to its source-only
input when "ref" is missing). Output: JSONL rows {"score", "spans"}, in the same order.

Exit codes: 0 done, 2 unbabel-comet is not installed in this Python, 3 the model cannot
be loaded (gated: licence not accepted, no login, no network).

Usage: python xcomet_worker.py --model Unbabel/XCOMET-XL --input in.jsonl --output out.jsonl
       [--batch-size 8] [--gpus 1] [--half]
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

MISSING = 2
CANNOT_LOAD = 3


def span(value: Any) -> dict[str, Any]:
    """One error span as plain JSON values."""
    if not isinstance(value, dict):
        return {"text": str(value)}
    out: dict[str, Any] = {k: value[k] for k in ("text", "severity") if k in value}
    for key in ("start", "end"):
        if key in value:
            out[key] = int(value[key])
    if "confidence" in value:
        out["confidence"] = round(float(value["confidence"]), 3)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="xCOMET scores for a JSONL file of lines")
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--half", action="store_true", help="fp16 weights (GPU only)")
    args = parser.parse_args(argv)
    try:
        from comet import download_model, load_from_checkpoint  # type: ignore[import-not-found]
    except ImportError as exc:
        print(f"unbabel-comet is not installed in {sys.executable}: {exc}", file=sys.stderr)
        return MISSING
    try:
        model = load_from_checkpoint(download_model(args.model))
    except Exception as exc:
        print(f"Cannot load {args.model}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return CANNOT_LOAD
    if args.half and args.gpus > 0:
        model = model.half()  # COMET never sets a precision; XL is 14 GB in fp32
    with open(args.input, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    output = model.predict(rows, batch_size=args.batch_size, gpus=args.gpus)
    scores = [float(x) for x in output.scores]
    metadata = getattr(output, "metadata", None)
    spans = list(getattr(metadata, "error_spans", None) or [[] for _ in scores])
    with open(args.output, "w", encoding="utf-8") as out:
        for score, found in zip(scores, spans, strict=False):
            row = {"score": score, "spans": [span(x) for x in found]}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"scored {len(scores)} lines with {args.model}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
