"""PaddleOCR in its own process, started with the Korean/Paddle overlay venv's Python.

PaddleX conflicts with PyYAML and `opencv-python-headless` in the main `.venv`
(`scripts/install.ps1 -Korean`), so PaddleOCR lives in `.venv-ko` and runs as a worker
process per language — the same JSON-lines architecture as `vision/magi_worker.py`.

This file imports nothing from `scanlation`: the Paddle venv need not have the project.

Protocol, one JSON object per line:
- the worker loads PaddleOCR (with `DISABLE_MODEL_SOURCE_CHECK=True`), then prints
  {"ready": {...}} on real stdout, or {"error": "..."} and exits;
- the caller sends {"image": "<path>"}; the worker answers
  {"result": {"texts": [...], "scores": [...], "boxes": [...]}} or {"error": "..."} and
  carries on;
- {"quit": true} or EOF stops it cleanly.
Replies go to real stdout; everything else (Paddle/ccache/PaddleX logs) goes to stderr,
which the caller writes to `paddle.log`.

Usage: python paddle_worker.py --lang korean [--device auto]
       python paddle_worker.py --lang korean --scripted   (stand-in for tests)
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import traceback
from typing import Any, TextIO

import numpy as np
from PIL import Image


def paddle_device(device: str) -> str | None:
    """'cuda' -> 'gpu', 'cpu' -> 'cpu', 'auto' -> None (let Paddle decide)."""
    if device == "cuda":
        return "gpu"
    if device in ("cpu", "gpu"):
        return device
    return None


def _field(result: Any, key: str) -> list[Any]:
    """Read one output field from a PaddleOCR 3.x result object."""
    try:
        value = result[key]
    except (KeyError, TypeError):
        value = (getattr(result, "json", None) or {}).get("res", {}).get(key, [])
    if value is None:
        return []
    return value.tolist() if hasattr(value, "tolist") else list(value)


def _plain_boxes(boxes: list[Any]) -> list[list[float]]:
    out: list[list[float]] = []
    for box in boxes:
        if hasattr(box, "tolist"):
            box = box.tolist()
        out.append([float(v) for v in box])
    return out


def predict_image(engine: Any, image: Image.Image) -> dict[str, Any]:
    """Run PaddleOCR on an RGB PIL image and return JSON-safe texts, scores, and boxes."""
    rgb = np.asarray(image.convert("RGB"))
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    texts: list[str] = []
    scores: list[float] = []
    boxes: list[list[float]] = []
    for result in engine.predict(bgr):
        texts += [str(t) for t in _field(result, "rec_texts")]
        scores += [float(s) for s in _field(result, "rec_scores")]
        boxes += _plain_boxes(_field(result, "rec_boxes"))
    return {"texts": texts, "scores": scores, "boxes": boxes}


def load_engine(lang: str, device: str) -> tuple[Any, dict[str, Any]]:
    # Remove this script's own folder from sys.path so our sibling `vision/paddle.py`
    # module never shadows the installed `paddle` package in `.venv-ko`.
    script_dir = os.path.normcase(os.path.dirname(os.path.abspath(__file__)))
    sys.path[:] = [p for p in sys.path if os.path.normcase(os.path.abspath(p or ".")) != script_dir]
    os.environ.setdefault("DISABLE_MODEL_SOURCE_CHECK", "True")
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    # Import `paddleocr` before `paddle`: on Windows overlay venvs, `paddlex`/`modelscope`
    # imports `torch` from `.venv`, and loading `paddle` first breaks `torch/lib/shm.dll`.
    from paddleocr import PaddleOCR  # type: ignore[import-not-found]  # noqa: I001
    import paddle  # type: ignore[import-not-found]  # noqa: I001

    kwargs: dict[str, Any] = {
        "lang": lang,
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "use_textline_orientation": False,
    }
    dev = paddle_device(device)
    if dev:
        kwargs["device"] = dev
    engine = PaddleOCR(**kwargs)
    info = {
        "paddle": getattr(paddle, "__version__", ""),
        "paddleocr": getattr(sys.modules.get("paddleocr"), "__version__", ""),
    }
    return engine, info


class ScriptedPaddle:
    """Stand-in PaddleOCR engine for subprocess tests (prints stdout noise to test logging)."""

    def __init__(self, lang: str):
        self.lang = lang

    def predict(self, image: np.ndarray) -> list[dict[str, Any]]:
        print("No ccache found; noisy paddle stdout line")
        h, w = image.shape[:2]
        if self.lang == "korean":
            return [
                {
                    "rec_texts": ["하나 선배!", "기다려요,"],
                    "rec_scores": np.array([0.9, 0.95]),
                    "rec_boxes": np.array(
                        [
                            [min(5, w), min(40, h), min(80, w), min(60, h)],
                            [min(5, w), min(5, h), min(80, w), min(25, h)],
                        ]
                    ),
                }
            ]
        return [
            {
                "rec_texts": ["BIG SALE", "TODAY ONLY", "50% OFF"],
                "rec_scores": np.array([0.96, 0.94, 0.92]),
                "rec_boxes": np.array(
                    [
                        [100, 40, min(380, w), 70],
                        [105, 80, min(375, w), 110],
                        [100, min(320, max(120, h - 40)), min(280, w), min(350, h)],
                    ]
                ),
            }
        ]


def reply_stream() -> TextIO:
    """Duplicate stdout for JSON replies; redirect stdout to stderr for noisy libraries."""
    sys.stdout.flush()
    replies = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return replies


def reply(out: TextIO, message: dict[str, Any]) -> None:
    out.write(json.dumps(message, ensure_ascii=False) + "\n")
    out.flush()


def serve(engine: Any, requests: TextIO, out: TextIO) -> None:
    for line in requests:
        if not line.strip():
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError as exc:
            reply(out, {"error": f"bad request: {exc}"})
            continue
        if request.get("quit"):
            return
        try:
            with Image.open(request["image"]) as image:
                result = predict_image(engine, image)
            reply(out, {"result": result})
        except Exception as exc:  # one bad image does not stop the worker
            traceback.print_exc()
            reply(out, {"error": f"{type(exc).__name__}: {exc}"})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PaddleOCR worker, one image per JSON line")
    parser.add_argument("--lang", default="korean")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--scripted", action="store_true", help="stand-in model for tests")
    args = parser.parse_args(argv)
    out = reply_stream()
    requests = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8")
    info: dict[str, Any] = {
        "python": sys.executable,
        "lang": args.lang,
        "scripted": args.scripted,
    }
    try:
        if args.scripted:
            engine: Any = ScriptedPaddle(args.lang)
        else:
            engine, versions = load_engine(args.lang, args.device)
            info.update(versions)
    except Exception as exc:
        traceback.print_exc()
        reply(out, {"error": f"{type(exc).__name__}: {exc}"})
        return 1
    reply(out, {"ready": info})
    serve(engine, requests, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
