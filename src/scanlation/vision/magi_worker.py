"""Magi v2 in its own process, started with the tools venv's Python (D7, D16).

Magi v2's published code (`trust_remote_code`) does not load on transformers 5, which the
main venv has: its detection part builds the ResNet-50 backbone in a way transformers 5
dropped, and the ViT weights of its OCR and crop parts were renamed (checked 4 Dec against
5.25.1). So `vision/magi.py` starts this file with the tools venv's Python (transformers 4,
requirements-tools.txt) and asks it about one page at a time. `MagiV2` also calls
`analyse_page` in-process when it is handed a model (the tests' stand-ins).

This file imports nothing from `scanlation`: the tools venv need not have the project.

Protocol, one JSON object per line:
- the worker loads the model, then says {"ready": {...}}, or {"error": "..."} and exits;
- the caller sends {"image": "<path>"}; the worker answers {"result": {...}} (Magi's answer
  for the page plus "character_names") or {"error": "..."}, and carries on;
- {"quit": true} or the end of the input stops it.
Replies go to the real stdout. Anything else printed, also by programs Magi starts (pulp
runs the CBC solver), goes to stderr, which the caller writes to a log.

Usage: python magi_worker.py --repo ragavsachdeva/magiv2 [--device auto] [--bank DIR]
       python magi_worker.py --scripted   (a stand-in model, for tests)
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any, TextIO

import numpy as np
from PIL import Image

# The same set as workspace.IMAGE_EXTS (a test checks); this file cannot import it.
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def as_magi_array(image: Image.Image) -> np.ndarray:
    """The model card reads pages as greyscale copied into three channels."""
    return np.array(image.convert("L").convert("RGB"))


def load_character_bank(folder: str | Path) -> dict[str, list[Any]] | None:
    path = Path(folder)
    if not path.is_dir():
        return None
    files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not files:
        return None
    return {
        "images": [as_magi_array(Image.open(p)) for p in files],
        "names": [p.stem for p in files],
    }


def plain(value: Any) -> Any:
    """Magi's answer as JSON values: tensors and numpy values become lists and numbers."""
    if hasattr(value, "tolist"):  # torch tensors, numpy arrays, numpy scalars
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [plain(v) for v in value]
    return value


def analyse_page(
    model: Any, array: np.ndarray, bank: dict[str, list[Any]] | None
) -> dict[str, Any]:
    """Magi's answer for one page (panels, texts, characters and the links between them,
    in page pixels and reading order), plus the characters' names from the bank, or None
    without a bank."""
    with _no_grad():
        result = dict(model.predict_detections_and_associations([array])[0])
        characters = result.get("characters")
        names = None
        if bank is not None and characters is not None and len(characters) > 0:
            names = model.assign_names_to_characters(
                [array], [characters], bank, [result.get("character_cluster_labels", [])]
            )
    result["character_names"] = list(names) if names is not None else None
    return plain(result)


def _no_grad() -> contextlib.AbstractContextManager[Any]:
    try:
        import torch
    except ImportError:
        return contextlib.nullcontext()
    return torch.no_grad()


def load_model(repo: str, device: str) -> Any:
    import transformers

    version = transformers.__version__
    if int(version.split(".")[0]) >= 5:
        raise RuntimeError(
            f"Magi v2's code needs transformers 4, and {sys.executable} has {version}. "
            "Run Magi with the tools venv's Python (requirements-tools.txt, `tools_python`)."
        )
    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = transformers.AutoModel.from_pretrained(repo, trust_remote_code=True)
    return model.to(device).eval()


class ScriptedMagi:
    """A stand-in model for tests: a fixed answer in Magi's shape and types, and a line on
    stdout the way pulp's solver prints one, which must not reach the caller."""

    def predict_detections_and_associations(self, images: list[np.ndarray]) -> list[dict]:
        print("Result - Optimal solution found")  # what pulp's CBC solver prints
        height, width = images[0].shape[:2]
        half = width // 2
        return [
            {
                "panels": [[half, 0, width, height], [0, 0, half, height]],  # right first
                "texts": [[half + 10, 10, width - 10, height // 3]],
                "characters": [[half + 10, height // 3, width - 10, height - 10]],
                "text_character_associations": np.array([[0, 0]]),
                "character_cluster_labels": [np.int64(0)],
                "is_essential_text": [np.bool_(True)],
            }
        ]

    def assign_names_to_characters(self, images, characters, bank, clusters) -> list[str]:
        return [bank["names"][0] for _ in characters[0]]


def reply_stream() -> TextIO:
    """A copy of stdout for the replies. Stdout itself then points at stderr, for this
    process and for the programs it starts."""
    sys.stdout.flush()
    replies = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return replies


def reply(out: TextIO, message: dict[str, Any]) -> None:
    out.write(json.dumps(message, ensure_ascii=False) + "\n")
    out.flush()


def serve(model: Any, bank: dict[str, list[Any]] | None, requests: TextIO, out: TextIO) -> None:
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
                array = as_magi_array(image)
            reply(out, {"result": analyse_page(model, array, bank)})
        except Exception as exc:  # one bad page does not stop the worker
            traceback.print_exc()
            reply(out, {"error": f"{type(exc).__name__}: {exc}"})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Magi v2, one page per JSON request line")
    parser.add_argument("--repo", default="ragavsachdeva/magiv2")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--bank", default="", help="folder of character images")
    parser.add_argument("--scripted", action="store_true", help="a stand-in model (tests)")
    args = parser.parse_args(argv)
    out = reply_stream()
    requests = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8")
    info: dict[str, Any] = {"python": sys.executable, "scripted": args.scripted}
    try:
        if args.scripted:
            model: Any = ScriptedMagi()
        else:
            model = load_model(args.repo, args.device)
            import transformers

            info["transformers"] = transformers.__version__
        bank = load_character_bank(args.bank) if args.bank else None
    except Exception as exc:
        traceback.print_exc()
        reply(out, {"error": f"{type(exc).__name__}: {exc}"})
        return 1
    info["bank"] = len(bank["names"]) if bank else 0
    reply(out, {"ready": info})
    serve(model, bank, requests, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
