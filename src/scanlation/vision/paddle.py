"""PaddleOCR subprocess client and text-line detector (Manhwa, Comic, General image).

PaddleOCR lives in the `.venv-ko` overlay venv so PaddleX never conflicts with PyYAML or
`opencv-python-headless` in `.venv` (`scripts/install.ps1 -Korean`). `PaddleProcess` starts
`paddle_worker.py` once per language and serves both cropped-bubble OCR (`PaddleOcrReader`)
and full-page text-line detection (`PaddleLineDetector`) over JSON lines.
"""

from __future__ import annotations

import contextlib
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

from PIL import Image

from ..reader.group import group_lines, merge_group
from ..schema import BBox, Detection
from .paddle_worker import predict_image

__all__ = ["PaddleError", "PaddleLineDetector", "PaddleProcess"]

WORKER = Path(__file__).with_name("paddle_worker.py")
START_TIMEOUT_S = 600.0
PAGE_TIMEOUT_S = 180.0
SETUP_HINT = "PaddleOCR runs in the .venv-ko overlay venv (scripts/install.ps1 -Korean)"


class PaddleError(RuntimeError):
    pass


class PaddleProcess:
    """PaddleOCR in another Python (`paddle_worker.py`), asked about one image at a time."""

    def __init__(
        self,
        python: str,
        model_lang: str,
        device: str = "auto",
        log_path: str | Path | None = None,
        *,
        extra_args: tuple[str, ...] = (),
        start_timeout: float = START_TIMEOUT_S,
        page_timeout: float = PAGE_TIMEOUT_S,
    ):
        command = [python, str(WORKER), "--lang", model_lang, "--device", device, *extra_args]
        self.python = python
        self.model_lang = model_lang
        self.page_timeout = page_timeout
        self.log_path = Path(log_path or Path(tempfile.gettempdir()) / "paddle.log")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("a", encoding="utf-8")
        self._log.write("$ " + subprocess.list2cmdline(command) + "\n")
        self._log.flush()
        self._closed = False
        self._tmp = Path(tempfile.mkdtemp(prefix="paddle_"))
        env = {
            **os.environ,
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUTF8": "1",
            "DISABLE_MODEL_SOURCE_CHECK": "True",
            "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK": "True",
        }
        try:
            self._proc = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._log,
                text=True,
                encoding="utf-8",
                bufsize=1,
                env=env,
            )
        except OSError as exc:
            self._log.close()
            shutil.rmtree(self._tmp, ignore_errors=True)
            self._closed = True
            raise PaddleError(f"Cannot start {python} ({exc}). {SETUP_HINT}") from exc
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        try:
            self.info: dict[str, Any] = self._receive(start_timeout, "start")["ready"]
        except PaddleError as exc:
            self.close()
            raise PaddleError(f"PaddleOCR did not start with {python}: {exc}. {SETUP_HINT}") from (
                exc
            )

    def _read(self) -> None:
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def _receive(self, timeout: float, what: str) -> dict[str, Any]:
        while True:
            try:
                line = self._lines.get(timeout=timeout)
            except queue.Empty:
                raise PaddleError(
                    f"no answer for {what} in {timeout:.0f} s (see {self.log_path})"
                ) from None
            if line is None:
                code = self._proc.wait()
                raise PaddleError(f"it stopped (exit code {code}) (see {self.log_path})")
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                self._log.write(f"[not a reply] {line}")
                continue
            if "error" in message:
                raise PaddleError(f"{message['error']} (see {self.log_path})")
            return message

    def predict(self, image: Image.Image) -> tuple[list[str], list[float], list[list[float]]]:
        if self._closed:
            raise PaddleError("PaddleOCR worker was closed")
        path = self._tmp / "image.png"
        image.convert("RGB").save(path)
        try:
            assert self._proc.stdin is not None
            self._proc.stdin.write(json.dumps({"image": str(path)}) + "\n")
            self._proc.stdin.flush()
        except OSError as exc:
            raise PaddleError(f"PaddleOCR is not running ({exc}); see {self.log_path}") from exc
        try:
            res = self._receive(self.page_timeout, "an image")["result"]
        except PaddleError as exc:
            raise PaddleError(f"PaddleOCR failed on an image: {exc}") from exc
        return list(res.get("texts", [])), list(res.get("scores", [])), list(res.get("boxes", []))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(OSError, ValueError):
            if self._proc.poll() is None and self._proc.stdin is not None:
                self._proc.stdin.write('{"quit": true}\n')
                self._proc.stdin.close()
        try:
            self._proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()
        self._reader.join(timeout=5)
        with contextlib.suppress(OSError, ValueError):
            if self._proc.stdout is not None:
                self._proc.stdout.close()
        self._log.close()
        shutil.rmtree(self._tmp, ignore_errors=True)


def _same_python(python: str) -> bool:
    if not python:
        return True
    try:
        return Path(python).resolve() == Path(sys.executable).resolve()
    except OSError:
        return python == sys.executable


class PaddleLineDetector:
    """General-image text-line detector backed by PaddleOCR + `group_lines`.

    Detects individual text lines on posters, signs, or screenshots and clusters stacked
    lines into multi-line `text_free` blocks so the translator and typesetter treat each
    headline or caption as one block."""

    def __init__(
        self,
        lang: str = "ja",
        device: str = "auto",
        model_lang: str | None = None,
        *,
        python: str = "",
        log_path: str | Path | None = None,
        process: PaddleProcess | None = None,
        engine: Any = None,
        explicit_python: bool = False,
    ):
        from .ocr import PADDLE_LANGS, paddle_device

        self.lang = lang
        resolved = model_lang or PADDLE_LANGS.get(lang)
        if resolved is None:
            raise ValueError(
                f"No PaddleOCR language for source_lang '{lang}'. Set vision.paddle_lang "
                "to a PaddleOCR lang code (for example korean, ch, japan, en, latin)."
            )
        self.model_lang = resolved
        self._owns_process = False
        self._process: PaddleProcess | None = process
        self._engine: Any = engine
        if self._process is not None or self._engine is not None:
            return
        if explicit_python and not _same_python(python):
            self._process = PaddleProcess(python, resolved, device, log_path)
            self._owns_process = True
            return
        try:
            os.environ.setdefault("DISABLE_MODEL_SOURCE_CHECK", "True")
            os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
            from paddleocr import PaddleOCR  # type: ignore[import-not-found]
        except ImportError:
            if python and not _same_python(python):
                self._process = PaddleProcess(python, resolved, device, log_path)
                self._owns_process = True
                return
            raise ImportError(f"paddleocr is not installed. {SETUP_HINT}") from None
        kwargs: dict[str, Any] = {
            "lang": resolved,
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
        }
        if paddle_device(device):
            kwargs["device"] = paddle_device(device)
        self._engine = PaddleOCR(**kwargs)

    def detect(self, image: Image.Image) -> list[Detection]:
        rgb = image.convert("RGB")
        if self._process is not None:
            _, scores, boxes = self._process.predict(rgb)
        else:
            res = predict_image(self._engine, rgb)
            scores, boxes = res["scores"], res["boxes"]
        raw: list[Detection] = []
        for idx, coords in enumerate(boxes):
            if len(coords) < 4:
                continue
            x1, y1, x2, y2 = (round(float(v)) for v in coords[:4])
            box = BBox(x1=min(x1, x2), y1=min(y1, y2), x2=max(x1, x2), y2=max(y1, y2)).clip(
                rgb.width, rgb.height
            )
            if box.w < 4 or box.h < 4:
                continue
            score = float(scores[idx]) if idx < len(scores) else 0.9
            raw.append(Detection(label="text_free", bbox=box, score=score, source="paddle"))
        if not raw:
            return []
        merged: list[Detection] = []
        for group in group_lines(raw, rtl=False):
            det, _ = merge_group(raw, group)
            merged.append(det.model_copy(update={"source": "paddle"}))
        return merged

    def close(self) -> None:
        if self._owns_process and self._process is not None:
            self._process.close()
        self._process = None
        self._engine = None
