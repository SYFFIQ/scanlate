"""Magi v2 (ragavsachdeva/magiv2): panels, text boxes in reading order and speaker links.

One model answers three steps of the reader chain, so it is loaded once (`Deps.magi`) and
its answer for a page is cached:
- panels (`vision.panel_detector: magi`), behind the `PanelDetector` protocol;
- text boxes as the detector fallback (`vision.detector_fallback: magi`): dialogue boxes
  (Magi's "essential text") become `text_bubble`, the rest `text_free`;
- speakers (`vision.speakers: magi`): each text box linked to a character. With a character
  bank (a folder of images named after the characters) Magi names them; without one, the
  speaker is a page-local label ("#1", "#2") so the translator can still see which lines
  one character says.

Magi's code needs transformers 4 and the main venv has 5 (D7, D16), so the model runs in a
separate process with the tools venv's Python (`tools_python`, requirements-tools.txt):
`magi_worker.py`, one page per request. Its output goes to `magi.log` in the chapter
folder. Tests hand `MagiV2` a stand-in model instead, which runs in this process.

Written from the model card and `modelling_magiv2.py` (`predict_detections_and_associations`
returns panels, texts, characters as x1, y1, x2, y2 in page pixels, sorted in manga reading
order, plus `text_character_associations`, `character_cluster_labels` and
`is_essential_text`). Not yet run on the GPU; its VRAM next to RT-DETR and manga-ocr (now
in another process, with its own CUDA context) is to be measured on the 3080. Licence:
personal, research, non-commercial use.
"""

from __future__ import annotations

import contextlib
import hashlib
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

from ..schema import BBox, Detection
from .base import free_cuda
from .magi_worker import analyse_page, as_magi_array, load_character_bank
from .panels import order_boxes

__all__ = ["MagiError", "MagiProcess", "MagiV2", "as_magi_array", "load_character_bank"]

WORKER = Path(__file__).with_name("magi_worker.py")
START_TIMEOUT_S = 1800.0  # the first start downloads the model, about 2 GB
PAGE_TIMEOUT_S = 300.0
SETUP_HINT = "Magi v2 runs in the tools venv: requirements-tools.txt (scripts/install.ps1 -Tools)"


class MagiError(RuntimeError):
    pass


def to_box(values: list[float], width: int, height: int) -> BBox:
    x1, y1, x2, y2 = (round(float(v)) for v in values[:4])
    return BBox(x1=x1, y1=y1, x2=x2, y2=y2).clip(width, height)


class MagiProcess:
    """Magi v2 in another Python (`magi_worker.py`), asked about one page at a time."""

    def __init__(
        self,
        python: str,
        repo: str,
        device: str = "auto",
        character_bank: str = "",
        log_path: str | Path | None = None,
        *,
        extra_args: tuple[str, ...] = (),
        start_timeout: float = START_TIMEOUT_S,
        page_timeout: float = PAGE_TIMEOUT_S,
    ):
        command = [python, str(WORKER), "--repo", repo, "--device", device]
        if character_bank:
            command += ["--bank", str(Path(character_bank).resolve())]
        command += list(extra_args)
        self.python = python
        self.page_timeout = page_timeout
        self.log_path = Path(log_path or Path(tempfile.gettempdir()) / "magi.log")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("a", encoding="utf-8")
        self._log.write("$ " + subprocess.list2cmdline(command) + "\n")
        self._log.flush()
        self._closed = False
        self._tmp = Path(tempfile.mkdtemp(prefix="magi_"))
        try:
            self._proc = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._log,
                text=True,
                encoding="utf-8",
                bufsize=1,
                env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"},
            )
        except OSError as exc:
            self._log.close()
            shutil.rmtree(self._tmp, ignore_errors=True)
            self._closed = True
            raise MagiError(f"Cannot start {python} ({exc}). {SETUP_HINT}") from exc
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        try:
            self.info: dict[str, Any] = self._receive(start_timeout, "start")["ready"]
        except MagiError as exc:
            self.close()
            raise MagiError(f"Magi v2 did not start with {python}: {exc}. {SETUP_HINT}") from exc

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
                raise MagiError(
                    f"no answer for {what} in {timeout:.0f} s (see {self.log_path})"
                ) from None
            if line is None:
                code = self._proc.wait()
                raise MagiError(f"it stopped (exit code {code}) (see {self.log_path})")
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                self._log.write(f"[not a reply] {line}")  # stray output: keep it, read on
                continue
            if "error" in message:
                raise MagiError(f"{message['error']} (see {self.log_path})")
            return message

    def analyse(self, image: Image.Image) -> dict[str, Any]:
        if self._closed:
            raise MagiError("Magi v2 was closed")
        path = self._tmp / "page.png"
        image.save(path)
        try:
            assert self._proc.stdin is not None
            self._proc.stdin.write(json.dumps({"image": str(path)}) + "\n")
            self._proc.stdin.flush()
        except OSError as exc:  # the worker has gone
            raise MagiError(f"Magi v2 is not running ({exc}); see {self.log_path}") from exc
        try:
            return self._receive(self.page_timeout, "a page")["result"]
        except MagiError as exc:
            raise MagiError(f"Magi v2 failed on a page: {exc}") from exc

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
        self._reader.join(timeout=5)  # the worker has exited: its stdout is at the end
        with contextlib.suppress(OSError, ValueError):
            if self._proc.stdout is not None:
                self._proc.stdout.close()
        self._log.close()
        shutil.rmtree(self._tmp, ignore_errors=True)


class MagiV2:
    def __init__(
        self,
        repo: str = "ragavsachdeva/magiv2",
        device: str = "auto",
        character_bank: str = "",
        model: Any = None,
        *,
        python: str = "",
        log_path: str | Path | None = None,
    ):
        self.model: Any = model
        self.process: MagiProcess | None = None
        self.bank: dict[str, list[Any]] | None = None
        if model is None:
            self.process = MagiProcess(
                python or sys.executable, repo, device, character_bank, log_path
            )
        elif character_bank:
            self.bank = load_character_bank(character_bank)
        self._cache: tuple[str, dict[str, Any]] | None = None

    # ---- one prediction per page ---------------------------------------------------------
    def analyse(self, image: Image.Image) -> dict[str, Any]:
        key = hashlib.sha1(image.tobytes()).hexdigest()
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        if self.process is not None:
            result = self.process.analyse(image)
        else:
            result = analyse_page(self.model, as_magi_array(image), self.bank)
        self._cache = (key, result)
        return result

    # ---- PanelDetector ---------------------------------------------------------------------
    def detect_panels(self, image: Image.Image, rtl: bool = True) -> list[BBox]:
        boxes = [to_box(b, image.width, image.height) for b in self.analyse(image)["panels"]]
        boxes = [b for b in boxes if b.area > 0]
        if rtl:
            return boxes  # Magi sorts panels in manga (right-to-left) order
        return [boxes[i] for i in order_boxes(boxes, rtl=False)]

    # ---- Detector (text boxes, as the fallback) --------------------------------------------
    def detect(self, image: Image.Image) -> list[Detection]:
        result = self.analyse(image)
        essential = list(result.get("is_essential_text") or [])
        out = []
        for i, values in enumerate(result["texts"]):
            box = to_box(values, image.width, image.height)
            if box.area == 0:
                continue
            dialogue = bool(essential[i]) if i < len(essential) else True
            out.append(Detection(label="text_bubble" if dialogue else "text_free", bbox=box))
        return out

    # ---- SpeakerFinder ---------------------------------------------------------------------
    def speakers(self, image: Image.Image, boxes: list[BBox]) -> list[str | None]:
        result = self.analyse(image)
        texts = [to_box(v, image.width, image.height) for v in result["texts"]]
        speaker_of = {int(t): int(c) for t, c in result.get("text_character_associations", [])}
        clusters = list(result.get("character_cluster_labels") or [])
        names = result.get("character_names")
        out: list[str | None] = []
        for box in boxes:
            best, overlap = None, 0.0
            for i, text in enumerate(texts):
                share = box.intersection(text) / max(1, min(box.area, text.area))
                if share > overlap:
                    best, overlap = i, share
            char = speaker_of.get(best) if best is not None and overlap >= 0.3 else None
            if char is None:
                out.append(None)
            elif names and char < len(names) and names[char] not in ("", "Other"):
                out.append(str(names[char]))
            else:
                label = clusters[char] if char < len(clusters) else char
                out.append(f"#{int(label) + 1}")
        return out

    def close(self) -> None:
        if self.process is not None:
            self.process.close()
            self.process = None
        self.model = None
        self._cache = None
        free_cuda()
