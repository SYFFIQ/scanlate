"""Interfaces the agents depend on. Real models and test stand-ins both implement these."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from ..schema import BBox, Detection


@dataclass
class OcrResult:
    text: str
    conf: float | None = None


class Detector(Protocol):
    def detect(self, image: Image.Image) -> list[Detection]: ...

    def close(self) -> None: ...


class Ocr(Protocol):
    def read(self, image: Image.Image, bbox: BBox, *, source: Path | None = None) -> OcrResult: ...

    def close(self) -> None: ...


class PanelDetector(Protocol):
    def detect_panels(self, image: Image.Image, rtl: bool = True) -> list[BBox]:
        """Panel boxes in reading order."""
        ...

    def close(self) -> None: ...


class SpeakerFinder(Protocol):
    def speakers(self, image: Image.Image, boxes: list[BBox]) -> list[str | None]:
        """Who says each text box (a name, a page-local label, or None)."""
        ...

    def close(self) -> None: ...


class Upscaler(Protocol):
    def upscale(self, image: Image.Image, size: tuple[int, int]) -> Image.Image:
        """The image enlarged to exactly `size` (width, height)."""
        ...

    def close(self) -> None: ...


class Inpainter(Protocol):
    def inpaint(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """image: HxWx3 uint8 RGB; mask: HxW uint8, 255 where content must be removed."""
        ...

    def close(self) -> None: ...


def pick_device(preference: str = "auto") -> str:
    if preference != "auto":
        return preference
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def free_cuda() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
