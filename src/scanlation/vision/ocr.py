"""OCR back-ends.

MangaOcrReader: kha-white/manga-ocr (Japanese, vertical text, furigana).
PaddleOcrReader: PaddleOCR 3.x (PP-OCRv5) detection + recognition on the crop. The
        Korean model (korean_PP-OCRv5_mobile_rec) reads Korean, English and digits.
VlmOcr: asks the vision LLM to transcribe a crop. Slower, but covers Korean, Chinese
        and poster text without another model.
SidecarOcr: reads ground truth from <image>.truth.json. For tests and the demo.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..router import Router
from ..schema import BBox, OcrOut
from .base import OcrResult, free_cuda


def crop(image: Image.Image, bbox: BBox, pad: int = 4) -> Image.Image:
    return image.crop(bbox.pad(pad, image.width, image.height).as_tuple())


class MangaOcrReader:
    def __init__(self) -> None:
        from manga_ocr import MangaOcr

        self._mocr: Any = MangaOcr()

    def read(self, image: Image.Image, bbox: BBox, *, source: Path | None = None) -> OcrResult:
        return OcrResult(text=self._mocr(crop(image, bbox).convert("RGB")).strip())

    def close(self) -> None:
        self._mocr = None
        free_cuda()


# pipeline.source_lang -> PaddleOCR `lang`
PADDLE_LANGS = {"ko": "korean", "ja": "japan", "zh": "ch", "en": "en", "ms": "latin"}
# Scripts written without spaces between words: OCR lines are joined with nothing.
NO_SPACE_LANGS = {"ja", "zh"}
# Latin-script languages where a trailing single hyphen at a line wrap joins the next row.
LATIN_LANGS = {"en", "ms"}
_HYPHEN_BREAK = re.compile(r"[A-Za-z]-$")
_STARTS_LETTER = re.compile(r"^[A-Za-z]")


def paddle_device(preference: str) -> str | None:
    """Our device setting in PaddleOCR's terms. None lets Paddle pick (GPU 0 if present)."""
    return {"cuda": "gpu", "cpu": "cpu"}.get(preference)


def join_lines(
    texts: Sequence[str], scores: Sequence[float], boxes: Sequence[Sequence[float]], lang: str
) -> OcrResult:
    """Put the text lines found in one bubble back together: top to bottom, then left to
    right on the same line. Confidence is the length-weighted mean of the line scores."""
    items = [
        (box, text.strip(), float(score))
        for text, score, box in zip(texts, scores, boxes, strict=False)
        if text and text.strip()
    ]
    if not items:
        return OcrResult(text="", conf=None)
    heights = [max(1.0, float(b[3]) - float(b[1])) for b, _, _ in items]
    tolerance = 0.5 * float(np.median(heights))
    rows: list[list[tuple[Sequence[float], str, float]]] = []
    for item in sorted(items, key=lambda i: (float(i[0][1]) + float(i[0][3])) / 2):
        centre = (float(item[0][1]) + float(item[0][3])) / 2
        if rows:
            last = rows[-1][0][0]
            if abs(centre - (float(last[1]) + float(last[3])) / 2) <= tolerance:
                rows[-1].append(item)
                continue
        rows.append([item])
    sep = "" if lang in NO_SPACE_LANGS else " "
    ordered_rows = [sorted(row, key=lambda i: float(i[0][0])) for row in rows]
    ordered = [i for row in ordered_rows for i in row]
    row_texts = [sep.join(t for _, t, _ in row) for row in ordered_rows]
    if lang in LATIN_LANGS and len(row_texts) > 1:
        merged = row_texts[0]
        for nxt in row_texts[1:]:
            if (
                _HYPHEN_BREAK.search(merged)
                and not merged.endswith("--")
                and _STARTS_LETTER.search(nxt)
            ):
                merged = merged[:-1] + nxt
            else:
                merged = merged + sep + nxt
        text = merged
    else:
        text = sep.join(row_texts)
    weight = sum(len(t) for _, t, _ in ordered)
    conf = sum(len(t) * s for _, t, s in ordered) / weight if weight else None
    return OcrResult(text=text, conf=conf)


def _field(result: Any, key: str) -> list:
    """Read one output field from a PaddleOCR result object (dict-like in 3.x)."""
    try:
        value = result[key]
    except (KeyError, TypeError):
        value = (getattr(result, "json", None) or {}).get("res", {}).get(key, [])
    if value is None:
        return []
    return value.tolist() if hasattr(value, "tolist") else list(value)


class PaddleOcrReader:
    """PaddleOCR on each text-region crop. Document preprocessing is off: a bubble crop is
    never rotated or warped, and those models only cost time and VRAM.

    Uses in-process `paddleocr` when available in the current Python (or when mocked in
    tests); otherwise spawns the `.venv-ko` overlay worker (`PaddleProcess`) so PaddleX
    never has to live in `.venv`."""

    def __init__(
        self,
        lang: str = "ko",
        device: str = "auto",
        model_lang: str | None = None,
        *,
        python: str = "",
        log_path: str | Path | None = None,
        process: Any = None,
        explicit_python: bool = False,
    ):
        from .paddle import SETUP_HINT, PaddleProcess, _same_python

        self.lang = lang
        resolved = model_lang or PADDLE_LANGS.get(lang)
        if resolved is None:
            raise ValueError(
                f"No PaddleOCR language for source_lang '{lang}'. Set vision.paddle_lang "
                "to a PaddleOCR lang code (for example korean, ch, japan, en)."
            )
        self.model_lang = resolved
        self._owns_process = False
        self._process: Any = process
        self._ocr: Any = None
        if self._process is not None:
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
        self._ocr = PaddleOCR(**kwargs)

    def read(self, image: Image.Image, bbox: BBox, *, source: Path | None = None) -> OcrResult:
        cropped = crop(image, bbox, pad=6).convert("RGB")
        if self._process is not None:
            texts, scores, boxes = self._process.predict(cropped)
            return join_lines(texts, scores, boxes, self.lang)
        rgb = np.asarray(cropped)
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])  # Paddle expects OpenCV channel order
        texts = []
        scores = []
        boxes = []
        for result in self._ocr.predict(bgr):
            texts += [str(t) for t in _field(result, "rec_texts")]
            scores += [float(s) for s in _field(result, "rec_scores")]
            boxes += [list(b) for b in _field(result, "rec_boxes")]
        return join_lines(texts, scores, boxes, self.lang)

    def close(self) -> None:
        if self._owns_process and self._process is not None:
            self._process.close()
        self._process = None
        self._ocr = None


_HIRAGANA_WORD = re.compile(r"^[ぁ-ゖー]{1,8}$")
_HAS_KANJI = re.compile(r"[\u4e00-\u9fff]")


def strip_furigana_prefix(text: str, lang: str = "ja") -> str:
    """D51: strip a leading vertical list of ruby/furigana words that a VLM sometimes
    transcribes before the main Japanese text (seen on p164's recap box: nine short
    hiragana-only lines before the kanji synopsis).

    Only removes 2+ consecutive leading short pure-hiragana lines when the remaining text
    contains kanji, so normal Japanese dialogue or hiragana-only bubbles are untouched."""
    cleaned = text.strip()
    if lang != "ja" or "\n" not in cleaned:
        return cleaned
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    idx = 0
    while idx < len(lines) and _HIRAGANA_WORD.fullmatch(lines[idx]):
        idx += 1
    if idx >= 2 and idx < len(lines):
        rest = "\n".join(lines[idx:])
        if _HAS_KANJI.search(rest):
            return rest
    return cleaned


class VlmOcr:
    SYSTEM = (
        "You are an OCR engine. Transcribe the text in the image exactly as written, in its "
        "original language and script. Do not translate, explain or add anything. "
        'Reply with JSON: {"text": "..."}. Use an empty string if there is no text.'
    )
    JA_FURIGANA_NOTE = (
        " Ignore small furigana (ruby pronunciation guides) printed beside or above kanji; "
        "transcribe only the main text in reading order."
    )

    def __init__(self, router: Router, lang: str = "ja"):
        self.router = router
        self.lang = lang
        self.tag = "ocr"  # the call log tag; the reread stage sets it per page

    def read(self, image: Image.Image, bbox: BBox, *, source: Path | None = None) -> OcrResult:
        system = self.SYSTEM + (self.JA_FURIGANA_NOTE if self.lang == "ja" else "")
        result = self.router.chat(
            "ocr",
            system,
            f"Transcribe the text ({self.lang}).",
            images=[crop(image, bbox, pad=8)],
            schema=OcrOut,
            payload={"mode": "ocr"},
            tag=self.tag,
        )
        parsed = result.parsed
        raw = parsed.text.strip() if isinstance(parsed, OcrOut) else ""
        return OcrResult(text=strip_furigana_prefix(raw, self.lang))

    def close(self) -> None:
        return None


class SidecarOcr:
    """Looks up the truth entry whose box overlaps the requested box the most."""

    def __init__(self) -> None:
        self._cache: dict[Path, list[dict]] = {}

    def _truth(self, source: Path) -> list[dict]:
        if source not in self._cache:
            sidecar = source.with_suffix(".truth.json")
            data = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else []
            self._cache[source] = data
        return self._cache[source]

    def read(self, image: Image.Image, bbox: BBox, *, source: Path | None = None) -> OcrResult:
        if source is None:
            return OcrResult(text="")
        best_text, best_overlap = "", 0
        for item in self._truth(source):
            overlap = bbox.intersection(BBox(**item["bbox"]))
            if overlap > best_overlap:
                best_text, best_overlap = item["text"], overlap
        return OcrResult(text=best_text, conf=1.0 if best_text else None)

    def close(self) -> None:
        return None
