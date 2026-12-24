"""Mode suggestion at import (phase 5): which mode a chapter's pages look like.

Two kinds of evidence, the second better than the first:

- Page shapes, before anything is read. Webtoon strips are much taller than they are wide
  (a manga or comic page is about 1.4 times as tall as it is wide), so a chapter whose pages
  are mostly over 2.5 times as tall as wide suggests Manhwa. Ordinary pages suggest nothing,
  since manga and comic pages have the same shape.
- The script of the text, once the pages have been read: kana suggests Manga, Hangul
  Manhwa, and Latin letters with no CJK Comic. Chinese characters alone (no kana) suggest
  nothing, since no mode translates Chinese yet.

Advice only. A run never switches mode by itself, and a series keeps the mode it is bound to
(`modes.resolve_run_config` refuses another), so the advice for a bound series is to start
a new series in the suggested mode.
"""

from __future__ import annotations

import zipfile
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .textrules import SOURCE_SCRIPT_RANGES
from .workspace import IMAGE_EXTS, Workspace, natural_key

TALL_RATIO = 2.5  # height over width: a webtoon strip, not a page
MIN_LINES = 3  # read lines needed before the text says anything
MIN_SHARE = 0.6  # of the read lines (or pages), for a suggestion
SAMPLE_PAGES = 40  # page shapes looked at, from the start of the chapter
SCRIPT_MODES = {"kana": "manga", "hangul": "manhwa", "latin": "comic"}
SCRIPT_NAMES = {"kana": "kana", "hangul": "Hangul", "latin": "Latin script"}


@dataclass(frozen=True)
class ModeHint:
    mode: str  # manga | manhwa | comic
    reason: str  # "12 of 14 pages are tall strips"
    evidence: str  # shape | script

    def to_dict(self) -> dict[str, str]:
        return {"mode": self.mode, "reason": self.reason, "evidence": self.evidence}


# ---- page shapes ---------------------------------------------------------------------------


def hint_from_sizes(sizes: list[tuple[int, int]]) -> ModeHint | None:
    """Manhwa if most pages are tall strips, else None. `sizes`: (width, height)."""
    tall = sum(1 for width, height in sizes if width > 0 and height >= TALL_RATIO * width)
    if not sizes or tall < MIN_SHARE * len(sizes):
        return None
    return ModeHint("manhwa", f"{tall} of {len(sizes)} pages are tall strips", "shape")


def page_sizes(source: str | Path, limit: int = SAMPLE_PAGES) -> list[tuple[int, int]]:
    """(width, height) of the first pages of a folder of images or a CBZ/zip. Only the image
    headers are read. Pages that cannot be opened are left out."""
    from .chapters import _archive_pages, is_archive

    path = Path(source)
    sizes: list[tuple[int, int]] = []
    if is_archive(path):
        with zipfile.ZipFile(path) as archive:
            for info in _archive_pages(archive)[:limit]:
                try:
                    with archive.open(info) as fh, Image.open(fh) as image:
                        sizes.append(image.size)
                except (OSError, SyntaxError, ValueError):
                    continue
        return sizes
    if not path.is_dir():
        return sizes
    files = sorted(
        (p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=natural_key,
    )
    for file in files[:limit]:
        try:
            with Image.open(file) as image:
                sizes.append(image.size)
        except (OSError, SyntaxError, ValueError):
            continue
    return sizes


# ---- the script of the text ----------------------------------------------------------------


def _in(ch: str, ranges: Iterable[tuple[int, int]]) -> bool:
    return any(lo <= ord(ch) <= hi for lo, hi in ranges)


KANA = ((0x3041, 0x30FA), (0x31F0, 0x31FF), (0xFF66, 0xFF9D))  # no ・ or ー (shared marks)
HAN = ((0x4E00, 0x9FFF), (0x3400, 0x4DBF))


def line_script(text: str) -> str | None:
    """kana, hangul, han or latin: the script that tells a line's language, or None (no
    letters, or one stray Latin letter)."""
    if any(_in(ch, SOURCE_SCRIPT_RANGES["ko"]) for ch in text):
        return "hangul"
    if any(_in(ch, KANA) for ch in text):
        return "kana"  # Japanese, even with kanji in it
    if any(_in(ch, HAN) for ch in text):
        return "han"
    if sum(1 for ch in text if ch.isascii() and ch.isalpha()) >= 2:
        return "latin"
    return None


def hint_from_text(texts: Iterable[str]) -> ModeHint | None:
    """The mode the read lines' script suggests, or None (too few lines, no clear script,
    or Chinese)."""
    scripts = Counter(s for s in map(line_script, texts) if s)
    read = sum(scripts.values())
    if read < MIN_LINES:
        return None
    script, count = scripts.most_common(1)[0]
    if script not in SCRIPT_MODES or count < MIN_SHARE * read:
        return None
    reason = f"{SCRIPT_NAMES[script]} in {count} of {read} read lines"
    return ModeHint(SCRIPT_MODES[script], reason, "script")


def chapter_texts(ws: Workspace) -> list[str]:
    """The source text of every read line of a chapter (none before the read stage)."""
    texts = []
    for page_id in ws.page_ids():
        try:
            page = ws.load(page_id)
        except (OSError, ValueError):
            continue
        texts += [b.source_text for b in page.blocks if not b.skip and b.source_text.strip()]
    return texts


# ---- together ------------------------------------------------------------------------------


def suggest_mode(
    sizes: list[tuple[int, int]] | None = None, texts: Iterable[str] | None = None
) -> ModeHint | None:
    """The text's suggestion when the pages have been read, else the shapes'."""
    return (hint_from_text(texts) if texts is not None else None) or hint_from_sizes(sizes or [])


def suggest_for_input(source: str | Path) -> ModeHint | None:
    """At import: from the page shapes of a raw folder or CBZ."""
    return hint_from_sizes(page_sizes(source))


def suggest_for_chapter(ws: Workspace) -> ModeHint | None:
    """After the read stage: from the text. (The raw pages are no help by then: raw prep has
    cut tall strips into pages.)"""
    return hint_from_text(chapter_texts(ws))


def advice(hint: ModeHint | None, mode: str, *, ready: bool = True) -> str:
    """One line for the person, or "" when the pages fit the run's mode. `ready`: the
    suggested mode can run."""
    if hint is None or hint.mode == mode:
        return ""
    label = hint.mode.capitalize()
    text = (
        f"Mode suggestion: these pages look like {label} ({hint.reason}), and this run is "
        f"{mode}. Advice only: the run stays {mode}."
    )
    if ready:
        return text + f" For {label}, start a new series with --mode {hint.mode}."
    return text + f" {label} mode is planned, not ready yet."
