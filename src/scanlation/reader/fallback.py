"""Reread stage: the OCR fallback (`vision.ocr_fallback: vlm`).

It runs after the cleaner has released the vision models, so the vision LLM (role "ocr",
Qwen3.5-9B by default) never shares VRAM with the detector or manga-ocr. Only blocks whose
first read was flagged by `checks.py` are read again:

- the second read passes the checks: it is kept;
- it agrees with the first read (same text, ignoring spacing and punctuation): the first
  read is trusted after all, e.g. English "OK" in a Japanese page;
- the first read was empty and the second is not: the second is kept, with its flags;
- otherwise the first read is kept with its flags, and QC asks a person to check it.

A block that still has no text is marked `needs_human` (D3): it is never sent to the
translator, and QC raises a critical ticket routed to a person.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from ..agents.page_reader import block_glyph, read_block, regions_of
from ..deps import Deps
from ..reader.checks import check_read
from ..schema import PageScript, ReadFlag, TextBlock
from ..textrules import same_text
from ..vision.ocr import VlmOcr


def flagged(page: PageScript) -> list[TextBlock]:
    """Blocks the fallback reads again: typeset, and their kept read is flagged."""
    return [b for b in page.ordered() if not b.skip and b.read_flags]


def choose(
    first: str, first_flags: list[ReadFlag], second: str, second_flags: list[ReadFlag]
) -> tuple[str, list[ReadFlag], bool]:
    """(text to keep, its flags, True if the second read was kept)."""
    if second.strip() and not second_flags:
        return second, [], True
    if first.strip() and same_text(first, second):
        return first, [], False
    if not first.strip() and second.strip():
        return second, second_flags, True
    return first, first_flags, False


def reread_page(deps: Deps, page: PageScript, ocr: VlmOcr, engine: str) -> int:
    """Read the flagged blocks of one page again. Returns how many blocks were read."""
    blocks = flagged(page)
    if not blocks:
        return 0
    raw_path = deps.ws.root / page.images["raw"]
    image = Image.open(raw_path).convert("RGB")
    gray = np.asarray(image.convert("L"))
    lang = page.source_lang
    ocr.tag = f"{page.page_id}:ocr"
    for block in blocks:
        first_flags: list[ReadFlag] = [f for f in block.read_flags if f != "needs_human"]
        second, _ = read_block(ocr, image, block, raw_path, lang)
        if not deps.cfg.vision.ocr_checks:
            second_flags: list[ReadFlag] = [] if second.strip() else ["ocr_empty"]
        else:
            second_flags = check_read(
                second, regions_of(block), lang, block_glyph(gray, block), engine
            )
        block.read_log.append(f"{engine}: {', '.join(second_flags) or 'ok'}")
        text, flags, took_second = choose(block.source_text, first_flags, second, second_flags)
        block.source_text = text
        block.read_flags = flags
        if took_second:
            block.ocr_engine = engine
            block.ocr_conf = None
        if not text.strip():
            block.read_flags = ["ocr_empty", "needs_human"]
    deps.ws.save(page)
    return len(blocks)


def run(deps: Deps, page_ids: list[str]) -> int:
    """The reread stage for a chapter. Returns the number of blocks read again."""
    engine = deps.cfg.vision.ocr_fallback
    if engine == "none" or deps.cfg.vision.ocr == engine:
        return 0
    ocr = VlmOcr(deps.router, deps.cfg.pipeline.source_lang)
    total = 0
    for page_id in page_ids:
        total += reread_page(deps, deps.ws.load(page_id), ocr, engine)
    return total
