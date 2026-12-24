"""OCR checks: when not to trust a read.

Each check is a trigger for the OCR fallback (see `fallback.py`). They are cheap and rough
on purpose: a false alarm costs one extra VLM read, and a fallback read that agrees with
the first one clears it. The thresholds are a first guess, to be tuned on real pages on
the 3080 (CHECKLIST.md, phase 4).
"""

from __future__ import annotations

import re

from ..schema import BBox, ReadFlag
from ..textrules import SOURCE_SCRIPT_RANGES, has_source_script, has_words

# A word character repeated this often in a row is an OCR loop, not a line ("ああああ" is
# a scream and passes; manga-ocr's failure mode is a long run of one character).
REPEAT_RUN = 6
# A region of `capacity` glyph cells: a read with more than TOO_LONG * capacity + slack
# characters is invented. There is no "too short" rule. In the Test 3 rerun (2 Dec) it
# flagged 11 of 64 lines and every read was right: a short shout in a big bubble
# ("うん", "まさか…", "…") fills a small share of the box, and correct reads ran from
# 0.6% to 19% of capacity with no gap between flagged and unflagged.
TOO_LONG = 3.0
TOO_LONG_SLACK = 4
# D45: a read longer than this (letters and digits only) is a decoder running on, whatever
# the region's size. Small type (a recap box) gives a big `capacity`, so the rule above lets
# it through. On 4 Dec the longest right read in 1,062 Gachiakuta blocks had 46 characters,
# and the longest of OpenMantra's 1,592 reference lines 36; manga-ocr's two runaway reads
# had 106 and 141. Japanese only: the other OCR engines read whole lines, not bubbles.
MAX_READ = {"ja": 80}
# D45: only manga-ocr runs on like that. The VLM fallback read the same p164 recap box
# right (a 170-character synopsis), and the cap rejected it, keeping manga-ocr's
# nonsense; other engines' reads are held to the region's size only.
RUNAWAY_ENGINES = {"manga_ocr"}


def capacity(boxes: list[BBox], glyph_px: float) -> float:
    """About how many glyphs fit the regions, from the typical glyph size."""
    if glyph_px < 4:
        return 0.0
    return sum(b.w * b.h for b in boxes) / (glyph_px * glyph_px)


def _longest_run(text: str) -> int:
    best = run = 0
    previous = ""
    for ch in text:
        run = run + 1 if ch == previous and ch.isalnum() else 1
        previous = ch
        best = max(best, run if ch.isalnum() else 0)
    return best


def check_read(
    text: str, boxes: list[BBox], lang: str, glyph_px: float = 0.0, engine: str = ""
) -> list[ReadFlag]:
    """Flags for one read of a block (its regions, or its box). Empty list: trusted.
    `engine`: the OCR engine that made the read (D45's cap is for manga-ocr only)."""
    compact = re.sub(r"\s+", "", text)
    if not compact:
        return ["ocr_empty"]
    flags: list[ReadFlag] = []
    if lang in SOURCE_SCRIPT_RANGES and has_words(compact) and not has_source_script(text, lang):
        flags.append("no_source_script")
    words = [ch for ch in compact if ch.isalnum()]
    if _longest_run(compact) >= REPEAT_RUN or (len(words) >= 8 and len(set(words)) == 1):
        flags.append("repeated_char")
    cap = capacity(boxes, glyph_px)
    runaway = engine in RUNAWAY_ENGINES
    too_long = runaway and len(words) > MAX_READ.get(lang, len(words))
    if too_long or (cap > 0 and len(compact) > TOO_LONG * cap + TOO_LONG_SLACK):
        flags.append("length_mismatch")
    return flags
