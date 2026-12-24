"""SFX subtitles (phase 7, `sfx.mode: subtitle`).

Sound effects stay in the art: redrawing them is out of scope (a Won't). Instead each one
gets a small outlined English label in free space beside it, the way many scanlation groups
subtitle SFX. Nothing is erased.

Three steps:
1. read (the "sfx" stage, after the vision models unload): every sound effect left in the
   art (found by the detector's free-text class and the D20 glyph-size rule) gets an English
   sound word. The sound-word table below answers first, so common sounds always get the
   same word (ゴゴゴ -> RUMBLE, ドキドキ -> BA-DUMP); otherwise the vision LLM (the
   translator's model, already loaded for the next stage) reads the crop and gives the
   reading and a word. Text it says is not a sound (a sign) gets no label.
2. letter (in the typesetter): the label goes below, above, beside or inside the SFX,
   wherever it overlaps no bubble, no typeset line and no other label.
3. check (QC): a label exists, is English and found room. These are minor notes for a
   person; labels never go to the LLM reviewer, whose line list holds typeset lines only.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping

from PIL import Image, ImageDraw, ImageFont

from .. import prompts
from ..config import Config
from ..deps import Deps
from ..router import ReplyError
from ..schema import BBox, PageScript, SfxLabel, SfxOut, TextBlock
from ..textrules import has_source_script
from ..vision.ocr import crop

# Common Japanese sound effects -> one English sound word each. Keys are written as they
# appear in manga and normalised on lookup (see `normalise`): hiragana and katakana match,
# a trailing ッ and punctuation are dropped, and a repeated sound matches its unit, so
# ゴゴゴゴ finds ゴゴゴ and どきどき finds ドキドキ.
SOUND_WORDS: dict[str, str] = {
    "ゴゴゴ": "RUMBLE",
    "ゴロゴロ": "RUMBLE",
    "ドドド": "THOOM",
    "ドキドキ": "BA-DUMP",
    "ドクン": "THUMP",
    "ドン": "BOOM",
    "ドーン": "BOOM",
    "バン": "BANG",
    "ガン": "BAM",
    "ゴン": "BONK",
    "ドカッ": "WHAM",
    "バキッ": "CRACK",
    "ボキッ": "SNAP",
    "バシッ": "SMACK",
    "ガシャン": "CRASH",
    "ガチャ": "CLICK",
    "カチッ": "CLICK",
    "カン": "CLANG",
    "ガタッ": "CLATTER",
    "バタン": "SLAM",
    "ドサッ": "THUD",
    "ザッ": "SHF",
    "ザー": "SHAAA",
    "ザワザワ": "MURMUR",
    "シーン": "SILENCE",
    "ゴクッ": "GULP",
    "ゴクリ": "GULP",
    "パチパチ": "CLAP",
    "ブン": "WHOOSH",
    "ヒュー": "WHOOSH",
    "ビュン": "ZOOM",
    "スッ": "SWISH",
    "ビリビリ": "CRACKLE",
    "ズキズキ": "THROB",
    "ゾクッ": "SHIVER",
    "ギュッ": "SQUEEZE",
    "ギロッ": "GLARE",
    "ジーッ": "STARE",
    "ニコッ": "SMILE",
    "キラキラ": "SPARKLE",
    "ピクッ": "TWITCH",
    "ビクッ": "FLINCH",
    "チュッ": "SMOOCH",
    "ポン": "PAT",
    "トン": "TAP",
    "コツコツ": "TAP",
    "ピンポン": "DING-DONG",
    "ジャーン": "TA-DA",
    # D44: common short action/lighter sounds that could otherwise be misread as names
    "シュボ": "FLICK",
    "パッ": "FLASH",
    "サッ": "SWISH",
    "ガッ": "GRAB",
    "ボッ": "WHOOSH",
}

_DROP = set("！!？?…‥・。、.,~〜～ 　「」『』\"'")
_ENGLISH = re.compile(r"^[A-Z][A-Z0-9' .!?-]*$")
MAX_WORDS = 3
MAX_CHARS = 24
STEP_GAP = 0.35  # gap between the SFX and its label, of the label's font size


def to_katakana(text: str) -> str:
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in text)


def normalise(text: str) -> str:
    """The lookup key of a sound: katakana, no punctuation or spaces, no trailing ッ, and a
    sound repeated two or more times reduced to one."""
    text = to_katakana(unicodedata.normalize("NFKC", text))
    text = "".join(c for c in text if c not in _DROP)
    text = text.rstrip("ッ")
    for size in range(1, len(text) // 2 + 1):
        unit = text[:size]
        if len(text) % size == 0 and unit * (len(text) // size) == text:
            return unit
    return text


def sound_table(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    table = {normalise(k): v for k, v in SOUND_WORDS.items()}
    table.update({normalise(k): tidy_word(v) for k, v in (extra or {}).items()})
    return table


def table_word(text: str, table: Mapping[str, str]) -> str | None:
    """The table's word for a sound, or None. A long vowel mark is ignored when the exact
    form has no entry (ドーン finds ドン)."""
    key = normalise(text)
    if not key:
        return None
    return table.get(key) or table.get(normalise(key.replace("ー", "")))


def tidy_word(text: str) -> str:
    """A model's sound word as a label: capitals, no quotes, at most three words."""
    text = unicodedata.normalize("NFKC", text).strip().strip("\"'*").upper()
    words = text.split()[:MAX_WORDS]
    return " ".join(words)[:MAX_CHARS]


def is_english(text: str) -> bool:
    return bool(text) and bool(_ENGLISH.match(text)) and not has_source_script(text, "ja")


def candidates(page: PageScript) -> list[TextBlock]:
    """Sound effects left in the art: the D20 rule's SFX and free text outside bubbles,
    never margin text, and only with a read to go on."""
    return [
        b
        for b in page.ordered()
        if b.skip
        and b.kind in ("sfx", "free_text")
        and b.note != "margin text"
        and b.source_text.strip()
    ]


SYSTEM = (
    "You read sound effects (SFX) in {src} comics. The image is a crop of one piece of "
    "text drawn in the art. Say whether it is a sound effect (a noise, or a sound-like "
    "word for a feeling or motion such as a heartbeat or a stare), not a sign or a "
    "caption. Give its reading in kana, and one English comic sound word for it in "
    "capitals (one to three words, such as RUMBLE, BA-DUMP or CLICK). Reply with JSON: "
    '{{"is_sfx": true, "reading": "...", "sound": "..."}}'
)


def read_block(deps: Deps, page: PageScript, block: TextBlock, image: Image.Image) -> None:
    table = sound_table(deps.cfg.sfx.sound_words)
    word = table_word(block.source_text, table)
    if word is not None:
        block.sfx = SfxLabel(reading=block.source_text, text=word, source="table")
        return
    if not deps.cfg.sfx.use_model:
        block.sfx = SfxLabel(reading=block.source_text, text="", source="table")
        return
    try:
        result = deps.router.chat(
            "translator",
            SYSTEM.format(src=prompts.lang(page.source_lang)),
            f"OCR read (may be wrong): {block.source_text}",
            images=[crop(image, block.bbox, pad=12)],
            schema=SfxOut,
            payload={"mode": "sfx", "text": block.source_text},
            tag=f"{page.page_id}:sfx:{block.id}",
        )
    except ReplyError:
        block.sfx = SfxLabel(reading=block.source_text, text="", source="model")
        return
    out = result.parsed
    if not isinstance(out, SfxOut) or not out.is_sfx:
        block.sfx = None  # a sign or other text: no label
        return
    reading = out.reading.strip() or block.source_text
    word = table_word(reading, table)
    block.sfx = SfxLabel(
        reading=reading,
        text=word or tidy_word(out.sound),
        source="table" if word else "model",
    )


def read_page(deps: Deps, page: PageScript) -> int:
    """Give each sound effect on the page its label text. Returns how many were read."""
    blocks = [b for b in candidates(page) if not (b.sfx and b.sfx.source == "person")]
    if not blocks:
        return 0
    image = Image.open(deps.ws.root / page.images["raw"]).convert("RGB")
    for block in blocks:
        read_block(deps, page, block, image)
    deps.ws.save(page)
    return len(blocks)


def run(deps: Deps, page_ids: Iterable[str]) -> int:
    """The sfx stage. Does nothing unless `sfx.mode` is subtitle."""
    if deps.cfg.sfx.mode != "subtitle":
        return 0
    return sum(read_page(deps, deps.ws.load(pid)) for pid in page_ids)


# ---- lettering ----------------------------------------------------------------------------


def _label_size(cfg: Config, width: int) -> int:
    return max(cfg.sfx.min_size_px, round(cfg.sfx.size_ratio * width))


def _spots(sfx: BBox, w: float, h: float, gap: float) -> list[tuple[float, float]]:
    """Top-left corners to try, in order: below, above, right, left, then inside the SFX
    at its foot and head."""
    cx = (sfx.x1 + sfx.x2) / 2 - w / 2
    cy = (sfx.y1 + sfx.y2) / 2 - h / 2
    return [
        (cx, sfx.y2 + gap),
        (cx, sfx.y1 - gap - h),
        (sfx.x2 + gap, cy),
        (sfx.x1 - gap - w, cy),
        (cx, sfx.y2 - h - gap),
        (cx, sfx.y1 + gap),
    ]


def _overlaps(box: BBox, others: Iterable[BBox]) -> bool:
    return any(box.x1 < o.x2 and o.x1 < box.x2 and box.y1 < o.y2 and o.y1 < box.y2 for o in others)


def place(
    sfx: BBox, size: tuple[float, float], page: tuple[int, int], obstacles: list[BBox], gap: float
) -> BBox | None:
    """Where a label of `size` goes beside the SFX box: the first spot inside the page that
    overlaps none of the obstacles, or None."""
    w, h = size
    width, height = page
    for x, y in _spots(sfx, w, h, gap):
        x = min(max(0.0, x), width - w)
        y = min(max(0.0, y), height - h)
        box = BBox(x1=round(x), y1=round(y), x2=round(x + w), y2=round(y + h))
        if box.x1 < 0 or box.y1 < 0 or box.x2 > width or box.y2 > height:
            continue
        if not _overlaps(box, obstacles):
            return box
    return None


def obstacles(page: PageScript) -> list[BBox]:
    """What a label must never cover: bubbles and typeset lines."""
    boxes = []
    for block in page.blocks:
        if block.skip:
            continue
        boxes.append(block.bubble or block.bbox)
        if block.render is not None:
            boxes.append(block.render.box)
    return boxes


def letter_page(deps: Deps, page: PageScript, image: Image.Image) -> None:
    """Draw every SFX label on the typeset page (black, outlined in white)."""
    from .typesetter import font_path_for, load_font

    cfg = deps.cfg
    draw = ImageDraw.Draw(image)
    font_path = font_path_for(cfg.typeset, "sfx")
    base = _label_size(cfg, page.width)
    taken = obstacles(page)
    for block in page.blocks:
        label = block.sfx
        if label is None:
            continue
        label.box = None
        label.size = 0
        if not block.skip or not is_english(label.text):
            continue
        for size in (base, max(cfg.sfx.min_size_px, round(base * 0.8))):
            font = load_font(font_path, size)
            stroke = max(2, size // 6)
            box = _text_box(draw, label.text, font, stroke)
            spot = place(block.bbox, box, (page.width, page.height), taken, size * STEP_GAP)
            if spot is None:
                continue
            draw.text(
                ((spot.x1 + spot.x2) / 2, (spot.y1 + spot.y2) / 2),
                label.text,
                font=font,
                fill=(0, 0, 0),
                anchor="mm",
                stroke_width=stroke,
                stroke_fill=(255, 255, 255),
            )
            label.box, label.size = spot, size
            taken.append(spot)
            break


def _text_box(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    stroke: int,
) -> tuple[float, float]:
    x1, y1, x2, y2 = draw.textbbox((0, 0), text, font=font, anchor="mm", stroke_width=stroke)
    return float(x2 - x1), float(y2 - y1)


# ---- QC and the report ---------------------------------------------------------------------


def problems(page: PageScript) -> list[tuple[str, str]]:
    """(block id, message) for each label QC should note."""
    found = []
    for block in page.ordered():
        label = block.sfx
        if label is None or not block.skip:
            continue
        if not label.text:
            found.append((block.id, f"No English label for the sound effect {label.reading}."))
        elif not is_english(label.text):
            found.append((block.id, f"The sound effect's label is not English: {label.text}"))
        elif label.box is None:
            found.append((block.id, f"No free space beside the sound effect for {label.text}."))
    return found


def label_stats(pages: Iterable[PageScript]) -> dict[str, int]:
    labels = [b.sfx for p in pages for b in p.blocks if b.sfx is not None]
    return {
        "labels": sum(1 for s in labels if s.box is not None),
        "from_table": sum(1 for s in labels if s.source == "table" and s.text),
        "from_model": sum(1 for s in labels if s.source == "model" and s.text),
        "no_word": sum(1 for s in labels if not s.text),
        "no_room": sum(1 for s in labels if s.text and s.box is None),
    }
