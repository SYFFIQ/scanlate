"""No-GPU demo: synthetic manga pages plus scripted stand-ins for the LLMs.

`scanlate demo` runs the real orchestrator, cleaner, typesetter, QC checks and memory on
pages drawn here. Only the models are fake. One line is deliberately too long for its
bubble so the QC fix loop has something to do.

`scanlate demo --lang ko` draws the same story as a Korean page: horizontal Hangul, and the
layout mirrored so it reads left to right like a manhwa.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .router import FakeCall, FakeRouter

CJK_FONTS = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "C:/Windows/Fonts/YuGothM.ttc",
    "C:/Windows/Fonts/meiryo.ttc",
    "C:/Windows/Fonts/msgothic.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
]
HANGUL_FONTS = [
    "C:/Windows/Fonts/malgun.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
]

# (centre x, centre y, radius x, radius y, text)
PAGES: list[list[tuple[int, int, int, int, str]]] = [
    [
        (690, 190, 135, 115, "おはよう、ユキ！"),
        (230, 310, 145, 120, "遅刻するよ、早く！"),
        (245, 770, 140, 125, "まって、アカネ先輩！"),
        (140, 1090, 66, 54, "えっ？"),
        (665, 820, 155, 135, "星ノ宮学園へようこそ。"),
    ],
    [
        (660, 220, 160, 135, "星ノ宮学園の生徒会長だ。"),
        (240, 330, 135, 115, "ユキ、こっちだ！"),
        (450, 900, 150, 125, "はい、アカネ先輩！"),
    ],
]

# Same bubbles as PAGES, mirrored left to right when drawn (see make_page).
PAGES_KO: list[list[tuple[int, int, int, int, str]]] = [
    [
        (690, 190, 135, 115, "안녕, 지우야!"),
        (230, 310, 145, 120, "늦겠어, 빨리 와!"),
        (245, 770, 140, 125, "기다려요, 하나 선배!"),
        (140, 1090, 66, 54, "어?"),
        (665, 820, 155, 135, "별빛고등학교에 온 걸 환영해."),
    ],
    [
        (660, 220, 160, 135, "내가 별빛고등학교 학생회장이야."),
        (240, 330, 135, 115, "지우야, 이쪽이야!"),
        (450, 900, 150, 125, "네, 하나 선배!"),
    ],
]

TRANSLATIONS = {
    "おはよう、ユキ！": "Morning, Yuki!",
    "遅刻するよ、早く！": "We'll be late, hurry up!",
    "まって、アカネ先輩！": "Wait for me, Akane-senpai!",
    "えっ？": "Huh? What on earth are you even talking about right now, all of a sudden?",
    "星ノ宮学園へようこそ。": "Welcome to Hoshinomiya Academy.",
    "星ノ宮学園の生徒会長だ。": "I'm the student council president of Hoshinomiya Academy.",
    "ユキ、こっちだ！": "Yuki, over here!",
    "はい、アカネ先輩！": "Coming, Akane-senpai!",
    "안녕, 지우야!": "Hi, Jiwoo!",
    "늦겠어, 빨리 와!": "We'll be late, hurry up!",
    "기다려요, 하나 선배!": "Wait for me, Hana-sunbae!",
    "어?": "Huh? What on earth are you even talking about right now, all of a sudden?",
    "별빛고등학교에 온 걸 환영해.": "Welcome to Byeolbit High.",
    "내가 별빛고등학교 학생회장이야.": "I'm the student council president of Byeolbit High.",
    "지우야, 이쪽이야!": "Jiwoo, over here!",
    "네, 하나 선배!": "Coming, Hana-sunbae!",
}
SHORT = {"えっ？": "Huh?!", "어?": "Huh?!"}
TERMS = [
    ("星ノ宮学園", "Hoshinomiya Academy", "place"),
    ("アカネ", "Akane", "name"),
    ("ユキ", "Yuki", "name"),
    ("별빛고등학교", "Byeolbit High", "place"),
    ("하나", "Hana", "name"),
    ("지우", "Jiwoo", "name"),
]


def _cjk_font(
    size: int, candidates: list[str] = CJK_FONTS
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def _draw_horizontal(draw: ImageDraw.ImageDraw, text: str, cx: int, cy: int, rx: int) -> None:
    """Korean bubble lettering: centred horizontal lines, wrapped at word boundaries."""
    size = 28
    font = _cjk_font(size, HANGUL_FONTS)
    lines: list[str] = []
    for word in text.split():
        candidate = f"{lines[-1]} {word}" if lines else word
        if lines and draw.textlength(candidate, font=font) <= rx * 1.4:
            lines[-1] = candidate
        else:
            lines.append(word)
    step = size * 1.25
    y = cy - (len(lines) - 1) * step / 2
    for line in lines:
        draw.text((cx, y), line, font=font, fill=(0, 0, 0), anchor="mm")
        y += step


def _draw_vertical(draw: ImageDraw.ImageDraw, text: str, cx: int, cy: int, ry: int) -> None:
    size = 30
    font = _cjk_font(size)
    rows = max(1, int(ry * 1.25 // size))
    cols = math.ceil(len(text) / rows)
    rows = math.ceil(len(text) / cols)
    x0 = cx + (cols - 1) * size / 2
    y0 = cy - (rows - 1) * size / 2
    for i, ch in enumerate(text):
        col, row = divmod(i, rows)
        draw.text((x0 - col * size, y0 + row * size), ch, font=font, fill=(0, 0, 0), anchor="mm")


def make_page(
    index: int, size: tuple[int, int] = (900, 1280), lang: str = "ja"
) -> tuple[Image.Image, list[dict]]:
    width, height = size
    image = Image.new("RGB", size, (255, 255, 255))
    draw = ImageDraw.Draw(image)
    panels = [(40, 40, 860, 520), (40, 560, 440, 1240), (480, 560, 860, 1240)]
    for n, (x1, y1, x2, y2) in enumerate(panels):
        tone = 196 - 14 * n
        draw.rectangle((x1, y1, x2, y2), fill=(tone, tone, tone), outline=(0, 0, 0), width=4)
        for y in range(y1 + 12, y2 - 6, 14):  # screentone dots
            for x in range(x1 + 12 + (y // 14 % 2) * 7, x2 - 6, 14):
                draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(tone - 40,) * 3)
        fx, fy = (x1 + x2) // 2, y2 - 150  # a simple figure, so the panel is not empty
        draw.ellipse((fx - 45, fy - 150, fx + 45, fy - 60), fill=(120, 120, 120), outline=(0, 0, 0))
        draw.polygon(
            [(fx - 80, y2 - 4), (fx - 40, fy - 60), (fx + 40, fy - 60), (fx + 80, y2 - 4)],
            fill=(90, 90, 90),
            outline=(0, 0, 0),
        )
    truth: list[dict] = []
    korean = lang == "ko"
    pages = PAGES_KO if korean else PAGES
    for cx, cy, rx, ry, text in pages[index % len(pages)]:
        if korean:
            cx = width - cx  # mirrored: the conversation reads left to right
        draw.ellipse(
            (cx - rx, cy - ry, cx + rx, cy + ry), fill=(255, 255, 255), outline=(0, 0, 0), width=3
        )
        if korean:
            _draw_horizontal(draw, text, cx, cy, rx)
        else:
            _draw_vertical(draw, text, cx, cy, ry)
        truth.append(
            {"bbox": {"x1": cx - rx, "y1": cy - ry, "x2": cx + rx, "y2": cy + ry}, "text": text}
        )
    return image, truth


def write_sample_chapter(dest: str | Path, pages: int = 2, lang: str = "ja") -> Path:
    """Write demo pages and their ground-truth sidecars. Returns the folder."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for index in range(pages):
        image, truth = make_page(index, lang=lang)
        path = dest / f"{index + 1:03d}.png"
        image.save(path)
        path.with_suffix(".truth.json").write_text(
            json.dumps(truth, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return dest


# ---- scripted LLM stand-ins --------------------------------------------------------------


def _translator(call: FakeCall) -> dict[str, Any]:
    if call.payload.get("mode") == "sfx":  # phase 7: a sound the table does not know
        return {"is_sfx": True, "reading": call.payload.get("text", ""), "sound": "Thud!"}
    lines = call.payload.get("lines", [])
    if call.payload.get("mode") == "revise":
        out = [
            {"id": item["id"], "translation": SHORT.get(item["text"], item["translation"])}
            for item in lines
        ]
        return {"lines": out, "new_terms": []}
    text = "".join(item["text"] for item in lines)
    return {
        "lines": [
            {"id": item["id"], "translation": TRANSLATIONS.get(item["text"], "(untranslated)")}
            for item in lines
        ],
        "new_terms": [
            {"term": term, "translation": target, "type": kind}
            for term, target, kind in TERMS
            if term in text
        ],
    }


def _bmt(call: FakeCall) -> str:
    """B-MT: a plain-text reply, one line (no JSON)."""
    return TRANSLATIONS.get(call.payload.get("text", ""), "(untranslated)")


def _proofreader(call: FakeCall) -> dict[str, Any]:
    out = []
    for item in call.payload.get("lines", []):
        text = item["text"]
        if call.payload.get("mode") == "shorten":
            text = SHORT.get(item["source"], text[: max(4, item["budget"])].rsplit(" ", 1)[0])
        out.append({"id": item["id"], "text": text})
    return {"lines": out}


def _qc(call: FakeCall) -> dict[str, Any]:
    return {"issues": []}


def _has_hangul(text: str) -> bool:
    return any(0xAC00 <= ord(ch) <= 0xD7AF for ch in text)


def _director(call: FakeCall) -> dict[str, Any]:
    if _has_hangul(call.user):
        return {
            "summary": "Jiwoo arrives at Byeolbit High with Hana, who turns out to be the "
            "student council president.",
            "open_threads": ["Why Hana brought Jiwoo to the school"],
            "characters": [
                {
                    "name": "Jiwoo",
                    "source_name": "지우",
                    "speech_style": "casual, energetic; polite (jondaetmal) to Hana",
                    "notes": "new student",
                },
                {
                    "name": "Hana",
                    "source_name": "하나",
                    "speech_style": "confident, brisk, banmal",
                    "notes": "student council president; Jiwoo calls her Hana-sunbae",
                },
            ],
        }
    return {
        "summary": "Yuki arrives at Hoshinomiya Academy with Akane, who turns out to be the "
        "student council president.",
        "open_threads": ["Why Akane brought Yuki to the academy"],
        "characters": [
            {
                "name": "Yuki",
                "source_name": "ユキ",
                "speech_style": "casual, energetic",
                "notes": "new student",
            },
            {
                "name": "Akane",
                "source_name": "アカネ",
                "speech_style": "confident, brisk",
                "notes": "student council president; Yuki calls her Akane-senpai",
            },
        ],
    }


def _ocr(call: FakeCall) -> dict[str, Any]:
    return {"text": ""}


def _judge(call: FakeCall) -> dict[str, Any]:
    """Scripted judge: full marks unless a line is untranslated or very long for a bubble.
    Pairwise, the version with fewer such lines wins, whichever side it is shown on."""

    def faults(text: str) -> int:
        return int("(untranslated)" in text) + int(len(text) > 60)

    if call.payload.get("mode") == "pair":
        a = sum(faults(t) for t in call.payload.get("a", []))
        b = sum(faults(t) for t in call.payload.get("b", []))
        winner = "tie" if a == b else ("A" if a < b else "B")
        return {"winner": winner, "reason": "fewer untranslated or overlong lines"}
    lines = []
    for item in call.payload.get("lines", []):
        text = item["translation"]
        lines.append(
            {
                "id": item["id"],
                "adequacy": 5 - 2 * int("(untranslated)" in text),
                "fluency": 5 - faults(text),
                "comment": "too long for a bubble" if len(text) > 60 else "",
            }
        )
    return {"lines": lines}


def demo_router(log_path: Path | None = None) -> FakeRouter:
    return FakeRouter(
        handlers={
            "translator": _translator,
            "proofreader": _proofreader,
            "qc": _qc,
            "director": _director,
            "ocr": _ocr,
            "judge": _judge,
            "bmt": _bmt,
        },
        log_path=log_path,
    )
