"""Shared state: one page script per page.

Every agent reads and writes this one JSON document, the way a scanlation group
passes a single script and a single set of page files between roles.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

TextKind = Literal["dialogue", "thought", "narration", "sfx", "sign", "free_text"]
DetClass = Literal["bubble", "text_bubble", "text_free"]
TicketCategory = Literal[
    "source_text",  # the OCR read is missing or doubtful: a person checks the bubble
    "accuracy",
    "omission",
    "terminology",
    "fluency",
    "style",
    "untranslated",
    "overflow",
    "leftover_text",
    "qc_unchecked",  # the LLM reviewer's reply was unusable: a person reads the page (D33)
    "sfx_label",  # an SFX subtitle is missing, not English or has no room (phase 7)
    "layout_drift",  # general image mode: rendered block drifted from source or overlaps another
]
Severity = Literal["minor", "major", "critical"]
Route = Literal["translator", "proofreader", "cleaner", "human"]
TicketSource = Literal[
    "llm",
    "leftover_check",
    "overflow_check",
    "glossary_check",
    "text_check",
    "sfx_check",
    "layout_check",
]
TicketStatus = Literal["open", "addressed", "escalated", "resolved"]

SEVERITY_RANK: dict[str, int] = {"minor": 0, "major": 1, "critical": 2}


class BBox(BaseModel):
    """Axis-aligned box in pixel coordinates, x2/y2 exclusive."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def w(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def h(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.w * self.h

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)

    def pad(self, px: int, width: int | None = None, height: int | None = None) -> BBox:
        box = BBox(x1=self.x1 - px, y1=self.y1 - px, x2=self.x2 + px, y2=self.y2 + px)
        if width is not None and height is not None:
            return box.clip(width, height)
        return box

    def clip(self, width: int, height: int) -> BBox:
        return BBox(
            x1=min(max(self.x1, 0), width),
            y1=min(max(self.y1, 0), height),
            x2=min(max(self.x2, 0), width),
            y2=min(max(self.y2, 0), height),
        )

    def shrink(self, ratio: float) -> BBox:
        """Keep `ratio` of the width and height, centred."""
        dx = int(round(self.w * (1 - ratio) / 2))
        dy = int(round(self.h * (1 - ratio) / 2))
        return BBox(x1=self.x1 + dx, y1=self.y1 + dy, x2=self.x2 - dx, y2=self.y2 - dy)

    def intersection(self, other: BBox) -> int:
        w = min(self.x2, other.x2) - max(self.x1, other.x1)
        h = min(self.y2, other.y2) - max(self.y1, other.y1)
        return max(0, w) * max(0, h)

    def iou(self, other: BBox) -> float:
        inter = self.intersection(other)
        union = self.area + other.area - inter
        return inter / union if union else 0.0

    def contains_point(self, x: float, y: float) -> bool:
        return self.x1 <= x < self.x2 and self.y1 <= y < self.y2


class Detection(BaseModel):
    label: DetClass
    bbox: BBox
    score: float = 1.0
    source: str = ""  # the detector that found it, when it was not the primary one


class RenderInfo(BaseModel):
    """What the typesetter did with a block. QC reads this for the overflow check."""

    font: str
    size: int
    lines: list[str]
    box: BBox
    overflow: bool = False
    at_min_size: bool = False
    char_budget: int = 0
    outline: Literal["mask", "ellipse", "box"] = "ellipse"  # what the text was fitted to


class SfxLabel(BaseModel):
    """An SFX subtitle (phase 7, `sfx.mode: subtitle`): a small English sound word lettered
    beside a sound effect that stays in the art."""

    reading: str = ""  # the sound effect in kana, as read
    text: str = ""  # the English sound word, e.g. RUMBLE; empty: none was found
    source: Literal["table", "model", "person"] = "model"
    box: BBox | None = None  # where it was lettered; None: no free space beside the SFX
    size: int = 0  # font size in px


# Why the page reader does not trust a block's text (see `reader/checks.py`).
ReadFlag = Literal[
    "ocr_empty",  # the OCR returned nothing (D3)
    "no_source_script",  # no character of the source language
    "repeated_char",  # one character over and over ("ーーーーーー")
    "length_mismatch",  # far fewer or far more characters than the region can hold
    "needs_human",  # still bad after every engine: a person must type the line
]


class TextBlock(BaseModel):
    id: str  # page-local, e.g. "b01"
    order: int = 0
    bbox: BBox
    # The text regions merged into this block, in reading order (D1: two columns of one
    # bubble are one line). Empty means the block is the single region `bbox`.
    regions: list[BBox] = Field(default_factory=list)
    bubble: BBox | None = None
    det_class: DetClass = "text_bubble"
    det_score: float = 1.0
    kind: TextKind = "dialogue"
    source_text: str = ""
    ocr_conf: float | None = None
    ocr_engine: str = ""  # the engine whose read was kept: manga_ocr, paddle, vlm, ...
    # Problems with the read that was kept (empty: trusted), plus needs_human when no
    # engine read anything. read_log has one entry per engine tried, e.g.
    # ["manga_ocr: ocr_empty", "vlm: ok"], so the report can count each fallback.
    read_flags: list[ReadFlag] = Field(default_factory=list)
    read_log: list[str] = Field(default_factory=list)
    speaker: str | None = None
    panel: int | None = None  # index into PageScript.panels (reading order)
    draft: str = ""  # translator's first version, kept for the ablation analysis
    translation: str = ""  # current text that the typesetter renders
    note: str = ""  # the translator's remark on the read (unreadable OCR noise, ...)
    # A translator's note for the reader (a pun, a cultural reference, what an honorific
    # says): printed on the export's "TL notes" page, never in the bubble.
    tl_note: str = ""
    skip: bool = False  # left in the art (e.g. SFX): read and translated, not cleaned/typeset
    flat_background: bool | None = None
    mask_full: bool = False  # cleaner fix: mask the whole padded box
    mask_grow: int = 0  # cleaner fix: extra mask dilation in px
    char_budget: int = 0
    # Lettering a person chose in the app's editor (phase 6). font_size: this size instead
    # of the largest that fits. manual_lines: the line breaks, kept only while they still
    # spell the translation (a changed translation is wrapped as usual again).
    font_size: int | None = None
    manual_lines: list[str] = Field(default_factory=list)
    # General image mode style matching: ink RGB, alignment and rotation angle (degrees).
    text_color: tuple[int, int, int] | None = None
    text_align: Literal["center", "left", "right"] = "center"
    rotation: float = 0.0
    render: RenderInfo | None = None
    sfx: SfxLabel | None = None  # an SFX subtitle (phase 7); None: not a subtitled SFX


class Ticket(BaseModel):
    id: str
    page_id: str
    block_id: str | None = None
    category: TicketCategory
    severity: Severity = "major"
    message: str
    suggestion: str | None = None
    route: Route = "translator"
    source: TicketSource = "llm"
    round: int = 0
    status: TicketStatus = "open"
    text: str = ""  # the translation the ticket was raised against
    tries: int = 0  # fix rounds that have worked on this ticket


class PageScript(BaseModel):
    page_id: str
    series: str
    chapter: str
    index: int
    mode: str = "manga"  # the mode profile the page was read in (modes.py)
    source_lang: str = "ja"
    target_lang: str = "en"
    width: int = 0
    height: int = 0
    images: dict[str, str] = Field(default_factory=dict)  # raw/mask/clean/typeset -> relative path
    panels: list[BBox] = Field(default_factory=list)  # in reading order
    blocks: list[TextBlock] = Field(default_factory=list)
    tickets: list[Ticket] = Field(default_factory=list)
    status: Literal["new", "read", "cleaned", "translated", "typeset", "qc", "done"] = "new"

    def block(self, block_id: str) -> TextBlock | None:
        return next((b for b in self.blocks if b.id == block_id), None)

    def unread(self) -> list[TextBlock]:
        """Typeset blocks whose source text no engine could read (D3): kept so the bubble
        is not lost, routed to a person instead of the translator."""
        return [b for b in self.ordered() if not b.skip and not b.source_text.strip()]

    def ordered(self) -> list[TextBlock]:
        return sorted(self.blocks, key=lambda b: b.order)

    def source_text(self) -> str:
        """Source text of the lines that get typeset. Text left in the art (skipped free
        text, margin text, SFX) is often OCR noise, so it stays out of glossary and memory
        lookups."""
        return "\n".join(b.source_text for b in self.ordered() if b.source_text and not b.skip)

    def open_tickets(self, min_severity: Severity = "minor") -> list[Ticket]:
        rank = SEVERITY_RANK[min_severity]
        return [t for t in self.tickets if t.status == "open" and SEVERITY_RANK[t.severity] >= rank]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> PageScript:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


# ---- structured outputs the LLM agents must return ---------------------------------------


class TLLine(BaseModel):
    id: str
    translation: str
    speaker: str | None = None
    note: str | None = None
    tl_note: str | None = None  # for the reader (TextBlock.tl_note)


class SfxOut(BaseModel):
    """The vision LLM's reading of one SFX crop (phase 7)."""

    is_sfx: bool = True  # False: a sign or other text, not a sound
    reading: str = ""  # in kana
    sound: str = ""  # an English sound word, in capitals


class NewTerm(BaseModel):
    term: str
    translation: str
    type: str = "term"
    note: str = ""


class TranslationOut(BaseModel):
    lines: list[TLLine] = Field(default_factory=list)
    new_terms: list[NewTerm] = Field(default_factory=list)


class ProofLine(BaseModel):
    id: str
    text: str


class ProofOut(BaseModel):
    lines: list[ProofLine] = Field(default_factory=list)


class QCIssue(BaseModel):
    block_id: str | None = None
    category: Literal["accuracy", "omission", "terminology", "fluency", "style"] = "accuracy"
    severity: Severity = "major"
    message: str = ""
    suggestion: str | None = None


class QCOut(BaseModel):
    issues: list[QCIssue] = Field(default_factory=list)


class CharacterUpdate(BaseModel):
    name: str
    source_name: str = ""
    speech_style: str = ""
    notes: str = ""


class SummaryOut(BaseModel):
    summary: str = ""
    open_threads: list[str] = Field(default_factory=list)
    characters: list[CharacterUpdate] = Field(default_factory=list)


class OcrOut(BaseModel):
    text: str = ""


class GroundingBox(BaseModel):
    """One text region in Qwen3.5 / Qwen3-VL 0..1000 normalized [x1, y1, x2, y2] format."""

    bbox_2d: list[int] = Field(default_factory=list)
    label: str = "text"


class GroundingOut(BaseModel):
    regions: list[GroundingBox] = Field(default_factory=list)


class JudgeLine(BaseModel):
    id: str
    adequacy: int = 3  # 1 (meaning lost) to 5 (all meaning kept)
    fluency: int = 3  # 1 (unreadable) to 5 (natural, native)
    comment: str = ""

    @field_validator("adequacy", "fluency", mode="before")
    @classmethod
    def _clamp(cls, value: object) -> int:
        try:
            number = round(float(value))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 3
        return min(5, max(1, number))


class JudgeOut(BaseModel):
    lines: list[JudgeLine] = Field(default_factory=list)


class PairOut(BaseModel):
    winner: Literal["A", "B", "tie"] = "tie"
    reason: str = ""
