"""The Review tab in the browser (phase 6), as plain functions.

The page shows one view of a page (typeset, raw, clean, mask, or the raw next to the
typeset page) with a numbered box round each line; clicking a box picks the line. A
person edits the translation or the source text, asks for a new translation of one line,
reads the tickets, then approves the paused run or applies the edits to a finished one.
The edits wait in the browser (`Edits`) until Approve or Apply, as in the desktop app.

"Risky lines only" steps through the lines with tickets, OCR doubts or notes, in reading
order (services.risky_lines).
"""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image, ImageDraw

from ..agents.typesetter import BUNDLED_FONT, load_font
from ..gui import services
from ..gui.services import STAGE_INFO, ChapterView
from ..schema import PageScript, TextBlock
from .jobs import JobManager, JobState
from .runs import AppSettings, chapter_config

VIEWS = {
    "Typeset": "typeset",
    "Raw": "raw",
    "Clean": "clean",
    "Mask": "mask",
    "Raw next to typeset": "compare",
}
COMPARE_GAP = 24
CANVAS = (40, 40, 46)
COLORS = {
    "line": (37, 99, 235),
    "selected": (234, 88, 12),
    "overflow": (220, 38, 38),
    "doubt": (202, 138, 4),
    "art": (120, 120, 130),
    "panel": (22, 163, 74),
    "corner": (234, 88, 12),
}
LINE_HEADERS = ["#", "Line", "Source", "Translation", "Read", "Fit"]
TICKET_HEADERS = ["Page", "Line", "Round", "Severity", "Category", "Status", "Message"]
LOG_HEADERS = ["Time", "Line", "What", "Old", "New", "Where"]

Edits = dict[str, str]  # "p001/b02" -> new translation, held in the browser until applied


def key(page_id: str, block_id: str) -> str:
    return f"{page_id}/{block_id}"


def edits_by_page(edits: Edits) -> dict[str, dict[str, str]]:
    """The edits as graph.resume_chapter and apply_edits take them."""
    out: dict[str, dict[str, str]] = {}
    for where, text in edits.items():
        page_id, _, block_id = where.partition("/")
        out.setdefault(page_id, {})[block_id] = text
    return out


def set_edit(
    pages: list[PageScript], edits: Edits, page_id: str, block_id: str, text: str
) -> Edits:
    """The edits with this line's new text; typing the old text back drops the edit."""
    page = next((p for p in pages if p.page_id == page_id), None)
    block = page.block(block_id) if page else None
    if block is None:
        return edits
    out = dict(edits)
    if text == block.translation:
        out.pop(key(page_id, block_id), None)
    else:
        out[key(page_id, block_id)] = text
    return out


def shown_text(edits: Edits, page: PageScript, block: TextBlock) -> str:
    return edits.get(key(page.page_id, block.id), block.translation)


def fit_text(block: TextBlock) -> str:
    if block.skip:
        return f"in art, SFX label {block.sfx.text}" if block.sfx and block.sfx.box else "in art"
    if block.render is None:
        return ""
    return "overflow" if block.render.overflow else "ok"


def line_rows(page: PageScript | None, edits: Edits) -> list[list[str]]:
    if page is None:
        return []
    rows = []
    for number, block in enumerate(page.ordered(), start=1):
        edited = key(page.page_id, block.id) in edits
        rows.append(
            [
                str(number),
                block.id,
                block.source_text,
                shown_text(edits, page, block),
                services.read_status(block),
                "edited" if edited else fit_text(block),
            ]
        )
    return rows


def ticket_rows(pages: list[PageScript], page_id: str | None = None) -> list[list[str]]:
    """Open tickets first, then escalated, addressed and resolved."""
    order = {"open": 0, "escalated": 1, "addressed": 2, "resolved": 3}
    tickets = [t for p in pages for t in p.tickets if page_id is None or p.page_id == page_id]
    tickets.sort(key=lambda t: (order.get(t.status, 9), t.page_id, t.round))
    return [
        [t.page_id, t.block_id or "", str(t.round), t.severity, t.category, t.status, t.message]
        for t in tickets
    ]


@dataclass
class Banner:
    title: str
    text: str
    apply_label: str
    can_apply: bool


def banner(view: ChapterView | None, edits: Edits, busy: str = "") -> Banner:
    """What the chapter is waiting for and what the Apply button does."""
    count = len(edits)
    if view is None or not view.pages:
        return Banner("No chapter open", "Pick a chapter in the Library.", "Apply edits", False)
    if busy:
        return Banner("A job is working on this chapter", busy, "Apply edits", False)
    if view.waiting_for_review:
        tickets = sum(len(p.open_tickets()) for p in view.pages)
        text = (f"{tickets} open ticket(s)." if tickets else "QC has no open tickets.") + (
            " Edit any line that needs it, then approve to close the chapter."
        )
        label = f"Apply {count} edit(s) and close chapter" if count else "Approve and close chapter"
        return Banner("Waiting for your review", text, label, True)
    if view.pending:
        stage = STAGE_INFO[view.pending][0]
        return Banner(
            "Run not finished",
            f"This chapter stopped before “{stage}”. Continue it on the Run tab before editing.",
            "Apply edits",
            False,
        )
    lines = sum(len(p.blocks) for p in view.pages)
    text = f"{len(view.pages)} page(s), {lines} line(s)."
    if count:
        text = (
            f"{count} edit(s) not applied yet. Applying re-typesets those pages; a closed "
            "chapter's lines in series memory are updated too."
        )
    label = f"Apply {count} edit(s) and re-typeset" if count else "Apply edits"
    # Clickable with no edit counted yet: a pasted edit is taken from the box on Apply.
    return Banner(f"{view.series}, chapter {view.chapter}", text, label, True)


# ---- the page picture ---------------------------------------------------------------------


def _picture(view: ChapterView, page: PageScript, kind: str) -> Image.Image | None:
    path = services.image_path(view.ws, page, kind)
    if path is None:
        return None
    with Image.open(path) as image:
        return image.convert("RGB")


def compose(view: ChapterView, page: PageScript, kind: str) -> tuple[Image.Image | None, list[int]]:
    """The image to show and the x offsets at which the page (and its boxes) appear."""
    if kind != "compare":
        return _picture(view, page, kind), [0]
    left, right = _picture(view, page, "raw"), _picture(view, page, "typeset")
    if left is None or right is None:
        return (left if left is not None else right), [0]
    canvas = Image.new(
        "RGB", (left.width + COMPARE_GAP + right.width, max(left.height, right.height)), CANVAS
    )
    canvas.paste(left, (0, 0))
    canvas.paste(right, (left.width + COMPARE_GAP, 0))
    return canvas, [0, left.width + COMPARE_GAP]


def box_color(block: TextBlock, selected: bool) -> tuple[int, int, int]:
    if selected:
        return COLORS["selected"]
    if block.render is not None and block.render.overflow:
        return COLORS["overflow"]
    if services.read_status(block) in ("unread", "check"):
        return COLORS["doubt"]
    return COLORS["art"] if block.skip else COLORS["line"]


def draw_page(
    view: ChapterView,
    page: PageScript,
    kind: str,
    selected: str | None = None,
    boxes: bool = True,
    panels: bool = False,
    corner: tuple[int, int] | None = None,
) -> Image.Image | None:
    """The page as the Review tab shows it: numbered line boxes (the picked one in orange),
    panel outlines, and the first corner of a box being drawn."""
    image, offsets = compose(view, page, kind)
    if image is None:
        return None
    draw = ImageDraw.Draw(image)
    width = max(2, image.width // 400)
    size = max(14, round(page.width * 0.022)) if page.width else 16
    font = load_font(str(BUNDLED_FONT) if BUNDLED_FONT.exists() else "", size)
    for dx in offsets:
        if panels:
            for number, panel in enumerate(page.panels, start=1):
                rect = (panel.x1 + dx, panel.y1, panel.x2 + dx, panel.y2)
                draw.rectangle(rect, outline=COLORS["panel"], width=width)
                draw.text((rect[0] + 4, rect[1] + 2), f"P{number}", font=font, fill=COLORS["panel"])
        if boxes:
            for number, block in enumerate(page.ordered(), start=1):
                b = block.bubble or block.bbox  # round the lettering, not on top of it
                color = box_color(block, block.id == selected)
                line = width * 2 if block.id == selected else width
                draw.rectangle((b.x1 + dx, b.y1, b.x2 + dx, b.y2), outline=color, width=line)
                label = str(number)
                left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
                tag = (b.x1 + dx, max(0, b.y1 - (bottom - top) - 6))
                draw.rectangle(
                    (tag[0], tag[1], tag[0] + right - left + 8, tag[1] + bottom - top + 6),
                    fill=color,
                )
                draw.text(
                    (tag[0] + 4 - left, tag[1] + 3 - top), label, font=font, fill=(255, 255, 255)
                )
        if corner is not None:
            x, y = corner[0] + dx, corner[1]
            r = max(6, width * 4)
            draw.ellipse((x - r, y - r, x + r, y + r), outline=COLORS["corner"], width=width * 2)
    return image


def page_point(page: PageScript, kind: str, x: float, y: float) -> tuple[int, int]:
    """A click on the shown image, in the page's own pixels (the compare view shows the
    page twice)."""
    if kind == "compare" and page.width and x >= page.width + COMPARE_GAP:
        x -= page.width + COMPARE_GAP
    return int(x), int(y)


def block_at(page: PageScript, x: int, y: int) -> str | None:
    """The line whose box holds the point; the smallest one when boxes overlap."""
    hits = [
        b
        for b in page.blocks
        if (box := b.bubble or b.bbox).x1 <= x < box.x2 and box.y1 <= y < box.y2
    ]
    if not hits:
        return None
    return min(hits, key=lambda b: (b.bubble or b.bbox).area).id


# ---- the line editor ----------------------------------------------------------------------


@dataclass
class LineDetail:
    block_id: str
    source: str
    translation: str
    kind: str
    font_size: int | None
    breaks: str  # the person's line breaks, one line per row ("" when wrapped as usual)
    about: str  # read status, flags, speaker, fit, notes
    history: list[list[str]]


def line_detail(
    view: ChapterView, page: PageScript, block_id: str | None, edits: Edits
) -> LineDetail | None:
    block = page.block(block_id) if block_id else None
    if block is None:
        return None
    facts = []
    status = services.read_status(block)
    if status:
        facts.append(f"Read: {status}")
    if block.read_flags:
        facts.append(
            "OCR: " + ", ".join(services.READ_FLAG_TEXT.get(f, f) for f in block.read_flags)
        )
    if block.speaker:
        facts.append(f"Speaker: {block.speaker}")
    if block.render is not None:
        fit = "overflows the bubble" if block.render.overflow else "fits"
        facts.append(f"Lettering: {block.render.size} px, {fit}")
    if block.skip:
        facts.append("Left in the art: read and translated, not typeset")
    if block.sfx is not None:
        where = "lettered beside it" if block.sfx.box else "not lettered"
        facts.append(f"SFX label: {block.sfx.text or '(none)'} ({block.sfx.source}, {where})")
    if block.note:
        facts.append(f"Translator's remark: {block.note}")
    if block.tl_note:
        facts.append(f"TL note: {block.tl_note}")
    history = [list(row) for row in services.edit_history(view.ws, page.page_id, block.id)]
    return LineDetail(
        block_id=block.id,
        source=block.source_text,
        translation=shown_text(edits, page, block),
        kind=block.kind,
        font_size=block.font_size,
        breaks="\n".join(block.manual_lines),
        about="  ·  ".join(facts),
        history=history,
    )


# ---- risky lines ----------------------------------------------------------------------------


def step_risky(
    view: ChapterView, page_id: str, block_id: str | None, step: int
) -> tuple[str, str | None] | None:
    """The next or previous risky line from the line shown: (page id, line id)."""
    lines = services.risky_lines(view.pages, view.cfg.pipeline.fix_severity)
    here = services.line_position(view.pages, page_id, block_id) if page_id else None
    found = services.step_risky(lines, here, step)
    return (found.page_id, found.block_id) if found else None


def risky_rows(view: ChapterView) -> tuple[str, list[list[str]]]:
    lines = services.risky_lines(view.pages, view.cfg.pipeline.fix_severity)
    rows = [[line.page_id, line.block_id or "(page)", "; ".join(line.reasons)] for line in lines]
    return services.risky_summary(lines), rows


# ---- jobs --------------------------------------------------------------------------------


def retranslate(
    manager: JobManager,
    settings: AppSettings,
    series: str,
    chapter: str,
    page_id: str,
    block_id: str,
    source: str,
    timeout: float = 600.0,
) -> str:
    """Store a corrected source text, ask the translator for the line again and return the
    new translation (the page holds it as an edit). Runs as a job, so it waits for the GPU
    like everything else; refused while another job runs, since the reviewer is waiting."""
    current = manager.current()
    if current is not None or manager.queued():
        title = current.title if current else manager.queued()[0].title
        raise ValueError(f"The GPU is busy with “{title}”. Try again when it has finished.")
    cfg = chapter_config(settings, series, chapter)

    def work(ctx: object) -> str:
        return services.retranslate_line(cfg, series, chapter, page_id, block_id, source)

    def finish(text: object) -> tuple[JobState, str]:
        return "done", f"New translation of {block_id}: {text}"

    job = manager.submit(
        f"Re-translate {page_id}/{block_id}", work, kind="edit", finish=finish, tracked=False
    )
    manager.wait(job.id, timeout)
    if job.state == "failed":
        raise RuntimeError(job.message)
    return str(job.result or "")


EDIT_LOG_HEADERS = LOG_HEADERS


def edit_log_rows(view: ChapterView) -> list[list[str]]:
    return [list(row) for row in services.edit_log_rows(view.ws)]
