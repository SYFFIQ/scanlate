"""The light editor (phase 6): the fixes a reviewer needs most, with no brushes, mask
painting or free placement.

- Draw a box round a bubble the detector missed: it is read, translated, cleaned and
  typeset like the others.
- Delete a box that is not text: the cleaner puts the art back and the page is typeset
  again.
- Change a line's kind (dialogue, thought, narration, ...): its font and capitals follow.
- Set a line's font size and line breaks by hand (TextBlock.font_size, manual_lines).

Each change is written to the edit log (edit_log.py, where "editor"). Drawing and deleting
a box use the OCR, the translator and the inpainter, so they run as jobs on the server's
queue; kind and lettering only re-typeset one page and run at once.
"""

from __future__ import annotations

from typing import get_args

from PIL import Image

from ..agents import cleaner, director, translator, typesetter
from ..agents.page_reader import is_rtl, read_block
from ..deps import Deps, build_deps
from ..edit_log import Change, log_changes
from ..reader.checks import check_read
from ..reader.group import rows_order
from ..schema import BBox, PageScript, TextBlock, TextKind
from ..workspace import Workspace
from .jobs import Job, JobContext, JobManager, JobState
from .runs import AppSettings, chapter_config

KINDS: tuple[str, ...] = get_args(TextKind)
BUBBLE_KINDS = ("dialogue", "thought", "narration")  # drawn inside a balloon or a box
MIN_BOX = 8  # px: a smaller box is a slip of the mouse
MAX_FONT = 200


def describe_box(box: BBox) -> str:
    return f"box {box.x1},{box.y1},{box.x2},{box.y2}"


def new_block_id(page: PageScript) -> str:
    used = {b.id for b in page.blocks}
    number = len(page.blocks) + 1
    while f"b{number:02d}" in used:
        number += 1
    return f"b{number:02d}"


def panel_of(page: PageScript, box: BBox) -> int | None:
    cx, cy = (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2
    for index, panel in enumerate(page.panels):
        if panel.x1 <= cx <= panel.x2 and panel.y1 <= cy <= panel.y2:
            return index
    return None


def comes_before(page: PageScript, new: BBox, other: BBox, rtl: bool) -> bool:
    """Does the new box come before `other` in reading order? Panels first (in the order
    the reader found them), then rows within the page or panel."""
    mine, theirs = panel_of(page, new), panel_of(page, other)
    if mine is not None and theirs is not None and mine != theirs:
        return mine < theirs
    return rows_order([new, other], rtl)[0] == 0


def insert_in_order(page: PageScript, block: TextBlock, rtl: bool) -> None:
    """Put a new block in the page's reading order and number every block again."""
    ordered = page.ordered()
    at = next(
        (i for i, b in enumerate(ordered) if comes_before(page, block.bbox, b.bbox, rtl)),
        len(ordered),
    )
    ordered.insert(at, block)
    for order, b in enumerate(ordered):
        b.order = order
    page.blocks = ordered


def check_box(page: PageScript, box: BBox) -> BBox:
    box = box.clip(page.width, page.height) if page.width else box
    if box.w < MIN_BOX or box.h < MIN_BOX:
        raise ValueError("The box is too small: click two opposite corners of the bubble.")
    return box


def add_box(deps: Deps, page_id: str, box: BBox, kind: str = "dialogue") -> TextBlock:
    """A box a person drew round a bubble the detector missed: read it, translate it, clean
    it and typeset the page. Returns the new line."""
    if kind not in KINDS:
        raise ValueError(f"Unknown kind: {kind}")
    cfg = deps.cfg
    page = deps.ws.load(page_id)
    box = check_box(page, box)
    lang = page.source_lang
    raw_path = deps.ws.root / page.images["raw"]
    image = Image.open(raw_path).convert("RGB")
    block = TextBlock(
        id=new_block_id(page),
        bbox=box,
        regions=[box],
        bubble=box if kind in BUBBLE_KINDS else None,
        det_class="text_bubble" if kind in BUBBLE_KINDS else "text_free",
        kind=kind,  # type: ignore[arg-type]
        panel=panel_of(page, box),
    )
    block.source_text, block.ocr_conf = read_block(deps.ocr, image, block, raw_path, lang)
    block.ocr_engine = cfg.vision.ocr
    block.read_flags = check_read(block.source_text, [box], lang, engine=cfg.vision.ocr)
    if "ocr_empty" in block.read_flags:
        block.read_flags.append("needs_human")  # the person types it in Review
    block.read_log = [
        "person: drew the box",
        f"{cfg.vision.ocr}: {', '.join(block.read_flags) or 'ok'}",
    ]
    insert_in_order(page, block, is_rtl(cfg.vision, lang))
    deps.ws.save(page)
    deps.release_vision()
    text = translator.retranslate_line(deps, page, block.id)
    deps.release_llms()
    block.draft = block.translation = text
    deps.ws.save(page)
    page = cleaner.clean_page(deps, page)
    deps.release_vision()
    typesetter.typeset_page(deps, page)
    log_changes(deps.ws, [Change(page_id, block.id, "", describe_box(box), "box")], "editor")
    if text:
        director.record_edits(deps, [(page_id, block.id)])  # a closed chapter's memory
    return block


def delete_box(deps: Deps, page_id: str, block_id: str) -> None:
    """Remove a box that is not text. Cleaning again from the raw page puts the art back
    where the cleaner had erased it; its tickets are closed."""
    page = deps.ws.load(page_id)
    block = page.block(block_id)
    if block is None:
        raise ValueError(f"No line {block_id} on {page_id}.")
    page.blocks = [b for b in page.ordered() if b.id != block_id]
    for order, b in enumerate(page.blocks):
        b.order = order
    for ticket in page.tickets:
        if ticket.block_id == block_id and ticket.status in ("open", "escalated"):
            ticket.status = "resolved"
    deps.ws.save(page)
    page = cleaner.clean_page(deps, page)
    deps.release_vision()
    typesetter.typeset_page(deps, page)
    old = f"{describe_box(block.bbox)}: {block.translation or block.source_text}"
    log_changes(deps.ws, [Change(page_id, block_id, old, "", "box")], "editor")


def set_kind(deps: Deps, page_id: str, block_id: str, kind: str) -> bool:
    """Change a line's kind and typeset its page again. Returns False if nothing changed."""
    if kind not in KINDS:
        raise ValueError(f"Unknown kind: {kind}")
    page = deps.ws.load(page_id)
    block = page.block(block_id)
    if block is None:
        raise ValueError(f"No line {block_id} on {page_id}.")
    if block.kind == kind:
        return False
    log_changes(deps.ws, [Change(page_id, block_id, block.kind, kind, "kind")], "editor")
    block.kind = kind  # type: ignore[assignment]
    typesetter.typeset_page(deps, page)
    return True


def describe_lettering(block: TextBlock) -> str:
    parts = []
    if block.font_size:
        parts.append(f"size {block.font_size}")
    if block.manual_lines:
        parts.append("lines " + " / ".join(block.manual_lines))
    return "; ".join(parts) or "automatic"


def set_lettering(
    deps: Deps, page_id: str, block_id: str, font_size: int | None, breaks: str
) -> TextBlock:
    """A person's font size (None or 0: the largest that fits) and line breaks (the
    translation with a new line where each break goes; empty: wrap as usual). The breaks
    must keep the translation's words, so they never change what the line says."""
    page = deps.ws.load(page_id)
    block = page.block(block_id)
    if block is None:
        raise ValueError(f"No line {block_id} on {page_id}.")
    size = int(font_size or 0)
    if size and not 6 <= size <= MAX_FONT:
        raise ValueError(f"Font size must be between 6 and {MAX_FONT} px.")
    lines = [line.strip() for line in breaks.splitlines() if line.strip()]
    if len(lines) > 1 or (lines and lines[0] != " ".join(block.translation.split())):
        if " ".join(lines).split() != block.translation.split():
            raise ValueError(
                "The line breaks must keep the translation's words. Change the words in the "
                "translation first, then set the breaks."
            )
    else:
        lines = []  # one line, or none: wrap as usual
    before = describe_lettering(block)
    block.font_size, block.manual_lines = size or None, lines
    after = describe_lettering(block)
    if before != after:
        log_changes(deps.ws, [Change(page_id, block_id, before, after, "lettering")], "editor")
    typesetter.typeset_page(deps, page)
    return block


# ---- from the page ---------------------------------------------------------------------


def _refuse_if_busy(manager: JobManager, series: str, chapter: str) -> None:
    job = manager.busy_with(series, chapter)
    if job is not None:
        raise ValueError(f"Wait for “{job.title}” to finish before editing this chapter.")


def queue_add_box(
    manager: JobManager,
    settings: AppSettings,
    series: str,
    chapter: str,
    page_id: str,
    box: BBox,
    kind: str = "dialogue",
) -> Job:
    _refuse_if_busy(manager, series, chapter)
    cfg = chapter_config(settings, series, chapter)
    ws = Workspace(cfg.work_dir, series, chapter)
    check_box(ws.load(page_id), box)

    def work(ctx: JobContext) -> TextBlock:
        deps = build_deps(cfg, series, chapter)
        try:
            return add_box(deps, page_id, box, kind)
        finally:
            deps.close()

    def finish(block: TextBlock) -> tuple[JobState, str]:
        read = block.source_text or "nothing (type it in Review)"
        return (
            "done",
            f"Added {block.id} on {page_id}: read {read}; translated “{block.translation}”.",
        )

    return manager.submit(
        f"Add a box on {page_id}", work, kind="edit", ws=ws, finish=finish, tracked=False
    )


def queue_delete_box(
    manager: JobManager,
    settings: AppSettings,
    series: str,
    chapter: str,
    page_id: str,
    block_id: str,
) -> Job:
    _refuse_if_busy(manager, series, chapter)
    cfg = chapter_config(settings, series, chapter)
    ws = Workspace(cfg.work_dir, series, chapter)

    def work(ctx: JobContext) -> None:
        deps = build_deps(cfg, series, chapter)
        try:
            delete_box(deps, page_id, block_id)
        finally:
            deps.close()

    return manager.submit(
        f"Delete {block_id} on {page_id}",
        work,
        kind="edit",
        ws=ws,
        finish=lambda _: ("done", f"Deleted {block_id} on {page_id}; the art is back."),
        tracked=False,
    )


def change_kind(
    manager: JobManager,
    settings: AppSettings,
    series: str,
    chapter: str,
    page_id: str,
    block_id: str,
    kind: str,
) -> str:
    _refuse_if_busy(manager, series, chapter)
    deps = build_deps(chapter_config(settings, series, chapter), series, chapter)
    try:
        changed = set_kind(deps, page_id, block_id, kind)
    finally:
        deps.close()
    return f"{block_id} is now {kind}; page typeset again." if changed else "No change."


def change_lettering(
    manager: JobManager,
    settings: AppSettings,
    series: str,
    chapter: str,
    page_id: str,
    block_id: str,
    font_size: float | None,
    breaks: str,
) -> str:
    _refuse_if_busy(manager, series, chapter)
    deps = build_deps(chapter_config(settings, series, chapter), series, chapter)
    try:
        block = set_lettering(deps, page_id, block_id, int(font_size or 0) or None, breaks)
    finally:
        deps.close()
    render = block.render
    fits = "" if render is None else (" It overflows the bubble." if render.overflow else "")
    return f"{block_id}: {describe_lettering(block)}.{fits}"
