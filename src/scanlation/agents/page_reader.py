"""Page reader: the team's shared read of a page.

Detects bubbles and text, groups the text regions of each bubble into one block (D1),
sorts the blocks into reading order and runs OCR with checks. The result is the page script
every other agent works from. The steps and their fallbacks are described in
`reader/__init__.py`; the OCR fallback runs later, in the reread stage (`reader/fallback.py`).

Reading order: panels first (found by XY-cut on the gutters, see `vision/panels.py`, or by
Magi v2), then a row-band heuristic inside each panel, right to left for Japanese. With
`vision.reading_order: rows` the row heuristic runs over the whole page. Speaker links come
from Magi v2 when `vision.speakers: magi`; otherwise the translator resolves who is speaking
from the page image.

A bubble whose OCR comes back empty is kept (D3): it is flagged, never sent to the
translator, and QC raises a ticket for a person.

Clean-up found on the first real chapter (Test 3): margin text along the page edge and
sound effects drawn inside a white shape are marked as text left in the art, and OCR's
spelling of a vertical ellipsis ("：", "．．．") is repaired before anyone reads the line.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..config import VisionConfig
from ..deps import Deps
from ..reader.checks import check_read
from ..reader.group import bubble_for, group_regions, merge_group, rows_order
from ..schema import BBox, Detection, PageScript, ReadFlag, TextBlock
from ..textrules import is_margin_text, normalize_source
from ..vision.base import Ocr
from ..vision.ocr import NO_SPACE_LANGS
from ..vision.panels import XYCutPanels, background_level, panel_reading_order

RTL_LANGS = {"ja", "zh"}

__all__ = ["bubble_for", "build_blocks", "read_page", "reading_order", "run"]

reading_order = rows_order  # rows top to bottom, then along the row


def is_rtl(vision: VisionConfig, lang: str) -> bool:
    """Right to left: as the mode says (`vision.reading_direction`), else from the source
    language (Japanese and Chinese)."""
    if vision.reading_direction != "auto":
        return vision.reading_direction == "rtl"
    return lang in RTL_LANGS


def dedupe(dets: list[Detection], iou_threshold: float = 0.5) -> list[Detection]:
    kept: list[Detection] = []
    for det in sorted(dets, key=lambda d: -d.score):
        if all(det.bbox.iou(k.bbox) < iou_threshold for k in kept):
            kept.append(det)
    return kept


def build_blocks(
    dets: list[Detection], rtl: bool, free_text: str, panels: list[BBox] | None = None
) -> list[TextBlock]:
    """Blocks in reading order, one per bubble: text regions that share a bubble are merged
    (D1). With panels (in their reading order), blocks are read panel by panel; without, by
    rows over the whole page."""
    bubbles = dedupe([d for d in dets if d.label == "bubble"])
    regions = dedupe([d for d in dets if d.label != "bubble"])
    merged = [merge_group(regions, g) for g in group_regions(regions, bubbles, rtl)]
    texts = [det for det, _ in merged]
    anchors = [bubble_for(t.bbox, bubbles) or t.bbox for t in texts]
    order, panel_of = panel_reading_order(anchors, panels or [], rtl, reading_order)
    blocks: list[TextBlock] = []
    for position, index in enumerate(order):
        det, parts = merged[index]
        bubble = bubble_for(det.bbox, bubbles)
        in_bubble = bubble is not None or det.label == "text_bubble"
        blocks.append(
            TextBlock(
                id=f"b{position + 1:02d}",
                order=position,
                bbox=det.bbox,
                regions=parts,
                bubble=bubble,
                det_class="text_bubble" if in_bubble else "text_free",
                det_score=det.score,
                panel=panel_of[index],
                kind="dialogue" if in_bubble else "free_text",
                skip=(not in_bubble) and free_text == "skip",
                read_log=[f"detected by {det.source}"] if det.source else [],
            )
        )
    return blocks


def glyph_size(gray: np.ndarray, box: BBox) -> float:
    """Typical glyph size in a text box, in pixels: the longer side of the ink blob that
    holds the median ink pixel (blobs weighted by their ink, so specks of hatching do not
    pull the size down). Ink is whatever differs from the box's border (the bubble fill),
    so white text on a black bubble is measured the same way."""
    crop = gray[box.y1 : box.y2, box.x1 : box.x2]
    if crop.size == 0 or min(crop.shape) < 3:
        return 0.0
    ring = np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]])
    ink = (np.abs(crop.astype(np.int16) - int(np.median(ring))) > 80).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    blobs = sorted(
        (int(max(stats[i, 2], stats[i, 3])), int(stats[i, 4]))
        for i in range(1, count)
        if stats[i, 4] >= 8
    )
    total = sum(area for _, area in blobs)
    seen = 0
    for side, area in blobs:
        seen += area
        if 2 * seen >= total:
            return float(side)
    return 0.0


def left_in_art(block: TextBlock, kind: str, free_text: str, always: bool = False) -> None:
    """Treat a block as text drawn in the art: never typeset with free_text: skip (or
    always, for margin text), and never paired with a bubble."""
    block.det_class = "text_free"
    block.bubble = None
    block.kind = kind  # type: ignore[assignment]
    block.skip = always or free_text == "skip"


def classify_blocks(blocks: list[TextBlock], image: Image.Image, cfg: VisionConfig) -> None:
    """Find what the detector got wrong in Test 3:
    - margin text (D19): the magazine's blurbs along the page edge, read as free text;
    - sound effects drawn in a white shape (D20): the detector called カチッ a bubble, it
      was erased and replaced with an invented line. Their glyphs are far bigger than any
      dialogue font, which is what gives them away."""
    width, height = image.size
    gray = np.asarray(image.convert("L"))
    for block in blocks:
        if block.det_class == "text_free":
            if cfg.skip_margin_text and is_margin_text(block.bbox, width, height):
                left_in_art(block, "sign", cfg.free_text, always=True)
                block.note = "margin text"
            continue
        if cfg.sfx_glyph_ratio > 0 and glyph_size(gray, block.bbox) >= cfg.sfx_glyph_ratio * width:
            left_in_art(block, "sfx", cfg.free_text)
            block.note = "sound effect in the art"


def margin_boxes(dets: list[Detection], width: int, height: int) -> list[BBox]:
    """Free text along the page edge, before panel detection: a margin strip that runs the
    full page height blocks every horizontal gutter."""
    bubbles = [d for d in dets if d.label == "bubble"]
    return [
        d.bbox
        for d in dets
        if d.label == "text_free"
        and bubble_for(d.bbox, bubbles) is None
        and is_margin_text(d.bbox, width, height)
    ]


def without_boxes(image: Image.Image, boxes: list[BBox]) -> Image.Image:
    """A copy of the page with the boxes painted in the page background colour."""
    if not boxes:
        return image
    gray = np.asarray(image.convert("L"), dtype=np.int16)
    fill = int(background_level(gray))
    out = image.copy()
    draw = ImageDraw.Draw(out)
    for box in boxes:
        draw.rectangle(box.pad(4).as_tuple(), fill=(fill, fill, fill))
    return out


# ---- detection with a fallback -------------------------------------------------------------


def needs_more_text(dets: list[Detection]) -> bool:
    """Detector fallback trigger: no text at all, or a bubble with no text in it."""
    texts = [d for d in dets if d.label != "bubble"]
    if not texts:
        return True
    for bubble in (d for d in dets if d.label == "bubble"):
        if not any(bubble.bbox.contains_point(*t.bbox.center) for t in texts):
            return True
    return False


def add_fallback_texts(dets: list[Detection], extra: list[Detection], name: str) -> list[Detection]:
    """Text boxes from the fallback detector that the first one missed."""
    texts = [d for d in dets if d.label != "bubble"]
    bubbles = [d for d in dets if d.label == "bubble"]
    out = list(dets)
    for det in extra:
        if det.label == "bubble":
            continue
        cx, cy = det.bbox.center
        if any(t.bbox.iou(det.bbox) > 0.3 or t.bbox.contains_point(cx, cy) for t in texts):
            continue
        label = "text_bubble" if bubble_for(det.bbox, bubbles) is not None else det.label
        out.append(det.model_copy(update={"label": label, "source": name}))
    return out


def detect(deps: Deps, image: Image.Image) -> list[Detection]:
    dets = deps.detector.detect(image)
    fallback = deps.fallback_detector
    if fallback is not None and needs_more_text(dets):
        dets = add_fallback_texts(dets, fallback.detect(image), deps.cfg.vision.detector_fallback)
    return dets


# ---- OCR with checks -------------------------------------------------------------------------


def regions_of(block: TextBlock) -> list[BBox]:
    return block.regions or [block.bbox]


def read_block(
    ocr: Ocr, image: Image.Image, block: TextBlock, source: Path, lang: str
) -> tuple[str, float | None]:
    """OCR each region of the block on its own and join the reads in reading order (D1)."""
    texts: list[str] = []
    confs: list[float | None] = []
    for box in regions_of(block):
        result = ocr.read(image, box, source=source)
        texts.append(normalize_source(result.text, lang, box.h > box.w).strip())
        confs.append(result.conf)
    joiner = "" if lang in NO_SPACE_LANGS else " "
    text = joiner.join(t for t in texts if t)
    known = [c for c in confs if c is not None]
    return text, (min(known) if known and len(known) == len(confs) else None)


def block_glyph(gray: np.ndarray, block: TextBlock) -> float:
    sizes = [glyph_size(gray, box) for box in regions_of(block)]
    sizes = [s for s in sizes if s > 0]
    return float(np.median(sizes)) if sizes else 0.0


def read_page(deps: Deps, page_id: str, index: int) -> PageScript:
    cfg = deps.cfg
    lang = cfg.pipeline.source_lang
    raw_path = deps.ws.image_path("raw", page_id)
    image = Image.open(raw_path).convert("RGB")
    rtl = is_rtl(cfg.vision, lang)
    dets = detect(deps, image)
    finder = deps.panels
    panels: list[BBox] = []
    if finder is not None:
        margins = []
        if cfg.vision.skip_margin_text:
            margins = margin_boxes(dets, image.width, image.height)
        page_art = without_boxes(image, margins)
        panels = finder.detect_panels(page_art, rtl=rtl)
        if not panels and cfg.vision.panel_detector == "magi":
            # Magi found no panels: the gutter splitter (XY-cut), in the page's direction
            panels = XYCutPanels().detect_panels(page_art, rtl=rtl)
    blocks = build_blocks(dets, rtl=rtl, free_text=cfg.vision.free_text, panels=panels)
    classify_blocks(blocks, image, cfg.vision)
    if deps.speakers is not None:
        names = deps.speakers.speakers(image, [b.bbox for b in blocks])
        for block, name in zip(blocks, names, strict=True):
            if name and not block.skip:
                block.speaker = name
    gray = np.asarray(image.convert("L"))
    engine = cfg.vision.ocr
    for block in blocks:
        block.source_text, block.ocr_conf = read_block(deps.ocr, image, block, raw_path, lang)
        block.ocr_engine = engine
        if block.skip:
            continue  # text left in the art is never typeset: its read is not checked
        flags: list[ReadFlag] = check_read(
            block.source_text, regions_of(block), lang, block_glyph(gray, block), engine
        )
        if not cfg.vision.ocr_checks:
            flags = [f for f in flags if f == "ocr_empty"]
        block.read_flags = flags
        block.read_log.append(f"{engine}: {', '.join(flags) or 'ok'}")
        if "ocr_empty" in flags and cfg.vision.ocr_fallback in ("none", engine):
            block.read_flags.append("needs_human")  # nothing else will read it (D3)
    page = PageScript(
        page_id=page_id,
        series=deps.ws.series,
        chapter=deps.ws.chapter,
        index=index,
        mode=cfg.mode,
        source_lang=lang,
        target_lang=cfg.pipeline.target_lang,
        width=image.width,
        height=image.height,
        images={"raw": deps.ws.rel(raw_path)},
        panels=panels,
        # A typeset bubble stays even when the OCR read nothing (D3); only text left in the
        # art with no read is dropped, since nothing would be done with it.
        blocks=[b for b in blocks if b.source_text.strip() or not b.skip],
        status="read",
    )
    deps.ws.save(page)
    return page


def run(deps: Deps, page_ids: list[str]) -> None:
    for index, page_id in enumerate(page_ids):
        read_page(deps, page_id, index)
