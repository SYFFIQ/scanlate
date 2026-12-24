"""OpenMantra references: turn a book into raws, then score a run against its lines.

OpenMantra (mantra-inc/open-mantra-dataset) ships `annotation.json` with one entry per
book; each page has image paths per language and text boxes carrying the Japanese text
and its English and Chinese translations:

    [{"book_title": "...", "pages": [{"page_index": 0,
        "image_paths": {"ja": "images/<book>/ja/000.jpg", "en": "...", "zh": "..."},
        "frame": [{"x": .., "y": .., "w": .., "h": ..}],
        "text": [{"x": .., "y": .., "w": .., "h": .., "text_ja": "...", "text_en": "..."}]}]}]

The reader accepts small variations (a `bbox` list instead of x/y/w/h, `texts` instead of
`text`). It was written from the dataset's README, so check it on the real file first.

Scoring: a run's blocks are matched one to one with the reference boxes by overlap, then
chrF++ is computed on the matched pairs ("matched") and with every unmatched reference
counted as an empty hypothesis ("all"), which also charges detection misses.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from ..schema import BBox, PageScript
from ..workspace import Workspace


@dataclass
class RefLine:
    bbox: BBox
    source: str
    reference: str


@dataclass
class RefPage:
    index: int
    image: Path
    lines: list[RefLine] = field(default_factory=list)


def _books(annotation: Path) -> list[dict[str, Any]]:
    data = json.loads(Path(annotation).read_text(encoding="utf-8"))
    if isinstance(data, dict):  # {"books": [...]} or a single book
        data = data.get("books", [data])
    return list(data)


def book_titles(annotation: str | Path) -> list[str]:
    return [str(b.get("book_title", "")) for b in _books(Path(annotation))]


def _box(item: dict[str, Any]) -> BBox | None:
    if all(k in item for k in ("x", "y", "w", "h")):
        x, y, w, h = (int(round(float(item[k]))) for k in ("x", "y", "w", "h"))
        return BBox(x1=x, y1=y, x2=x + w, y2=y + h)
    raw = item.get("bbox")
    if isinstance(raw, list | tuple) and len(raw) == 4:
        x1, y1, x2, y2 = (int(round(float(v))) for v in raw)
        return BBox(x1=x1, y1=y1, x2=x2, y2=y2)
    return None


def load_book(
    annotation: str | Path, book: str, source_lang: str = "ja", target_lang: str = "en"
) -> list[RefPage]:
    """Reference pages of one book, in page order. Image paths are resolved against the
    folder that holds the annotation file."""
    annotation = Path(annotation)
    root = annotation.parent
    entry = next((b for b in _books(annotation) if b.get("book_title") == book), None)
    if entry is None:
        titles = ", ".join(book_titles(annotation)) or "none"
        raise KeyError(f"Book '{book}' not in {annotation}. Books: {titles}")
    pages: list[RefPage] = []
    raw_pages = sorted(entry.get("pages", []), key=lambda p: int(p.get("page_index", 0)))
    for position, raw in enumerate(raw_pages):
        image_rel = (raw.get("image_paths") or {}).get(source_lang)
        if not image_rel:
            continue
        lines = []
        for item in raw.get("text") or raw.get("texts") or []:
            box = _box(item)
            source = str(item.get(f"text_{source_lang}", "")).strip()
            reference = str(item.get(f"text_{target_lang}", "")).strip()
            if box is not None and box.area > 0 and reference:
                lines.append(RefLine(box, source, reference))
        pages.append(RefPage(int(raw.get("page_index", position)), root / image_rel, lines))
    return pages


def export_raws(pages: list[RefPage], dest: str | Path, with_truth: bool = True) -> Path:
    """Copy the source-language pages to `dest` as 001.jpg, 002.jpg, ... for `scanlate run`.

    with_truth also writes `<page>.truth.json` sidecars with the reference source text, so
    a run with `vision.ocr: sidecar` uses perfect OCR (isolates translation quality)."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for number, page in enumerate(pages, start=1):
        target = dest / f"{number:03d}{page.image.suffix.lower()}"
        shutil.copyfile(page.image, target)
        if with_truth:
            truth = [
                {"bbox": line.bbox.model_dump(), "text": line.source}
                for line in page.lines
                if line.source
            ]
            target.with_suffix(".truth.json").write_text(
                json.dumps(truth, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    return dest


def _match_score(ref: BBox, block_box: BBox, bubble: BBox | None) -> float:
    iou = ref.iou(block_box)
    if iou > 0:
        return iou
    cx, cy = ref.center
    if bubble is not None and bubble.contains_point(cx, cy):
        return 0.05  # same bubble, boxes drawn differently: a weak but valid match
    return 0.0


def align_page(page: PageScript, ref: RefPage, min_score: float = 0.05) -> list[dict[str, Any]]:
    """Greedy one-to-one matching of blocks to reference lines by box overlap.
    Returns one row per reference line (hypothesis "" if no block matched)."""
    blocks = [b for b in page.ordered() if not b.skip]
    pairs = sorted(
        (
            (_match_score(line.bbox, block.bbox, block.bubble), r, k)
            for r, line in enumerate(ref.lines)
            for k, block in enumerate(blocks)
        ),
        reverse=True,
    )
    ref_to_block: dict[int, tuple[int, float]] = {}
    used: set[int] = set()
    for score, r, k in pairs:
        if score < min_score:
            break
        if r in ref_to_block or k in used:
            continue
        ref_to_block[r] = (k, score)
        used.add(k)
    rows = []
    for r, line in enumerate(ref.lines):
        match = ref_to_block.get(r)
        block = blocks[match[0]] if match else None
        rows.append(
            {
                "page_id": page.page_id,
                "block_id": block.id if block else None,
                "source": line.source,
                "ocr": block.source_text if block else "",
                "hypothesis": block.translation if block else "",
                "reference": line.reference,
                "overlap": round(match[1], 3) if match else 0.0,
            }
        )
    return rows


def align(ws: Workspace, refs: list[RefPage]) -> tuple[list[dict[str, Any]], list[str]]:
    """Align a whole run with its references, page by page in order.
    Returns (rows, warnings)."""
    pages = ws.pages()
    warnings = []
    if len(pages) != len(refs):
        warnings.append(
            f"{len(pages)} pages in the run but {len(refs)} reference pages; "
            "only the first pages of each are compared."
        )
    rows: list[dict[str, Any]] = []
    for page, ref in zip(pages, refs, strict=False):
        if page.width and page.height and ref.image.exists():
            with Image.open(ref.image) as img:
                ref_w, ref_h = img.size
            if (ref_w, ref_h) != (page.width, page.height):
                # an upscaled run: move the reference boxes onto the page's pixels
                sx, sy = page.width / ref_w, page.height / ref_h
                if abs(sx / sy - 1) > 0.02:
                    warnings.append(
                        f"{page.page_id}: page is {page.width}x{page.height} but the "
                        f"reference image is {ref_w}x{ref_h} (different shape); boxes may "
                        "not line up."
                    )
                ref = scale_ref(ref, sx, sy)
        rows.extend(align_page(page, ref))
    return rows, warnings


def scale_ref(ref: RefPage, sx: float, sy: float) -> RefPage:
    def scaled(box: BBox) -> BBox:
        return BBox(
            x1=round(box.x1 * sx),
            y1=round(box.y1 * sy),
            x2=round(box.x2 * sx),
            y2=round(box.y2 * sy),
        )

    lines = [RefLine(scaled(line.bbox), line.source, line.reference) for line in ref.lines]
    return RefPage(ref.index, ref.image, lines)


def score_alignment(rows: list[dict[str, Any]]) -> dict[str, Any]:
    from .metrics import chrf_pp

    matched = [r for r in rows if r["block_id"]]
    return {
        "references": len(rows),
        "matched": len(matched),
        "coverage": round(len(matched) / len(rows), 3) if rows else None,
        "chrf_matched": (
            round(chrf_pp([r["hypothesis"] for r in matched], [r["reference"] for r in matched]), 2)
            if matched
            else None
        ),
        "chrf_all": (
            round(chrf_pp([r["hypothesis"] for r in rows], [r["reference"] for r in rows]), 2)
            if rows
            else None
        ),
    }
