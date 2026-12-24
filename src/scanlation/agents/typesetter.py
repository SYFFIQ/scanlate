"""Typesetter: fits each translation into its bubble with real glyph metrics.

For every block it searches font sizes from large to small, wraps the text with measured
widths, balances the lines and reports whether the text fits. That report (`RenderInfo`)
is what the QC overflow check and the proofreader's length budget are based on.

Bubble outline: with `typeset.bubble_shape: mask` the typesetter traces the bubble's real
interior on the cleaned page (the bubble fill around the text, bounded by the outline) and
keeps every line inside it, so rounded boxes, clouds and bubbles with tails get the room
they really have. When the interior cannot be traced (a bubble on art, or a borderless one
that runs into the page), it falls back to an ellipse inside the bubble's box.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..config import TypesetConfig
from ..deps import Deps
from ..schema import BBox, PageScript, RenderInfo, TextBlock

Font = ImageFont.FreeTypeFont | ImageFont.ImageFont


@lru_cache(maxsize=256)
def load_font(path: str, size: int) -> Font:
    if path and Path(path).exists():
        return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)  # Pillow's bundled scalable font


BUNDLED_FONT = Path(__file__).resolve().parent.parent / "assets" / "fonts" / "ComicNeue-Bold.ttf"


def font_path_for(cfg: TypesetConfig, kind: str) -> str:
    """Configured font for this kind of text, else the bundled Comic Neue Bold (OFL)."""
    configured = cfg.fonts.get(kind) or cfg.fonts.get("default")
    if configured:
        return configured
    return str(BUNDLED_FONT) if BUNDLED_FONT.exists() else ""


def text_width(font: Font, text: str) -> float:
    return float(font.getlength(text))


def line_height(font: Font, spacing: float) -> float:
    if isinstance(font, ImageFont.FreeTypeFont):
        ascent, descent = font.getmetrics()
        return (ascent + descent) * spacing
    return float(getattr(font, "size", 10)) * spacing


def break_word(word: str, font: Font, max_width: float) -> list[str]:
    """Hyphenate a word that is wider than the box on its own."""
    pieces: list[str] = []
    current = ""
    for ch in word:
        if current and text_width(font, current + ch + "-") > max_width:
            pieces.append(current + "-")
            current = ch
        else:
            current += ch
    if current:
        pieces.append(current)
    return pieces


def wrap(text: str, font: Font, max_width: float, allow_break: bool = False) -> list[str] | None:
    """Greedy wrap. Returns None if a word cannot fit and breaking is not allowed."""
    lines: list[str] = []
    current = ""
    for paragraph in text.split("\n"):
        words: list[str] = []
        for word in paragraph.split():
            if text_width(font, word) <= max_width:
                words.append(word)
            elif allow_break:
                words.extend(break_word(word, font, max_width))
            else:
                return None
        for word in words:
            candidate = f"{current} {word}".strip()
            if not current or text_width(font, candidate) <= max_width:
                current = candidate
            else:
                lines.append(current)
                current = word
        if current:
            lines.append(current)
            current = ""
    return lines or [""]


def balance(text: str, font: Font, max_width: float, lines: list[str]) -> list[str]:
    """Narrow the wrap width while the line count stays the same, for evenly filled lines."""
    count = len(lines)
    if count < 2:
        return lines
    low, high = max(text_width(font, w) for w in text.split()), max_width
    best = lines
    for _ in range(12):
        mid = (low + high) / 2
        attempt = wrap(text, font, mid)
        if attempt is not None and len(attempt) <= count:
            best, high = attempt, mid
        else:
            low = mid
    return best


@dataclass
class Fit:
    size: int
    lines: list[str]
    width: float
    height: float
    overflow: bool
    at_min_size: bool


def inside_ellipse(
    widths: list[float], step: float, radii: tuple[float, float], slack: float = 0.9
) -> bool:
    """True if centred lines of these widths stay inside an ellipse with the given radii.

    Bubbles are round, so the first and last lines have less room than the middle ones.
    """
    rx, ry = radii[0] * slack, radii[1] * slack
    total = len(widths) * step
    for i, width in enumerate(widths):
        top = -total / 2 + i * step
        far = max(abs(top + 0.1 * step), abs(top + 0.9 * step))  # glyphs do not fill the line box
        if far >= ry or width / 2 > rx * math.sqrt(1 - (far / ry) ** 2):
            return False
    return True


@dataclass
class Shape:
    """A bubble's usable interior: `mask[y, x]` is True where text may go. Coordinates are
    relative to `origin` (page x, y of mask[0, 0]); `centre` is where the text is centred."""

    mask: np.ndarray
    origin: tuple[int, int]
    centre: tuple[float, float]

    @property
    def box(self) -> BBox:
        ys, xs = np.nonzero(self.mask)
        ox, oy = self.origin
        return BBox(
            x1=ox + int(xs.min()),
            y1=oy + int(ys.min()),
            x2=ox + int(xs.max()) + 1,
            y2=oy + int(ys.max()) + 1,
        )


FILL_DELTA = 40  # how far (per channel) a pixel may be from the bubble fill and still count


def bubble_shape(image: np.ndarray, block: TextBlock, margin_ratio: float = 0.06) -> Shape | None:
    """Trace the interior of the block's bubble on a cleaned page (H x W x 3 uint8).

    The fill colour is read where the text was (it has been cleaned away), and the interior
    is the connected region of that colour around the text, shrunk by a margin. Returns
    None when it cannot be traced reliably."""
    bubble = block.bubble
    if bubble is None:
        return None
    height, width = image.shape[:2]
    b = bubble.clip(width, height)
    if b.w < 8 or b.h < 8:
        return None
    crop = image[b.y1 : b.y2, b.x1 : b.x2].astype(np.int16)
    t = block.bbox.clip(width, height)
    tx1, ty1 = max(t.x1 - b.x1, 0), max(t.y1 - b.y1, 0)
    tx2, ty2 = min(t.x2 - b.x1, b.w), min(t.y2 - b.y1, b.h)
    if tx2 <= tx1 or ty2 <= ty1:
        return None
    fill = np.median(crop[ty1:ty2, tx1:tx2].reshape(-1, 3), axis=0)
    near = (np.abs(crop - fill).max(axis=2) <= FILL_DELTA).astype(np.uint8)
    _, labels = cv2.connectedComponents(near, connectivity=4)
    seed = labels[(ty1 + ty2) // 2, (tx1 + tx2) // 2]
    if seed == 0:
        return None
    region = labels == seed
    if region.sum() < 0.5 * (tx2 - tx1) * (ty2 - ty1):
        return None  # the fill is not uniform around the text: not a clean bubble
    edge = np.concatenate([region[0], region[-1], region[:, 0], region[:, -1]])
    if edge.mean() > 0.5:
        return None  # runs out of the box on most sides: no outline to keep text inside
    margin = max(2, round(margin_ratio * min(b.w, b.h)))
    # D32: erode() and distanceTransform() treat pixels outside the image as interior, so a
    # region that reaches the crop edge kept no margin there and its "deepest" point landed
    # on the edge (run 7: text centred 4 px from a 102 px box's side, 41 overflows). A
    # one-pixel zero border makes the crop edge count as the bubble's edge.
    padded = np.pad(region.astype(np.uint8), 1)
    eroded = cv2.erode(padded, np.ones((2 * margin + 1,) * 2, np.uint8))
    if not eroded.any():
        return None
    # centre the text on the most interior part of the bubble, so a tail does not pull it
    depth = cv2.distanceTransform(eroded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    inner = eroded[1:-1, 1:-1] > 0
    ys, xs = np.nonzero(depth >= 0.9 * depth.max())
    return Shape(
        inner, (b.x1, b.y1), (b.x1 + float(xs.mean()) + 0.5, b.y1 + float(ys.mean()) + 0.5)
    )


def inside_shape(widths: list[float], step: float, shape: Shape) -> bool:
    """True if centred lines of these widths stay inside the traced bubble interior."""
    mask = shape.mask
    height, width = mask.shape
    cx = shape.centre[0] - shape.origin[0]
    top = shape.centre[1] - shape.origin[1] - len(widths) * step / 2
    for i, line_width in enumerate(widths):
        y0 = math.floor(top + (i + 0.1) * step)  # glyphs do not fill the line box
        y1 = math.ceil(top + (i + 0.9) * step)
        x0 = math.floor(cx - line_width / 2)
        x1 = math.ceil(cx + line_width / 2)
        if y0 < 0 or x0 < 0 or y1 > height or x1 > width:
            return False
        if not mask[y0:y1, x0:x1].all():
            return False
    return True


def fit_text(
    text: str,
    box_w: int,
    box_h: int,
    font_path: str,
    min_size: int,
    max_size: int,
    spacing: float,
    ellipse: tuple[float, float] | None = None,
    shape: Shape | None = None,
    fixed_lines: list[str] | None = None,
) -> Fit:
    """Largest font size at which the wrapped text fits the box and stays inside the bubble:
    its traced interior (`shape`) or, failing that, an ellipse with the given radii.
    fixed_lines: a person's line breaks, used as they are instead of wrapping."""
    max_size = max(min_size, max_size)
    for size in range(max_size, min_size - 1, -1):
        font = load_font(font_path, size)
        if fixed_lines:
            lines = fixed_lines
            if any(text_width(font, line) > box_w for line in lines):
                continue
        else:
            wrapped = wrap(text, font, box_w)
            if wrapped is None:
                continue
            lines = wrapped
        step = line_height(font, spacing)
        height = len(lines) * step
        if height > box_h:
            continue
        if not fixed_lines:
            lines = balance(text, font, box_w, lines)
        widths = [text_width(font, line) for line in lines]
        if shape is not None:
            if not inside_shape(widths, step, shape):
                continue
        elif ellipse is not None and not inside_ellipse(widths, step, ellipse):
            continue
        return Fit(size, lines, max(widths), height, False, size == min_size)
    font = load_font(font_path, min_size)
    lines = fixed_lines or wrap(text, font, box_w, allow_break=True) or [text]
    height = len(lines) * line_height(font, spacing)
    width = max(text_width(font, line) for line in lines)
    return Fit(min_size, lines, width, height, True, True)


def size_range(cfg: TypesetConfig, page_width: int) -> tuple[int, int]:
    min_size = max(cfg.min_size_px, round(page_width * cfg.min_size_ratio))
    return min_size, max(min_size, round(page_width * cfg.max_size_ratio))


def text_box(block: TextBlock, cfg: TypesetConfig, width: int, height: int) -> BBox:
    """Where the translation may go: the inner part of the bubble, else the text region."""
    if block.bubble is not None:
        return block.bubble.shrink(cfg.inner_ratio)
    return block.bbox.pad(max(2, block.bbox.w // 12), width, height)


def char_budget(box: BBox, cfg: TypesetConfig, page_width: int, font_path: str = "") -> int:
    """About how many characters fit the box at a comfortable (not minimum) size."""
    min_size, max_size = size_range(cfg, page_width)
    size = min(max_size, round(min_size * 1.3))
    font = load_font(font_path, size)
    avg_char = max(1.0, text_width(font, "ETAOIN SHRDLU etaoin shrdlu") / 27)
    per_line = box.w / avg_char
    lines = math.floor(box.h / line_height(font, cfg.line_spacing))
    return max(4, int(per_line * max(1, lines) * 0.75))


def prepare_text(text: str, block: TextBlock, cfg: TypesetConfig) -> str:
    text = " ".join(text.split())
    kinds = (
        ("dialogue", "thought", "narration") if cfg.uppercase_narration else ("dialogue", "thought")
    )
    if cfg.uppercase and block.kind in kinds:
        text = text.upper()
    return text


def manual_lines(block: TextBlock, text: str, cfg: TypesetConfig) -> list[str] | None:
    """A person's line breaks (the editor), as they will be drawn, if they still spell the
    text about to be typeset; None if there are none or the translation has changed."""
    if not block.manual_lines:
        return None
    lines = [prepare_text(line, block, cfg) for line in block.manual_lines]
    lines = [line for line in lines if line]
    return lines if lines and " ".join(lines) == text else None


def sizes_for(block: TextBlock, min_size: int, max_size: int) -> tuple[int, int]:
    """The sizes to try: the size a person chose (the editor), else the configured range."""
    if block.font_size:
        return block.font_size, block.font_size
    return min_size, max_size


def set_budgets(page: PageScript, cfg: TypesetConfig) -> None:
    for block in page.blocks:
        box = text_box(block, cfg, page.width, page.height)
        block.char_budget = char_budget(box, cfg, page.width, font_path_for(cfg, block.kind))


def sample_ink_color(raw: np.ndarray, clean: np.ndarray, bbox: BBox) -> tuple[int, int, int]:
    """Estimate the source text's ink RGB colour by comparing the raw and cleaned crops.

    Used in General image mode (`typeset.match_style: true`) so light poster lettering on a
    dark background stays light, and coloured headlines keep their colour."""
    height, width = raw.shape[:2]
    b = bbox.clip(width, height)
    if b.area == 0:
        return (0, 0, 0)
    raw_crop = raw[b.y1 : b.y2, b.x1 : b.x2].astype(np.int16)
    clean_crop = clean[b.y1 : b.y2, b.x1 : b.x2].astype(np.int16)
    diff = np.abs(raw_crop - clean_crop).max(axis=2) > 25
    if int(diff.sum()) >= 4:
        med = np.median(raw_crop[diff].reshape(-1, 3), axis=0)
        return (int(med[0]), int(med[1]), int(med[2]))
    # Fallback: contrast against the cleaned background luminance.
    bg_luma = float(np.median(clean_crop)) if clean_crop.size else 255.0
    return (255, 255, 255) if bg_luma < 128.0 else (0, 0, 0)


def _draw_styled_lines(
    image: Image.Image,
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    font: Font,
    step: float,
    box: BBox,
    centre: tuple[float, float],
    fill: tuple[int, int, int],
    *,
    align: str = "center",
    rotation: float = 0.0,
    stroke_width: int = 0,
    stroke_fill: tuple[int, int, int] = (255, 255, 255),
) -> None:
    """Draw lines with alignment and optional rotation (General image mode)."""
    cx, cy = centre
    total_h = len(lines) * step
    if abs(rotation) <= 0.5:
        y = cy - total_h / 2 + step / 2
        if align == "left":
            x, anchor = float(box.x1), "lm"
        elif align == "right":
            x, anchor = float(box.x2), "rm"
        else:
            x, anchor = cx, "mm"
        for line in lines:
            draw.text(
                (x, y),
                line,
                font=font,
                fill=fill,
                anchor=anchor,
                stroke_width=stroke_width,
                stroke_fill=stroke_fill,
            )
            y += step
        return
    pad = max(16, int(step))
    pw = max(box.w + 2 * pad, int(max((text_width(font, ln) for ln in lines), default=1)) + 2 * pad)
    ph = max(box.h + 2 * pad, int(total_h) + 2 * pad)
    layer = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    ldraw = ImageDraw.Draw(layer)
    y = ph / 2 - total_h / 2 + step / 2
    for line in lines:
        ldraw.text(
            (pw / 2, y),
            line,
            font=font,
            fill=(*fill, 255),
            anchor="mm",
            stroke_width=stroke_width,
            stroke_fill=(*stroke_fill, 255),
        )
        y += step
    rotated = layer.rotate(rotation, expand=True, resample=Image.Resampling.BICUBIC)
    px = int(round(cx - rotated.width / 2))
    py = int(round(cy - rotated.height / 2))
    image.paste(rotated, (px, py), rotated)


def typeset_page(deps: Deps, page: PageScript) -> PageScript:
    cfg = deps.cfg.typeset
    base = page.images.get("clean") or page.images["raw"]
    image = Image.open(deps.ws.root / base).convert("RGB")
    clean = np.array(image)  # before any lettering is drawn on it
    raw_arr = (
        np.asarray(Image.open(deps.ws.root / page.images["raw"]).convert("RGB"))
        if cfg.match_style and "raw" in page.images
        else None
    )
    draw = ImageDraw.Draw(image)
    min_size, max_size = size_range(cfg, page.width)
    for block in page.blocks:
        block.render = None
        if block.skip or not block.translation.strip():
            continue
        font_path = font_path_for(cfg, block.kind)
        text = prepare_text(block.translation, block, cfg)
        fixed = manual_lines(block, text, cfg)
        low, high = sizes_for(block, min_size, max_size)
        shape = None
        if cfg.bubble_shape == "mask" and block.flat_background is not False:
            shape = bubble_shape(clean, block, cfg.shape_margin_ratio)
        placed: tuple[Fit, BBox, tuple[float, float], str] | None = None
        if shape is not None:
            traced = fit_text(
                text,
                shape.box.w,
                shape.box.h,
                font_path,
                low,
                high,
                cfg.line_spacing,
                shape=shape,
                fixed_lines=fixed,
            )
            # D32: an odd trace (holes, a leak) is no reason to overflow; try the ellipse
            if not traced.overflow:
                placed = (traced, shape.box, shape.centre, "mask")
        if placed is None:
            inner = text_box(block, cfg, page.width, page.height)
            bubble = block.bubble
            radii = (bubble.w / 2, bubble.h / 2) if bubble is not None else None
            placed = (
                fit_text(
                    text,
                    inner.w,
                    inner.h,
                    font_path,
                    low,
                    high,
                    cfg.line_spacing,
                    ellipse=radii,
                    fixed_lines=fixed,
                ),
                inner,
                ((inner.x1 + inner.x2) / 2, (inner.y1 + inner.y2) / 2),
                "ellipse" if radii else "box",
            )
        fit, box, (cx, cy), outline = placed
        font = load_font(font_path, fit.size)
        step = line_height(font, cfg.line_spacing)
        if cfg.match_style:
            fill = (
                block.text_color
                if block.text_color is not None
                else (
                    sample_ink_color(raw_arr, clean, block.bbox)
                    if raw_arr is not None
                    else (0, 0, 0)
                )
            )
            luma = 0.299 * fill[0] + 0.587 * fill[1] + 0.114 * fill[2]
            stroke_fill = (0, 0, 0) if luma > 160 else (255, 255, 255)
            stroke_w = max(1, fit.size // 10) if cfg.stroke_free_text else 0
            _draw_styled_lines(
                image,
                draw,
                fit.lines,
                font,
                step,
                box,
                (cx, cy),
                fill,
                align=block.text_align,
                rotation=block.rotation,
                stroke_width=stroke_w,
                stroke_fill=stroke_fill,
            )
        else:
            y = cy - fit.height / 2 + step / 2
            on_art = block.det_class == "text_free" and cfg.stroke_free_text
            for line in fit.lines:
                draw.text(
                    (cx, y),
                    line,
                    font=font,
                    fill=(0, 0, 0),
                    anchor="mm",
                    stroke_width=max(1, fit.size // 8) if on_art else 0,
                    stroke_fill=(255, 255, 255),
                )
                y += step
        block.render = RenderInfo(
            font=Path(font_path).name if font_path else "pillow-default",  # for the report
            size=fit.size,
            lines=fit.lines,
            box=box,
            overflow=fit.overflow,
            at_min_size=fit.size <= min_size,  # a person's size counts by the real minimum
            char_budget=block.char_budget,
            outline=outline,
        )
    if deps.cfg.sfx.mode == "subtitle":
        from . import sfx

        sfx.letter_page(deps, page, image)  # phase 7: labels beside SFX, after the lines
    out = deps.ws.image_path("typeset", page.page_id)
    image.save(out)
    page.images["typeset"] = deps.ws.rel(out)
    page.status = "typeset"
    deps.ws.save(page)
    return page


def run(deps: Deps, page_ids: list[str]) -> None:
    for page_id in page_ids:
        typeset_page(deps, deps.ws.load(page_id))
