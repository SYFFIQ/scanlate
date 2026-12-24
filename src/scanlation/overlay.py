"""Numbered page (D10): a copy of the raw page with each line's id drawn next to its text.

The translator and QC get the page image and a list of lines by id ("b03"), but nothing on
the image said which bubble b03 is. On a page where the panels were wrong (D23) or two
bubbles sat close together (D18), the model had to guess. The numbered copy shows each
typeset line's box and id, so the model can match lines to bubbles by looking.

It is saved as `overlay/<page>.png` in the chapter folder (for a person to check what the
model saw) and sent instead of the plain page when `pipeline.numbered_image` is on.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from .agents.typesetter import BUNDLED_FONT, load_font
from .schema import PageScript, TextBlock

BOX = (220, 0, 40)  # a red that stands out on black, white and screentone
LABEL_TEXT = (255, 255, 255)


def draw_ids(image: Image.Image, blocks: list[TextBlock]) -> Image.Image:
    """A copy of the image with each block's box outlined and its id in a tag above it
    (inside the box when there is no room above)."""
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    size = max(16, round(out.width * 0.028))
    font = load_font(str(BUNDLED_FONT) if BUNDLED_FONT.exists() else "", size)
    line = max(2, size // 8)
    for block in blocks:
        box = block.bbox
        draw.rectangle(box.as_tuple(), outline=BOX, width=line)
        left, top, right, bottom = draw.textbbox((0, 0), block.id, font=font)
        w, h = right - left + 2 * line + 4, bottom - top + 2 * line + 2
        x = min(max(box.x1, 0), max(0, out.width - w))
        y = box.y1 - h if box.y1 - h >= 0 else box.y1
        draw.rectangle((x, y, x + w, y + h), fill=BOX)
        draw.text((x + line + 2 - left, y + line - top), block.id, font=font, fill=LABEL_TEXT)
    return out


def numbered_page(root: Path, page: PageScript, blocks: list[TextBlock]) -> Path:
    """Write the numbered copy of the page's raw image and return its path."""
    image = Image.open(root / page.images["raw"])
    path = root / "overlay" / f"{page.page_id}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    draw_ids(image, blocks).save(path)
    return path
