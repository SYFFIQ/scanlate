"""Cleaner: removes the source text and leaves blank bubbles.

Flat bubbles (uniform background) are filled with the bubble's own colour, which is exact
and free. Anything on art or screentone goes to the inpainter (LaMa by default).
The mask and the clean image are both saved so QC and a human can inspect them.

The mask never crosses the bubble outline (D4). The bubble's interior is traced on the raw
page (the fill colour around the text, with the glyphs inside it filled in) and every mask
is cut to it, a little inside the outline. The background colour is sampled from that
interior away from the text, not from a ring at the edge of the text box, which on a
cramped bubble ran over the outline and made the cleaner inpaint a rectangle across it.
Each text region of a block (D1) is masked on its own, so the gap between two columns is
left alone.
On a narrow oval bubble only the fill closed in by the outline counts as the interior, not
the paper outside it that the text box's corners reach (D46).
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from ..deps import Deps
from ..schema import BBox, PageScript, TextBlock

PAD = 6
FILL_DELTA = 40  # how far (per channel) a pixel may be from the bubble fill and still count
INK_DELTA = 40  # how far from the background a pixel must be to count as text
HALO_DELTA = 6  # the same inside a traced flat bubble, where only lettering is off-fill
HALO_DILATE = 9  # px: the mask's dilation there, to take the glyphs' halo too
OUTLINE_GAP = 2  # px kept between the mask and the traced edge of the interior
MIN_FILL_SHARE = 0.2  # of the main fill's share of the text box (D46)


def region_stats(image: np.ndarray, box: BBox) -> tuple[np.ndarray, float]:
    """Median colour and spread of the 3 px ring just inside the box edge.

    A text box sits inside its bubble, so the ring is bubble background, not text. Used
    when the bubble's interior cannot be traced (text on art, no bubble)."""
    x1, y1, x2, y2 = box.as_tuple()
    crop = image[y1:y2, x1:x2].reshape(-1, 3) if box.area else np.zeros((0, 3))
    ring_mask = np.ones((box.h, box.w), dtype=bool)
    if box.h > 8 and box.w > 8:
        ring_mask[3:-3, 3:-3] = False
    ring = crop[ring_mask.reshape(-1)] if len(crop) else crop
    if len(ring) == 0:
        return np.array([255, 255, 255], dtype=np.uint8), 0.0
    return np.median(ring, axis=0).astype(np.uint8), float(ring.std(axis=0).mean())


def bubble_interior(
    image: np.ndarray, block: TextBlock, gap: int = OUTLINE_GAP
) -> np.ndarray | None:
    """Where the cleaner may paint, as a page-sized boolean mask: the bubble's fill region
    around the text, its holes (the glyphs) filled, shrunk by `gap` px so the outline and
    its anti-aliasing stay untouched. None when the block has no bubble or the fill cannot
    be traced (the text is not on a uniform fill)."""
    if block.bubble is None:
        return None
    height, width = image.shape[:2]
    b = block.bubble.clip(width, height)
    t = block.bbox.clip(width, height)
    if b.w < 8 or b.h < 8 or t.area == 0:
        return None
    crop = image[b.y1 : b.y2, b.x1 : b.x2].astype(np.int16)
    tx1, ty1 = max(t.x1 - b.x1, 0), max(t.y1 - b.y1, 0)
    tx2, ty2 = min(t.x2 - b.x1, b.w), min(t.y2 - b.y1, b.h)
    if tx2 <= tx1 or ty2 <= ty1:
        return None
    # The middle of a bubble is mostly fill with some ink: the median of the ellipse inside
    # the bubble's box (85% of its radii) is the fill colour, even for dense lettering.
    yy, xx = np.mgrid[0 : b.h, 0 : b.w]
    inner = ((xx - b.w / 2) / (0.425 * b.w)) ** 2 + ((yy - b.h / 2) / (0.425 * b.h)) ** 2 <= 1
    fill = np.median(crop[inner].reshape(-1, 3), axis=0)
    near = (np.abs(crop - fill).max(axis=2) <= FILL_DELTA).astype(np.uint8)
    count, labels = cv2.connectedComponents(near, connectivity=4)
    touching = np.unique(labels[ty1:ty2, tx1:tx2])
    touching = touching[touching != 0]
    if count <= 1 or len(touching) == 0:
        return None
    # D46: on a narrow oval bubble the text box's corners lie outside the outline, so the
    # paper there (between screentone dots, or between lines of the art) touches the text
    # box too. The bubble's fill covers most of the text box; a piece of the outside only
    # clips a corner. Keep the parts that cover at least a fifth as much of the box as the
    # biggest one.
    in_box = labels[ty1:ty2, tx1:tx2]
    share = np.array([(in_box == label).sum() for label in touching])
    touching = touching[share >= MIN_FILL_SHARE * share.max()]
    region = np.isin(labels, touching)
    if region[ty1:ty2, tx1:tx2].mean() < 0.3:
        return None  # the text box is not on a uniform fill: not a clean bubble
    # Fill the holes the glyphs leave. A glyph that touches the outline is a notch in the
    # region, not a hole, so the region's convex hull is used: the outline of a round or
    # boxy bubble lies outside it. (On a cloud or spiky bubble the hull can cross the
    # outline's dents; the mask is also cut to the text regions, which sit in the middle.)
    points = cv2.findNonZero(region.astype(np.uint8))
    if points is None:
        return None
    filled = np.zeros(region.shape, dtype=np.uint8)
    cv2.fillConvexPoly(filled, cv2.convexHull(points), 1)
    if gap > 0:
        filled = cv2.erode(filled, np.ones((2 * gap + 1, 2 * gap + 1), np.uint8))
    out = np.zeros((height, width), dtype=bool)
    out[b.y1 : b.y2, b.x1 : b.x2] = filled > 0
    return out


def mask_box(block: TextBlock, width: int, height: int) -> BBox:
    """The padded block box, never grown past the bubble into the art."""
    box = block.bbox.pad(PAD + block.mask_grow, width, height)
    if block.bubble is not None:
        b = block.bubble
        box = BBox(
            x1=max(box.x1, b.x1), y1=max(box.y1, b.y1), x2=min(box.x2, b.x2), y2=min(box.y2, b.y2)
        )
    return box


def text_area(block: TextBlock, box: BBox) -> np.ndarray:
    """Within `box`: the padded text regions of the block (D1), as a boolean mask."""
    area = np.zeros((box.h, box.w), dtype=bool)
    pad = PAD + block.mask_grow
    for region in block.regions or [block.bbox]:
        r = region.pad(pad)
        x1, y1 = max(r.x1, box.x1) - box.x1, max(r.y1, box.y1) - box.y1
        x2, y2 = min(r.x2, box.x2) - box.x1, min(r.y2, box.y2) - box.y1
        if x2 > x1 and y2 > y1:
            area[y1:y2, x1:x2] = True
    return area


def block_mask(
    image: np.ndarray, block: TextBlock, flat_threshold: float
) -> tuple[np.ndarray, BBox, bool, np.ndarray]:
    """Returns (mask for the padded box, the padded box, flat?, background colour)."""
    height, width = image.shape[:2]
    box = mask_box(block, width, height)
    crop = image[box.y1 : box.y2, box.x1 : box.x2].astype(np.int16)
    area = text_area(block, box)
    # A fix round that asks for a wider mask (leftover text) may come closer to the outline.
    interior_page = bubble_interior(image, block, gap=1 if block.mask_grow else OUTLINE_GAP)
    interior = None
    if interior_page is not None:
        interior = interior_page[box.y1 : box.y2, box.x1 : box.x2]
    if interior is not None and interior.any():
        # Sample the background inside the bubble and away from the text's ink.
        provisional = np.median(crop[interior].reshape(-1, 3), axis=0)
        ink = np.abs(crop - provisional).max(axis=2) > INK_DELTA
        ink = cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        sample = crop[interior & ~ink]
        if len(sample) < 16:
            sample = crop[interior]
        background = np.median(sample, axis=0).astype(np.uint8)
        spread = float(sample.std(axis=0).mean())
    else:
        background, spread = region_stats(image, box)
    flat = spread <= flat_threshold
    if block.mask_full or not flat:
        mask = area.copy()
    else:
        distance = np.abs(crop - background.astype(np.int16)).max(axis=2)
        # Inside a traced flat bubble every pixel off the fill colour is lettering, with its
        # anti-aliased edge and a JPEG's ringing around it: at INK_DELTA and a 5 px dilation
        # those stayed as a faint ghost of each glyph (OpenMantra, 4 Dec: 535 pixels 4 to 12
        # levels off white in one bubble, 9 with these). The fill is exact there, so the
        # wider mask costs nothing. Without a traced interior the mask stays tight to the
        # ink, off the art.
        traced = interior is not None and bool(interior.any())
        mask = (distance > (HALO_DELTA if traced else INK_DELTA)) & area
        size = (HALO_DILATE if traced else 5) + 2 * (block.mask_grow // 2)
        mask = cv2.dilate(mask.astype(np.uint8), np.ones((size, size), np.uint8)) > 0
        mask &= area
    if interior is not None:
        mask &= interior  # never across the outline (D4)
    return mask.astype(np.uint8) * 255, box, flat, background


def clean_page(deps: Deps, page: PageScript) -> PageScript:
    raw = np.asarray(Image.open(deps.ws.root / page.images["raw"]).convert("RGB"))
    clean = raw.copy()
    full_mask = np.zeros(raw.shape[:2], dtype=np.uint8)
    inpaint_mask = np.zeros(raw.shape[:2], dtype=np.uint8)
    for block in page.blocks:
        if block.skip:
            continue
        mask, box, flat, background = block_mask(raw, block, deps.cfg.vision.flat_std_threshold)
        block.flat_background = flat
        region = (slice(box.y1, box.y2), slice(box.x1, box.x2))
        full_mask[region] = np.maximum(full_mask[region], mask)
        if flat:
            clean[region][mask > 0] = background
        else:
            inpaint_mask[region] = np.maximum(inpaint_mask[region], mask)
    if inpaint_mask.any():
        clean = deps.inpainter.inpaint(clean, inpaint_mask)
    mask_path = deps.ws.image_path("mask", page.page_id)
    clean_path = deps.ws.image_path("clean", page.page_id)
    Image.fromarray(full_mask).save(mask_path)
    Image.fromarray(clean).save(clean_path)
    page.images["mask"] = deps.ws.rel(mask_path)
    page.images["clean"] = deps.ws.rel(clean_path)
    if page.status == "read":
        page.status = "cleaned"
    deps.ws.save(page)
    return page


def reclean(deps: Deps, page: PageScript, block_ids: list[str], round_no: int) -> PageScript:
    """QC found leftover text: widen those blocks' masks and clean the page again."""
    for block_id in block_ids:
        block = page.block(block_id)
        if block is not None:
            block.mask_full = True
            block.mask_grow = 6 * round_no
    return clean_page(deps, page)


def run(deps: Deps, page_ids: list[str]) -> None:
    for page_id in page_ids:
        clean_page(deps, deps.ws.load(page_id))
