"""Panel detection and panel-aware reading order.

XYCutPanels: classical, no model. Recursive XY-cut on the page gutters: split the page
into rows at blank horizontal bands, split each row into columns at blank vertical bands,
and repeat inside every piece. The cut tree gives the panels in reading order directly
(rows top to bottom, columns right to left for Japanese). It handles the usual grid and
stacked layouts; panels that overlap or have slanted borders come out merged, which only
costs ordering precision inside the merged panel.

Gutter fill (added after Test 3, D23: 12 of 20 real pages came out as one panel): XY-cut
needs a gutter that runs straight across the whole page, and art or a sound effect that
crosses one gutter blocks every cut. The gutter fill floods the blank page area that is
connected to the page edge (the gutter network, whatever its shape); every large solid
region left over is a panel. Its panels are used when it finds more than XY-cut, ordered
by the same rows-then-columns rule on their boxes.

Magi (ragavsachdeva/magi) is the planned model-based replacement, which also links
speakers to bubbles. It would implement the same `PanelDetector` protocol.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable

import cv2
import numpy as np
from PIL import Image

from ..schema import BBox

INK_DELTA = 40  # grey levels from the background that count as ink


def background_level(gray: np.ndarray) -> float:
    """Median grey of a thin frame around the page: the gutter colour (white or black)."""
    height, width = gray.shape
    band = max(1, min(height, width) // 50)
    frame = np.concatenate(
        [
            gray[:band].ravel(),
            gray[-band:].ravel(),
            gray[:, :band].ravel(),
            gray[:, -band:].ravel(),
        ]
    )
    return float(np.median(frame))


def ink_mask(image: Image.Image) -> np.ndarray:
    gray = np.asarray(image.convert("L"), dtype=np.int16)
    return np.abs(gray - background_level(gray)) > INK_DELTA


def content_runs(profile: np.ndarray, max_ink: float, min_gap: int) -> list[tuple[int, int]]:
    """Intervals [start, end) of a 1-D ink profile separated by gutters.

    A gutter is a run of at least `min_gap` positions whose ink share is at most `max_ink`.
    Shorter blank runs (the space between two lines of text) do not split.
    """
    blank = profile <= max_ink
    runs: list[tuple[int, int]] = []
    start: int | None = None
    gap = 0
    for i, is_blank in enumerate(blank):
        if not is_blank:
            if start is None:
                start = i
            elif gap >= min_gap:
                runs.append((start, i - gap))
                start = i
            gap = 0
        elif start is not None:
            gap += 1
    if start is not None:
        runs.append((start, len(blank) - gap))
    return runs


class XYCutPanels:
    def __init__(
        self,
        max_ink: float = 0.01,
        min_gap_ratio: float = 0.006,
        min_panel_ratio: tuple[float, float] = (0.08, 0.05),
        max_depth: int = 8,
        gutter_fill: bool = True,
    ):
        self.max_ink = max_ink
        self.min_gap_ratio = min_gap_ratio
        self.min_panel_ratio = min_panel_ratio
        self.max_depth = max_depth
        self.gutter_fill = gutter_fill

    def detect_panels(self, image: Image.Image, rtl: bool = True) -> list[BBox]:
        """Panel boxes in reading order. Empty if the page has no ink at all."""
        ink = ink_mask(image)
        panels = self.cut_panels(ink, rtl)
        if self.gutter_fill:
            filled = gutter_panels(ink)
            if len(filled) > len(panels):
                return [filled[i] for i in order_boxes(filled, rtl)]
        return panels

    def cut_panels(self, ink: np.ndarray, rtl: bool) -> list[BBox]:
        """Recursive XY-cut on the ink mask."""
        height, width = ink.shape
        min_gap = max(4, round(self.min_gap_ratio * min(height, width)))
        min_w = self.min_panel_ratio[0] * width
        min_h = self.min_panel_ratio[1] * height
        panels: list[BBox] = []

        def cut(box: BBox, depth: int) -> None:
            region = ink[box.y1 : box.y2, box.x1 : box.x2]
            rows = np.nonzero(region.any(axis=1))[0]
            cols = np.nonzero(region.any(axis=0))[0]
            if not len(rows) or not len(cols):
                return
            box = BBox(  # trim the margins
                x1=box.x1 + int(cols[0]),
                y1=box.y1 + int(rows[0]),
                x2=box.x1 + int(cols[-1]) + 1,
                y2=box.y1 + int(rows[-1]) + 1,
            )
            region = ink[box.y1 : box.y2, box.x1 : box.x2]
            if depth < self.max_depth:
                bands = content_runs(region.mean(axis=1), self.max_ink, min_gap)
                if len(bands) > 1:  # rows, top to bottom
                    for a, b in bands:
                        cut(BBox(x1=box.x1, y1=box.y1 + a, x2=box.x2, y2=box.y1 + b), depth + 1)
                    return
                columns = content_runs(region.mean(axis=0), self.max_ink, min_gap)
                if len(columns) > 1:  # columns, in reading direction
                    for a, b in reversed(columns) if rtl else columns:
                        cut(BBox(x1=box.x1 + a, y1=box.y1, x2=box.x1 + b, y2=box.y2), depth + 1)
                    return
            if box.w >= min_w and box.h >= min_h:
                panels.append(box)

        cut(BBox(x1=0, y1=0, x2=width, y2=height), 0)
        return panels

    def close(self) -> None:
        return None


def gutter_panels(
    ink: np.ndarray,
    seal_ratio: float = 0.004,
    min_side: tuple[float, float] = (0.08, 0.05),
    min_area: float = 0.025,
    min_fill: float = 0.55,
    nested: float = 0.8,
) -> list[BBox]:
    """Panels as the solid regions left when the gutters are flooded from the page edge.

    seal_ratio: ink is thickened by this share of the short page side first, so a hairline
        break in a panel border does not let the flood into the panel.
    min_side, min_area: a panel is at least this share of the page width and height, and
        of its area (smaller regions are sound effects or margin notes).
    min_fill: share of its box the region covers (panels are roughly rectangles; loose art
        that the flood went round is not).
    nested: a box this much inside a bigger one is dropped (an inset, or a merged L shape
        whose box swallows a real panel)."""
    height, width = ink.shape
    if not ink.any():
        return []
    k = max(1, round(seal_ratio * min(height, width)))
    sealed = cv2.dilate(ink.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8))
    count, labels = cv2.connectedComponents((sealed == 0).astype(np.uint8), connectivity=4)
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    gutter = np.isin(labels, edge[edge > 0])
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        (~gutter).astype(np.uint8), connectivity=4
    )
    boxes = []
    for i in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[i])
        if w < min_side[0] * width or h < min_side[1] * height:
            continue
        if w * h < min_area * width * height or area < min_fill * w * h:
            continue
        boxes.append(BBox(x1=x, y1=y, x2=x + w, y2=y + h))
    boxes.sort(key=lambda b: -b.area)
    kept: list[BBox] = []
    for box in boxes:
        if all(box.intersection(big) < nested * box.area for big in kept):
            kept.append(box)
    return kept


def _bands(items: list[int], boxes: list[BBox], axis: int, overlap: float) -> list[list[int]]:
    """Group boxes into bands along one axis (0: rows by y, 1: columns by x). A box joins
    the current band if it overlaps the band's span by more than `overlap` of its size, so
    the small overlap of slanted panel borders does not merge two rows."""

    def span(b: BBox) -> tuple[int, int]:
        return (b.y1, b.y2) if axis == 0 else (b.x1, b.x2)

    bands: list[list[int]] = []
    end = None
    for i in sorted(items, key=lambda i: span(boxes[i])[0]):
        start, stop = span(boxes[i])
        if bands and end is not None and end - start > overlap * (stop - start):
            bands[-1].append(i)
            end = max(end, stop)
        else:
            bands.append([i])
            end = stop
    return bands


def order_boxes(boxes: list[BBox], rtl: bool, overlap: float = 0.25) -> list[int]:
    """Reading order of panel boxes: rows top to bottom, columns in reading direction inside
    a row, recursively (the XY-cut rule applied to boxes instead of pixels). When no row or
    column split exists (an L-shaped merged panel overlaps everything), the first box in
    reading order is taken off and the rest are ordered again."""

    def first(i: int) -> tuple[int, int]:
        return (boxes[i].y1, -boxes[i].x2 if rtl else boxes[i].x1)

    def visit(items: list[int], depth: int) -> list[int]:
        if len(items) <= 1 or depth > 4 * len(boxes):
            return sorted(items, key=first)
        rows = _bands(items, boxes, 0, overlap)
        if len(rows) > 1:
            return [i for row in rows for i in visit(row, depth + 1)]
        columns = _bands(items, boxes, 1, overlap)
        if len(columns) > 1:
            ordered = reversed(columns) if rtl else columns
            return [i for col in ordered for i in visit(col, depth + 1)]
        head = min(items, key=first)
        return [head] + visit([i for i in items if i != head], depth + 1)

    return visit(list(range(len(boxes))), 0)


def assign_panel(box: BBox, panels: list[BBox]) -> int | None:
    """Index of the panel a text box belongs to: the one holding its centre, else the one
    it overlaps most, else the nearest one."""
    if not panels:
        return None
    cx, cy = box.center
    holding = [i for i, p in enumerate(panels) if p.contains_point(cx, cy)]
    if holding:
        return min(holding, key=lambda i: panels[i].area)
    overlaps = [box.intersection(p) for p in panels]
    if max(overlaps) > 0:
        return int(np.argmax(overlaps))

    def distance(i: int) -> float:
        px, py = panels[i].center
        return (px - cx) ** 2 + (py - cy) ** 2

    return min(range(len(panels)), key=distance)


def panel_reading_order(
    boxes: list[BBox],
    panels: list[BBox],
    rtl: bool,
    within: Callable[[list[BBox], bool], list[int]],
) -> tuple[list[int], list[int | None]]:
    """(indices of boxes in reading order, panel index of each box).

    Panels are read in their own order; `within` orders the boxes inside one panel."""
    assigned = [assign_panel(box, panels) for box in boxes]
    if not panels:
        return within(boxes, rtl), assigned
    groups: dict[int | None, list[int]] = defaultdict(list)
    for i, panel in enumerate(assigned):
        groups[panel].append(i)
    order: list[int] = []
    for panel in range(len(panels)):
        members = groups.get(panel, [])
        order.extend(members[j] for j in within([boxes[i] for i in members], rtl))
    return order, assigned
