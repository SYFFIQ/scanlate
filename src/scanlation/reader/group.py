"""Group step: text regions that share a bubble become one block (D1).

The detector often returns one box per column of a vertical Japanese bubble, or one per
line of a horizontal one. Each box used to become its own block, so two translations were
typeset into the same bubble on top of each other. Now every region whose centre lies in
the same bubble joins one block: its box is the union, its regions are kept in reading
order for OCR (each region is read on its own and the reads are joined) and for the
cleaner (each region is masked on its own).
"""

from __future__ import annotations

from ..schema import BBox, Detection


def bubble_for(text: BBox, bubbles: list[Detection]) -> BBox | None:
    """The smallest bubble that contains the centre of the text box."""
    cx, cy = text.center
    containing = [b.bbox for b in bubbles if b.bbox.contains_point(cx, cy)]
    return min(containing, key=lambda b: b.area) if containing else None


def rows_order(boxes: list[BBox], rtl: bool) -> list[int]:
    """Indices of boxes in reading order: rows top to bottom, then along the row."""
    remaining = sorted(range(len(boxes)), key=lambda i: boxes[i].y1)
    order: list[int] = []
    while remaining:
        anchor = boxes[remaining[0]]
        row = []
        for i in remaining:
            box = boxes[i]
            overlap = min(anchor.y2, box.y2) - max(anchor.y1, box.y1)
            if overlap >= 0.3 * min(anchor.h, box.h):
                row.append(i)
        row.sort(key=lambda i: -boxes[i].center[0] if rtl else boxes[i].center[0])
        order.extend(row)
        remaining = [i for i in remaining if i not in row]
    return order


def union(boxes: list[BBox]) -> BBox:
    return BBox(
        x1=min(b.x1 for b in boxes),
        y1=min(b.y1 for b in boxes),
        x2=max(b.x2 for b in boxes),
        y2=max(b.y2 for b in boxes),
    )


def group_regions(texts: list[Detection], bubbles: list[Detection], rtl: bool) -> list[list[int]]:
    """Indices of the text regions, grouped by the bubble that holds them. Groups are in
    the order of their first region; inside a group the regions are in reading order.
    Regions outside every bubble are groups of one."""
    groups: dict[tuple[int, int, int, int], list[int]] = {}
    out: list[list[int]] = []
    for index, det in enumerate(texts):
        bubble = bubble_for(det.bbox, bubbles)
        if bubble is None:
            out.append([index])
            continue
        key = bubble.as_tuple()
        if key not in groups:
            groups[key] = []
            out.append(groups[key])
        groups[key].append(index)
    for group in out:
        if len(group) > 1:
            boxes = [texts[i].bbox for i in group]
            group[:] = [group[i] for i in rows_order(boxes, rtl)]
    return out


def merge_group(texts: list[Detection], group: list[int]) -> tuple[Detection, list[BBox]]:
    """One detection for a group (the union box, the best score, `text_bubble` if any region
    was called a bubble text) and its regions in reading order (empty for a single one)."""
    members = [texts[i] for i in group]
    if len(members) == 1:
        return members[0], []
    label = "text_bubble" if any(m.label == "text_bubble" for m in members) else members[0].label
    merged = Detection(
        label=label,
        bbox=union([m.bbox for m in members]),
        score=max(m.score for m in members),
    )
    return merged, [m.bbox for m in members]


def group_lines(lines: list[Detection], rtl: bool = False) -> list[list[int]]:
    """Group stacked text-line detections on a general image (poster, sign) into multi-line
    blocks when consecutive lines have similar height, horizontal overlap, and a small gap."""
    if not lines:
        return []
    ordered = rows_order([d.bbox for d in lines], rtl=rtl)
    groups: list[list[int]] = []
    for idx in ordered:
        box = lines[idx].bbox
        placed = False
        for group in groups:
            prev = lines[group[-1]].bbox
            min_h = max(1, min(prev.h, box.h))
            max_h = max(prev.h, box.h)
            if max_h / min_h > 2.0:
                continue
            v_gap = box.y1 - prev.y2
            if not (-0.3 * min_h <= v_gap <= 1.2 * min_h):
                continue
            x_overlap = min(prev.x2, box.x2) - max(prev.x1, box.x1)
            min_w = max(1, min(prev.w, box.w))
            if x_overlap >= 0.35 * min_w:
                group.append(idx)
                placed = True
                break
        if not placed:
            groups.append([idx])
    return groups
