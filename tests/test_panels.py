"""Phase 1: panel detection (XY-cut) and panel-aware reading order."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from scanlation.agents import page_reader, raw_prep, translator
from scanlation.config import Config
from scanlation.demo import make_page
from scanlation.deps import Deps
from scanlation.router import FakeRouter
from scanlation.schema import BBox, Detection
from scanlation.vision.panels import XYCutPanels, assign_panel, content_runs

from .conftest import make_deps

DEMO_PANELS = {
    "top": BBox(x1=40, y1=40, x2=861, y2=521),
    "left": BBox(x1=40, y1=560, x2=441, y2=1241),
    "right": BBox(x1=480, y1=560, x2=861, y2=1241),
}


def matches(found: BBox, expected: BBox) -> bool:
    return found.iou(expected) > 0.95


def test_demo_page_panels_in_manga_order():
    image, _ = make_page(0)
    panels = XYCutPanels().detect_panels(image, rtl=True)
    assert len(panels) == 3
    for found, name in zip(panels, ("top", "right", "left"), strict=True):
        assert matches(found, DEMO_PANELS[name]), (name, found)


def test_left_to_right_pages_read_the_left_column_first():
    image, _ = make_page(0)
    panels = XYCutPanels().detect_panels(image, rtl=False)
    assert [next(n for n, b in DEMO_PANELS.items() if matches(p, b)) for p in panels] == [
        "top",
        "left",
        "right",
    ]


def test_blank_page_has_no_panels():
    assert XYCutPanels().detect_panels(Image.new("RGB", (400, 600), "white")) == []


def test_black_gutters_are_found_too():
    image = Image.new("RGB", (600, 800), "black")
    draw = ImageDraw.Draw(image)
    draw.rectangle((20, 20, 580, 380), fill="white")
    draw.rectangle((20, 420, 580, 780), fill="white")
    panels = XYCutPanels().detect_panels(image)
    assert len(panels) == 2 and panels[0].y2 < panels[1].y1


def test_short_blank_runs_do_not_split():
    profile = np.array([0.5] * 10 + [0.0] * 3 + [0.5] * 10 + [0.0] * 8 + [0.5] * 5)
    assert content_runs(profile, max_ink=0.01, min_gap=5) == [(0, 23), (31, 36)]


def test_assign_panel_prefers_the_panel_holding_the_centre():
    panels = [BBox(x1=0, y1=0, x2=100, y2=100), BBox(x1=120, y1=0, x2=220, y2=100)]
    assert assign_panel(BBox(x1=90, y1=10, x2=140, y2=30), panels) == 1  # gutter: most overlap
    assert assign_panel(BBox(x1=10, y1=10, x2=50, y2=50), panels) == 0
    assert assign_panel(BBox(x1=300, y1=300, x2=320, y2=320), panels) == 1  # nearest
    assert assign_panel(BBox(x1=10, y1=10, x2=50, y2=50), []) is None


def tall_right_panel_page() -> tuple[Image.Image, list[Detection]]:
    """A tall panel on the right beside two stacked panels on the left. Manga order is
    right panel, then left top, then left bottom, which a whole-page row sort gets wrong."""
    image = Image.new("RGB", (900, 1200), "white")
    draw = ImageDraw.Draw(image)
    for box in ((470, 20, 880, 1180), (20, 20, 450, 590), (20, 610, 450, 1180)):
        draw.rectangle(box, fill=(190, 190, 190), outline="black", width=4)
    bubbles = {
        "right": BBox(x1=560, y1=820, x2=800, y2=980),
        "left_top": BBox(x1=100, y1=80, x2=340, y2=240),
        "left_bottom": BBox(x1=100, y1=700, x2=340, y2=860),
    }
    dets = []
    for box in bubbles.values():
        draw.ellipse(box.as_tuple(), fill="white", outline="black", width=3)
        dets.append(Detection(label="bubble", bbox=box))
        dets.append(Detection(label="text_bubble", bbox=box.shrink(0.6)))
    return image, dets


def test_panel_order_fixes_the_row_heuristic():
    image, dets = tall_right_panel_page()
    panels = XYCutPanels().detect_panels(image, rtl=True)
    assert len(panels) == 3
    by_rows = page_reader.build_blocks(dets, rtl=True, free_text="skip")
    by_panels = page_reader.build_blocks(dets, rtl=True, free_text="skip", panels=panels)
    assert [b.bubble.y1 for b in by_rows if b.bubble] == [80, 700, 820]
    assert [b.bubble.y1 for b in by_panels if b.bubble] == [820, 80, 700]
    assert [b.panel for b in by_panels] == [0, 1, 2]
    assert [b.id for b in by_panels] == ["b01", "b02", "b03"]
    assert all(b.panel is None for b in by_rows)


def test_page_reader_stores_panels_and_translator_sees_them(deps: Deps, raws, router):
    page_ids = raw_prep.run(deps, raws)
    page_reader.run(deps, page_ids)
    page = deps.ws.load("p001")
    assert len(page.panels) == 3
    panels_in_order = [b.panel for b in page.ordered() if b.panel is not None]
    assert len(panels_in_order) == len(page.blocks)
    assert panels_in_order == sorted(panels_in_order)  # read panel by panel
    translator.run(deps, page_ids)
    prompt = next(c.user for c in router.calls if c.role == "translator")
    assert "panel 1, dialogue" in prompt


def test_rows_switch_turns_panels_off(cfg: Config, raws, router: FakeRouter):
    cfg.vision.reading_order = "rows"
    deps = make_deps(cfg, router)
    try:
        assert deps.panels is None
        page_reader.run(deps, raw_prep.run(deps, raws))
        page = deps.ws.load("p001")
        assert page.panels == [] and all(b.panel is None for b in page.blocks)
    finally:
        deps.close()
