"""General image mode (planned): posters, signs and screenshots.

Tests Qwen3.5 0..1000 grounding detection, multi-line block grouping, style-matching
typesetting (ink colour sampling, alignment, rotation), LaMa-for-every-region cleaning,
and layout-drift QC. No GPU, no real models."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from scanlation.agents import cleaner, qc, typesetter
from scanlation.config import Config
from scanlation.deps import build_deps
from scanlation.modes import apply_mode, get_mode
from scanlation.reader.group import group_lines
from scanlation.router import FakeCall, FakeRouter
from scanlation.schema import BBox, Detection, PageScript, RenderInfo, TextBlock
from scanlation.vision.detector import VlmGroundingDetector, norm1000_to_bbox

from .conftest import SERIES


def test_general_mode_profile_forces_lama_and_style_matching():
    resolved = apply_mode(Config(), get_mode("general"))
    assert resolved.vision.free_text == "translate"
    assert resolved.vision.inpainter == "lama"
    assert resolved.vision.flat_std_threshold < 0  # every region goes to the inpainter
    assert resolved.vision.detector_fallback == "vlm"
    assert resolved.typeset.match_style is True
    assert resolved.typeset.uppercase is False


def test_qwen_grounding_converts_0_to_1000_boxes():
    box = norm1000_to_bbox([100, 200, 500, 400], 1000, 2000)
    assert box == BBox(x1=100, y1=400, x2=500, y2=800)
    assert norm1000_to_bbox([100, 200], 1000, 1000) is None

    def handler(call: FakeCall) -> dict:
        assert call.payload["mode"] == "grounding"
        return {
            "regions": [
                {"bbox_2d": [100, 50, 900, 200], "label": "headline"},
                {"bbox_2d": [100, 100, 101, 101], "label": "tiny"},  # filtered (< 4 px)
            ]
        }

    router = FakeRouter(handlers={"ocr": handler})
    det = VlmGroundingDetector(router)
    found = det.detect(Image.new("RGB", (800, 600), "white"))
    assert len(found) == 1
    assert found[0].bbox == BBox(x1=80, y1=30, x2=720, y2=120)
    assert found[0].label == "text_free" and found[0].source == "vlm"


def test_group_lines_clusters_stacked_poster_lines_into_blocks():
    lines = [
        Detection(label="text_free", bbox=BBox(x1=100, y1=50, x2=400, y2=80)),
        Detection(label="text_free", bbox=BBox(x1=105, y1=90, x2=395, y2=120)),
        Detection(label="text_free", bbox=BBox(x1=100, y1=400, x2=300, y2=430)),  # far below
    ]
    groups = group_lines(lines)
    assert groups == [[0, 1], [2]]


def test_style_matching_typesetter_samples_ink_color_and_rotates(cfg: Config):
    # Dark poster with bright yellow headline ink that gets erased during cleaning.
    raw_img = Image.new("RGB", (400, 300), (20, 20, 40))
    draw = ImageDraw.Draw(raw_img)
    draw.rectangle((80, 100, 320, 150), fill=(250, 220, 30))
    clean_img = Image.new("RGB", (400, 300), (20, 20, 40))

    color = typesetter.sample_ink_color(
        np.asarray(raw_img), np.asarray(clean_img), BBox(x1=60, y1=80, x2=340, y2=170)
    )
    assert color[0] > 200 and color[1] > 180 and color[2] < 80

    cfg.typeset.match_style = True
    cfg.typeset.uppercase = False
    deps = build_deps(cfg, SERIES, "1")
    try:
        raw_path = deps.ws.image_path("raw", "p001")
        clean_path = deps.ws.image_path("clean", "p001")
        raw_img.save(raw_path)
        clean_img.save(clean_path)
        page = PageScript(
            page_id="p001",
            series=SERIES,
            chapter="1",
            index=0,
            mode="general",
            width=400,
            height=300,
            images={"raw": deps.ws.rel(raw_path), "clean": deps.ws.rel(clean_path)},
            blocks=[
                TextBlock(
                    id="b01",
                    order=0,
                    bbox=BBox(x1=60, y1=80, x2=340, y2=170),
                    det_class="text_free",
                    source_text="セール",
                    translation="Big Sale",
                    text_align="left",
                    rotation=12.0,
                )
            ],
        )
        deps.ws.save(page)
        out = typesetter.typeset_page(deps, page)
        assert out.blocks[0].render is not None
        rendered = np.asarray(Image.open(deps.ws.root / out.images["typeset"]))
        # Yellow pixels were drawn onto the dark poster background.
        yellow = (rendered[:, :, 0] > 180) & (rendered[:, :, 1] > 150) & (rendered[:, :, 2] < 100)
        assert int(yellow.sum()) > 20
    finally:
        deps.close()


def test_general_mode_cleaner_sends_all_regions_to_inpainter(cfg: Config):
    cfg.vision.flat_std_threshold = -1.0
    raw = np.full((200, 200, 3), 255, dtype=np.uint8)
    raw[60:100, 60:140] = 0
    block = TextBlock(id="b01", bbox=BBox(x1=50, y1=50, x2=150, y2=110), det_class="text_free")
    _, _, flat, _ = cleaner.block_mask(raw, block, cfg.vision.flat_std_threshold)
    assert flat is False


def test_layout_drift_qc_flags_drifted_and_overlapping_blocks(cfg: Config):
    cfg.typeset.match_style = True
    deps = build_deps(cfg, SERIES, "1")
    try:
        page = PageScript(
            page_id="p001",
            series=SERIES,
            chapter="1",
            index=0,
            mode="general",
            width=500,
            height=500,
            blocks=[
                TextBlock(
                    id="b01",
                    order=0,
                    bbox=BBox(x1=20, y1=20, x2=120, y2=80),
                    translation="Title",
                    render=RenderInfo(
                        font="f",
                        size=20,
                        lines=["Title"],
                        box=BBox(x1=200, y1=200, x2=300, y2=260),  # drifted away
                    ),
                ),
                TextBlock(
                    id="b02",
                    order=1,
                    bbox=BBox(x1=210, y1=210, x2=310, y2=270),
                    translation="Subtitle",
                    render=RenderInfo(
                        font="f",
                        size=20,
                        lines=["Subtitle"],
                        box=BBox(x1=210, y1=210, x2=310, y2=270),  # overlaps b01
                    ),
                ),
            ],
        )
        make = qc.TicketMaker(page, 0)
        qc.check_layout_drift(deps, page, make)
        found = [(t.block_id, t.category, t.source) for t in page.tickets]
        assert ("b01", "layout_drift", "layout_check") in found
        assert ("b02", "layout_drift", "layout_check") in found
    finally:
        deps.close()
