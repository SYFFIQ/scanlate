"""Individual agents: raw prep, page reader, cleaner, typesetter, QC checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scanlation.agents import cleaner, page_reader, qc, raw_prep, typesetter
from scanlation.agents.typesetter import break_word, fit_text, load_font, wrap
from scanlation.config import TypesetConfig
from scanlation.demo import PAGES, make_page
from scanlation.deps import Deps
from scanlation.schema import BBox, Detection
from scanlation.vision.detector import ContourDetector

# ---- raw prep ----------------------------------------------------------------------------


def test_split_tall_strip_cuts_at_blank_rows():
    strip = Image.new("RGB", (400, 5000), "white")
    draw = ImageDraw.Draw(strip)
    for top in (100, 1300, 2700, 3900):  # four "panels" with blank gutters between them
        for y in range(top, top + 900, 6):
            draw.line((20, y, 380, y + 5), fill=(y % 200, 60, 60), width=3)
    parts = raw_prep.split_tall(strip, target=1400)
    assert len(parts) >= 3
    assert sum(p.height for p in parts) == 5000
    for part in parts[:-1]:  # every cut landed on a blank row
        assert np.asarray(part.convert("L"))[-1].std() < 3


def test_normal_page_is_not_split():
    assert len(raw_prep.split_tall(Image.new("RGB", (900, 1280)), target=1600)) == 1


def test_raw_prep_numbers_pages_in_natural_order(deps: Deps, tmp_path: Path):
    src = tmp_path / "in"
    src.mkdir()
    for name, shade in (("10.png", 10), ("2.jpg", 2), ("1.png", 1)):
        Image.new("RGB", (60, 80), (shade, shade, shade)).save(src / name)
    (src / "notes.txt").write_text("ignore me")
    assert raw_prep.run(deps, src) == ["p001", "p002", "p003"]
    first = Image.open(deps.ws.image_path("raw", "p001")).getpixel((0, 0))
    third = Image.open(deps.ws.image_path("raw", "p003")).getpixel((0, 0))
    assert first == (1, 1, 1) and third == (10, 10, 10)


# ---- page reader -------------------------------------------------------------------------


def test_contour_detector_finds_every_bubble():
    image, truth = make_page(0)
    dets = ContourDetector().detect(image)
    bubbles = [d for d in dets if d.label == "bubble"]
    texts = [d for d in dets if d.label == "text_bubble"]
    assert len(bubbles) == len(texts) == len(truth) == 5
    for item in truth:
        box = BBox(**item["bbox"])
        assert any(b.bbox.iou(box) > 0.8 for b in bubbles)


def test_reading_order_is_right_to_left_for_manga():
    boxes = [
        BBox(x1=100, y1=100, x2=200, y2=200),  # top left
        BBox(x1=600, y1=110, x2=700, y2=210),  # top right
        BBox(x1=300, y1=500, x2=400, y2=600),  # bottom
    ]
    assert page_reader.reading_order(boxes, rtl=True) == [1, 0, 2]
    assert page_reader.reading_order(boxes, rtl=False) == [0, 1, 2]


def test_build_blocks_pairs_text_with_bubble_and_skips_free_text():
    dets = [
        Detection(label="bubble", bbox=BBox(x1=0, y1=0, x2=100, y2=100)),
        Detection(label="text_bubble", bbox=BBox(x1=30, y1=30, x2=70, y2=70), score=0.9),
        Detection(label="text_bubble", bbox=BBox(x1=32, y1=30, x2=70, y2=70), score=0.5),  # dup
        Detection(label="text_free", bbox=BBox(x1=300, y1=300, x2=340, y2=380)),
    ]
    blocks = page_reader.build_blocks(dets, rtl=True, free_text="skip")
    assert len(blocks) == 2
    in_bubble = next(b for b in blocks if b.bubble is not None)
    free = next(b for b in blocks if b.bubble is None)
    assert in_bubble.kind == "dialogue" and not in_bubble.skip
    assert free.kind == "free_text" and free.skip
    assert not page_reader.build_blocks(dets, rtl=True, free_text="translate")[1].skip


def test_read_page_gets_text_from_ocr(deps: Deps, raws: Path):
    ids = raw_prep.run(deps, raws)
    page = page_reader.read_page(deps, ids[0], 0)
    assert sorted(b.source_text for b in page.blocks) == sorted(t[4] for t in PAGES[0])
    assert page.ordered()[0].source_text == "おはよう、ユキ！"  # top right first
    assert (page.width, page.height) == (900, 1280)


# ---- cleaner -----------------------------------------------------------------------------


def _dark_pixels(image: Image.Image, box: BBox) -> int:
    return int((np.asarray(image.convert("L").crop(box.as_tuple())) < 110).sum())


def test_cleaner_removes_text_and_keeps_art(deps: Deps, raws: Path):
    ids = raw_prep.run(deps, raws)
    page = cleaner.clean_page(deps, page_reader.read_page(deps, ids[0], 0))
    raw = Image.open(deps.ws.root / page.images["raw"])
    clean = Image.open(deps.ws.root / page.images["clean"])
    mask = np.asarray(Image.open(deps.ws.root / page.images["mask"]))
    for block in page.blocks:
        assert _dark_pixels(raw, block.bbox) > 50
        assert _dark_pixels(clean, block.bbox) == 0
        assert block.flat_background is True
    # nothing outside the mask changed
    changed = (np.asarray(raw) != np.asarray(clean)).any(axis=2)
    assert not (changed & (mask == 0)).any()


def test_cleaner_inpaints_text_on_art(deps: Deps, tmp_path: Path):
    from scanlation.schema import PageScript, TextBlock

    rng = np.random.default_rng(0)
    art = rng.integers(60, 200, size=(200, 200, 3), dtype=np.uint8)
    image = Image.fromarray(art)
    ImageDraw.Draw(image).text((70, 80), "SFX", fill=(0, 0, 0), font=load_font("", 36))
    image.save(deps.ws.image_path("raw", "p001"))
    block = TextBlock(
        id="b01", bbox=BBox(x1=64, y1=76, x2=150, y2=124), det_class="text_free", kind="free_text"
    )
    page = PageScript(
        page_id="p001",
        series="s",
        chapter="1",
        index=0,
        width=200,
        height=200,
        images={"raw": "raw/p001.png"},
        blocks=[block],
    )
    page = cleaner.clean_page(deps, page)
    assert page.blocks[0].flat_background is False  # went through the inpainter
    clean = np.asarray(Image.open(deps.ws.root / page.images["clean"]))
    assert (clean != art).any()


# ---- typesetter --------------------------------------------------------------------------


def test_fit_text_picks_largest_size_that_fits():
    fit = fit_text("HELLO THERE, HOW ARE YOU TODAY?", 200, 120, "", 10, 40, 1.1)
    assert not fit.overflow and 10 <= fit.size <= 40
    assert fit.width <= 200 and fit.height <= 120
    assert " ".join(fit.lines) == "HELLO THERE, HOW ARE YOU TODAY?"
    bigger_box = fit_text("HELLO THERE, HOW ARE YOU TODAY?", 400, 240, "", 10, 40, 1.1)
    assert bigger_box.size > fit.size


def test_fit_text_reports_overflow_at_min_size():
    fit = fit_text(
        "THIS SENTENCE IS FAR TOO LONG FOR SUCH A TINY BUBBLE " * 3, 60, 30, "", 10, 30, 1.1
    )
    assert fit.overflow and fit.size == 10


def test_balanced_lines_are_even():
    fit = fit_text("ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT", 260, 80, "", 20, 20, 1.1)
    widths = [load_font("", fit.size).getlength(line) for line in fit.lines]
    assert len(fit.lines) >= 2
    assert max(widths) - min(widths) < 0.5 * max(widths)


def test_long_word_is_hyphenated_only_as_last_resort():
    font = load_font("", 20)
    assert wrap("SUPERCALIFRAGILISTIC", font, 60) is None
    pieces = break_word("SUPERCALIFRAGILISTIC", font, 60)
    assert len(pieces) > 1 and all(p.endswith("-") for p in pieces[:-1])
    assert "".join(p.rstrip("-") for p in pieces) == "SUPERCALIFRAGILISTIC"


def test_char_budget_grows_with_the_box():
    cfg = TypesetConfig()
    small = typesetter.char_budget(BBox(x1=0, y1=0, x2=80, y2=60), cfg, 900)
    large = typesetter.char_budget(BBox(x1=0, y1=0, x2=240, y2=200), cfg, 900)
    assert 4 <= small < large


# ---- QC checks ---------------------------------------------------------------------------


def test_source_script_detection():
    assert qc.has_source_script("Hello 先輩", "ja")
    assert not qc.has_source_script("Hello, senpai!", "ja")
    assert qc.has_source_script("안녕", "ko")


def test_leftover_check_fires_when_cleaning_failed(deps: Deps, raws: Path):
    ids = raw_prep.run(deps, raws)
    page = page_reader.read_page(deps, ids[0], 0)
    page.images["clean"] = page.images["raw"]  # pretend the cleaner did nothing
    make = qc.TicketMaker(page, 0)
    qc.check_leftover(deps, page, make)
    assert len(page.tickets) == len(page.blocks)
    assert {t.route for t in page.tickets} == {"cleaner"}

    cleaned = cleaner.clean_page(deps, page_reader.read_page(deps, ids[0], 0))
    qc.check_leftover(deps, cleaned, qc.TicketMaker(cleaned, 0))
    assert cleaned.tickets == []


def test_glossary_and_text_checks(deps: Deps, raws: Path):
    ids = raw_prep.run(deps, raws)
    page = page_reader.read_page(deps, ids[0], 0)
    deps.memory.lock_term("ユキ", "Yuki")
    for block in page.blocks:
        block.translation = "Morning, Yukie!" if "ユキ" in block.source_text else "Fine."
    page.blocks[-1].translation = ""
    make = qc.TicketMaker(page, 0)
    qc.check_glossary(deps, page, make)
    qc.check_text(page, make)
    by_category = {t.category: t for t in page.tickets}
    assert by_category["terminology"].route == "translator"
    assert "Yuki" in (by_category["terminology"].suggestion or "")
    assert by_category["untranslated"].severity == "critical"
    assert len({t.id for t in page.tickets}) == len(page.tickets)
