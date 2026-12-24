"""Regression tests for the phase 0 defects (CHECKLIST.md): D1 two regions in one bubble,
D3 an empty OCR read that dropped the bubble, D5 edits after close missing from series
memory, D6 stale page scripts after a rerun, D14 mixed line endings. No GPU, no models."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from scanlation.agents import page_reader, qc
from scanlation.config import Config
from scanlation.deps import build_deps
from scanlation.graph import apply_edits, resume_chapter, run_chapter
from scanlation.memory import SeriesMemory
from scanlation.router import FakeRouter
from scanlation.schema import BBox, Detection, TextBlock
from scanlation.vision.base import OcrResult
from scanlation.vision.ocr import SidecarOcr
from scanlation.workspace import Workspace

from .conftest import SERIES

REPO = Path(__file__).resolve().parent.parent


# ---- D14: line endings -----------------------------------------------------------------------


def test_d14_text_files_are_stored_with_lf():
    attributes = (REPO / ".gitattributes").read_text(encoding="utf-8")
    assert "* text=auto eol=lf" in attributes
    assert "*.ps1 text eol=crlf" in attributes  # Windows scripts keep CRLF
    if shutil.which("git") is None or not (REPO / ".git").exists():
        pytest.skip("not a git checkout")
    listing = subprocess.run(
        ["git", "ls-files", "--eol"], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout
    stored_crlf = [line for line in listing.splitlines() if line.startswith("i/crlf")]
    assert stored_crlf == []


# ---- D6: a rerun from scratch starts from an empty chapter ------------------------------


def test_d6_rerun_with_fewer_pages_leaves_no_stale_scripts(cfg: Config, raws: Path, tmp_path):
    first = run_chapter(cfg, SERIES, "1", str(raws))
    assert first.report is not None and first.report["pages"] == 2
    ws = Workspace(cfg.work_dir, SERIES, "1")
    calls_before = len(ws.calls_log.read_text(encoding="utf-8").splitlines())
    one_page = tmp_path / "one_page"
    one_page.mkdir()
    for item in sorted(raws.glob("001.*")):  # the page and its OCR sidecar
        shutil.copy(item, one_page / item.name)

    second = run_chapter(cfg, SERIES, "1", str(one_page))

    assert ws.page_ids() == ["p001"]
    assert not ws.image_path("typeset", "p002").exists()
    assert second.report is not None and second.report["pages"] == 1
    # the old run's calls are kept apart, so the report counts only this run
    history = list((ws.root / "history").glob("calls_*.jsonl"))
    assert len(history) == 1
    assert len(history[0].read_text(encoding="utf-8").splitlines()) == calls_before
    assert second.report["llm_calls"] < calls_before
    # and the translation memory forgot the page that is gone
    memory = SeriesMemory(ws.memory_db)
    try:
        assert {row["page_id"] for row in memory.lines() if row["chapter"] == "1"} == {"p001"}
    finally:
        memory.close()


def test_d6_reset_keeps_an_input_folder_inside_the_chapter(cfg: Config):
    ws = Workspace(cfg.work_dir, SERIES, "1")
    ws.ensure()
    keep = ws.root / "raw" / "page.png"
    Image.new("RGB", (10, 10)).save(keep)
    (ws.root / "scripts" / "p009.json").write_text("{}", encoding="utf-8")
    (ws.root / "run_settings.json").write_text("{}", encoding="utf-8")
    assert ws.reset_pages(keep=ws.root / "raw") == ["p009"]
    assert keep.exists() and (ws.root / "run_settings.json").exists()
    assert ws.page_ids() == []


# ---- D5: edits after the chapter closed reach series memory ------------------------------


def test_d5_edit_after_close_updates_memory_and_snapshot(cfg: Config, raws: Path):
    result = run_chapter(cfg, SERIES, "1", str(raws))
    assert result.report is not None
    ws = Workspace(cfg.work_dir, SERIES, "1")
    page = ws.load("p001")
    block = next(b for b in page.ordered() if b.source_text == "おはよう、ユキ！")
    deps = build_deps(cfg, SERIES, "1")
    try:
        assert apply_edits(deps, {"p001": {block.id: "Good morning, Yuki!"}}) == ["p001"]
    finally:
        deps.close()
    for path in (ws.memory_db, ws.snapshot_path):
        memory = SeriesMemory(path)
        try:
            rows = {r["source"]: r["target"] for r in memory.lines() if r["chapter"] == "1"}
        finally:
            memory.close()
        assert rows["おはよう、ユキ！"] == "Good morning, Yuki!", path


def test_d5_edits_before_close_wait_for_the_close(cfg: Config, deps, raws: Path):
    from scanlation.agents import director, page_reader, raw_prep

    ids = raw_prep.run(deps, raws)
    page_reader.run(deps, ids)
    page = deps.ws.load("p001")
    page.blocks[0].translation = "Morning!"
    deps.ws.save(page)
    assert director.record_edits(deps, [("p001", page.blocks[0].id)]) == 0
    assert deps.memory.lines() == []


# ---- D1: two text regions in one bubble ----------------------------------------------------


def test_d1_regions_in_one_bubble_become_one_block():
    bubble = BBox(x1=100, y1=100, x2=400, y2=500)
    dets = [
        Detection(label="bubble", bbox=bubble),
        # two vertical columns of one bubble: the right one is read first in Japanese
        Detection(label="text_bubble", bbox=BBox(x1=150, y1=150, x2=200, y2=450), score=0.8),
        Detection(label="text_bubble", bbox=BBox(x1=280, y1=150, x2=330, y2=420), score=0.9),
        Detection(label="text_free", bbox=BBox(x1=600, y1=600, x2=640, y2=700)),
    ]
    blocks = page_reader.build_blocks(dets, rtl=True, free_text="skip")
    assert len(blocks) == 2
    merged = next(b for b in blocks if b.bubble is not None)
    assert merged.bbox == BBox(x1=150, y1=150, x2=330, y2=450)
    assert [r.x1 for r in merged.regions] == [280, 150]  # right column first
    assert merged.det_score == 0.9
    free = next(b for b in blocks if b.bubble is None)
    assert free.regions == []
    # left to right for Korean
    korean = page_reader.build_blocks(dets, rtl=False, free_text="skip")
    assert [r.x1 for r in next(b for b in korean if b.bubble).regions] == [150, 280]


class RegionOcr:
    """Reads a fixed text for each region, keyed by its left edge."""

    def __init__(self, texts: dict[int, str]):
        self.texts = texts
        self.boxes: list[BBox] = []

    def read(self, image, bbox: BBox, *, source=None) -> OcrResult:
        self.boxes.append(bbox)
        return OcrResult(text=self.texts.get(bbox.x1, ""), conf=0.9)

    def close(self) -> None:
        return None


def test_d1_each_region_is_read_and_joined_in_reading_order():
    block = TextBlock(
        id="b01",
        bbox=BBox(x1=150, y1=150, x2=330, y2=450),
        regions=[BBox(x1=280, y1=150, x2=330, y2=420), BBox(x1=150, y1=150, x2=200, y2=450)],
    )
    ocr = RegionOcr({280: "まって．．．", 150: "アカネ先輩！"})
    image = Image.new("RGB", (500, 600), "white")
    text, conf = page_reader.read_block(ocr, image, block, Path("p.png"), "ja")
    assert text == "まって…アカネ先輩！"  # each column normalised, then joined
    assert conf == 0.9
    assert [b.x1 for b in ocr.boxes] == [280, 150]
    english, _ = page_reader.read_block(
        RegionOcr({280: "WAIT", 150: "UP!"}), image, block, Path("p.png"), "en"
    )
    assert english == "WAIT UP!"


# ---- D3: an empty OCR read keeps the bubble and asks a person ---------------------------


class MissOne(SidecarOcr):
    """The demo's ground truth, except that one bubble reads as nothing."""

    def __init__(self, missing: str):
        super().__init__()
        self.missing = missing

    def read(self, image, bbox, *, source=None) -> OcrResult:
        result = super().read(image, bbox, source=source)
        return OcrResult(text="") if result.text == self.missing else result


def test_d3_empty_read_keeps_the_bubble_and_waits_for_a_person(
    cfg: Config, raws: Path, router: FakeRouter, monkeypatch: pytest.MonkeyPatch
):
    missing = "遅刻するよ、早く！"
    # the pipeline releases and rebuilds its vision models between stages
    monkeypatch.setattr("scanlation.deps.build_ocr", lambda cfg, router: MissOne(missing))
    deps = build_deps(cfg, SERIES, "1", router=router)
    try:
        result = run_chapter(cfg, SERIES, "1", str(raws), deps=deps)
        page = deps.ws.load("p001")
        unread = page.unread()
        assert len(unread) == 1 and len(page.blocks) == 5  # the bubble was kept
        block = unread[0]
        assert block.read_flags == ["ocr_empty", "needs_human"]
        assert block.translation == ""  # the translator was never asked to invent it
        sent = [
            item["id"]
            for call in router.calls
            if call.role == "translator" and call.tag.startswith("p001")
            for item in call.payload["lines"]
        ]
        assert sent and block.id not in sent
        # paused for review with a critical ticket routed to a person, not to a fix round
        assert result.interrupt is not None
        mine = [t for t in result.interrupt["tickets"] if t["block_id"] == block.id]
        assert [(t["category"], t["severity"], t["route"]) for t in mine] == [
            ("source_text", "critical", "human")
        ]
        assert all(t["tries"] == 0 for t in mine)
        # the reviewer types the line, and the chapter closes with it typeset
        closed = resume_chapter(
            cfg,
            SERIES,
            "1",
            {"action": "edit", "edits": {"p001": {block.id: "We'll be late!"}}},
            deps=deps,
        )
        assert closed.report is not None
        typeset = deps.ws.load("p001").block(block.id)
        assert typeset is not None and typeset.render is not None
        assert closed.report["reading"]["unread_bubbles"] == 1
    finally:
        deps.close()


def test_d3_no_ticket_once_a_person_typed_the_line():
    page_block = TextBlock(id="b01", bbox=BBox(x1=0, y1=0, x2=50, y2=50), translation="Hey!")
    from scanlation.schema import PageScript

    page = PageScript(page_id="p001", series="s", chapter="1", index=0, blocks=[page_block])
    qc.check_source(page, qc.TicketMaker(page, 0))
    assert page.tickets == []
    assert page.unread() == [page_block]  # still unread: memory never stores it


# ---- D4: the cleaner keeps inside the bubble outline -----------------------------------------


def cramped_bubble(deps) -> tuple[np.ndarray, TextBlock, np.ndarray]:
    """A bubble whose text runs close to its right-hand outline: the padded text box (and
    its sampling ring) crosses the outline, which is where the old cleaner did damage (on
    this page it inpainted a rectangle and erased 103 outline pixels). Returns the page,
    the block and the glyph pixels."""
    image = Image.new("RGB", (400, 360), (150, 150, 150))  # grey art around the bubble
    draw = ImageDraw.Draw(image)
    draw.ellipse((100, 100, 300, 260), fill="white", outline="black", width=3)
    glyphs = Image.new("1", image.size, 0)
    for x in (248, 262, 276):  # three columns of "glyphs", the last 3 px from the outline
        for y in range(152, 212, 14):
            draw.rectangle((x, y, x + 6, y + 8), fill="black")
            ImageDraw.Draw(glyphs).rectangle((x, y, x + 6, y + 8), fill=1)
    image.save(deps.ws.image_path("raw", "p001"))
    block = TextBlock(
        id="b01",
        bbox=BBox(x1=244, y1=148, x2=286, y2=218),
        bubble=BBox(x1=100, y1=100, x2=301, y2=261),
    )
    return np.asarray(image), block, np.asarray(glyphs, dtype=bool)


def test_d4_cleaner_leaves_the_outline_alone(deps):
    from scanlation.agents import cleaner
    from scanlation.schema import PageScript

    raw, block, text = cramped_bubble(deps)
    page = PageScript(
        page_id="p001",
        series="s",
        chapter="1",
        index=0,
        width=400,
        height=360,
        images={"raw": "raw/p001.png"},
        blocks=[block],
    )
    out = cleaner.clean_page(deps, page)
    clean = np.asarray(Image.open(deps.ws.root / out.images["clean"]))
    assert out.blocks[0].flat_background is True  # sampled inside the bubble: white
    dark_raw = raw.max(axis=2) < 100
    outline = dark_raw & ~text
    kept = (clean.max(axis=2) < 100) & outline
    assert kept.sum() == outline.sum()  # every outline pixel survives
    assert not ((clean.max(axis=2) < 100) & text).any()  # and the text is gone


def test_d4_regions_are_masked_one_by_one(deps):
    from scanlation.agents import cleaner

    raw, block, _ = cramped_bubble(deps)
    block.regions = [BBox(x1=274, y1=148, x2=286, y2=218), BBox(x1=244, y1=148, x2=256, y2=218)]
    mask, box, _, _ = cleaner.block_mask(raw, block, 12.0)
    gap_x = 265 - box.x1  # between the two regions, beyond their padding
    assert not mask[:, gap_x].any()
    assert mask.any()


def test_d46_corners_of_the_text_box_outside_a_narrow_bubble_are_left_alone(deps):
    """OpenMantra p021 (4 Dec): a tall oval bubble on screentone, its text box wider than
    the oval at the top and bottom. The paper between the dots outside touched the text
    box, so the traced interior ran out of the bubble and the cleaner painted white wedges
    over the screentone and the outline."""
    from scanlation.agents import cleaner
    from scanlation.schema import PageScript

    image = Image.new("RGB", (300, 400), "white")
    draw = ImageDraw.Draw(image)
    for x in range(0, 300, 6):  # screentone: dots on white paper
        for y in range(0, 400, 6):
            draw.rectangle((x, y, x + 1, y + 1), fill="black")
    draw.ellipse((90, 40, 210, 360), fill="white", outline="black", width=3)
    for y in range(110, 290, 16):  # one column of "glyphs" in the middle
        draw.rectangle((144, y, 156, y + 10), fill="black")
    image.save(deps.ws.image_path("raw", "p001"))
    raw = np.asarray(image)
    block = TextBlock(
        id="b01",
        bbox=BBox(x1=100, y1=70, x2=200, y2=330),  # its corners are outside the oval
        bubble=BBox(x1=90, y1=40, x2=211, y2=361),
    )
    page = PageScript(
        page_id="p001",
        series="s",
        chapter="1",
        index=0,
        width=300,
        height=400,
        images={"raw": "raw/p001.png"},
        blocks=[block],
    )
    out = cleaner.clean_page(deps, page)
    clean = np.asarray(Image.open(deps.ws.root / out.images["clean"]))
    yy, xx = np.mgrid[0:400, 0:300]
    outside = ((xx - 150) / 62) ** 2 + ((yy - 200) / 162) ** 2 > 1  # the outline and beyond
    assert (clean[outside] == raw[outside]).all()  # nothing outside the fill changes
    middle = clean[110:290, 144:157]
    assert middle.min() > 200  # and the glyphs are gone


def test_a_flat_bubble_loses_the_glyphs_halo_too(deps):
    """Item 15 (4 Dec): JPEG raws ring around each glyph, a few levels off white and a few
    pixels out. The cleaner left those as a faint ghost of the lettering."""
    from scanlation.agents import cleaner

    image = Image.new("RGB", (400, 360), (150, 150, 150))
    draw = ImageDraw.Draw(image)
    draw.ellipse((100, 100, 300, 260), fill="white", outline="black", width=3)
    for y in range(140, 220, 20):
        draw.rectangle((190, y - 4, 214, y + 14), fill=(246, 246, 246))  # the halo
        draw.rectangle((194, y, 210, y + 10), fill="black")  # the glyph
    raw = np.asarray(image)
    block = TextBlock(
        id="b01",
        bbox=BBox(x1=192, y1=136, x2=212, y2=212),
        bubble=BBox(x1=100, y1=100, x2=301, y2=261),
    )
    mask, box, flat, background = cleaner.block_mask(raw, block, 12.0)
    assert flat
    crop = raw[box.y1 : box.y2, box.x1 : box.x2].copy()
    crop[mask > 0] = background
    assert crop.min() >= 250  # neither the glyphs nor their halo are left


# ---- D10: the numbered page -------------------------------------------------------------------


def test_d10_translator_sees_the_numbered_page(deps, raws: Path, router: FakeRouter):
    from scanlation.agents import page_reader, raw_prep, translator

    ids = raw_prep.run(deps, raws)
    page_reader.run(deps, ids)
    page = deps.ws.load("p001")
    images = translator.page_image(deps, page)
    assert images == [deps.ws.root / "overlay" / "p001.png"]
    raw = np.asarray(Image.open(deps.ws.root / page.images["raw"]).convert("RGB"))
    numbered = np.asarray(Image.open(images[0]).convert("RGB"))
    red = (numbered[..., 0] > 180) & (numbered[..., 1] < 60) & (numbered[..., 2] < 90)
    for block in page.blocks:  # each box is outlined in red, with its tag
        b = block.bbox
        assert red[max(0, b.y1 - 40) : b.y2, b.x1 : b.x2].sum() > 100
    assert not ((raw[..., 0] > 180) & (raw[..., 1] < 60)).any()  # the red is new
    translator.translate_page(deps, page)
    call = next(c for c in router.calls if c.role == "translator")
    assert call.images == 1 and "outlined in red" in call.system
    deps.cfg.pipeline.numbered_image = False
    assert translator.page_image(deps, page) == [deps.ws.root / page.images["raw"]]


# ---- D11: QC sees the typeset page too ----------------------------------------------------------


def test_d11_llm_qc_gets_the_typeset_page_as_a_second_image(cfg: Config, raws: Path, router):
    result = run_chapter(cfg, SERIES, "1", str(raws))
    assert result.report is not None
    deps = build_deps(cfg, SERIES, "1", router=router)
    try:
        page = deps.ws.load("p001")
        qc.check_llm(deps, page, qc.TicketMaker(page, 5))
        call = next(c for c in router.calls if c.role == "qc")
        assert call.images == 2 and "finished English page" in call.system
        deps.cfg.pipeline.qc_typeset_image = False
        qc.check_llm(deps, page, qc.TicketMaker(page, 6))
        assert [c.images for c in router.calls if c.role == "qc"] == [2, 1]
    finally:
        deps.close()
