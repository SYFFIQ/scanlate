"""Phase 2, the manga reader chain: one test per fallback trigger, with stand-in engines.
OCR checks, the OCR fallback (reread stage), the detector fallback and the Magi v2 adapter
(with a stand-in for the model). No GPU, no models, no network."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from scanlation.agents import page_reader, raw_prep
from scanlation.agents.director import read_stats
from scanlation.config import Config
from scanlation.deps import build_deps
from scanlation.graph import run_chapter
from scanlation.reader import fallback
from scanlation.reader.checks import check_read
from scanlation.router import FakeCall, FakeRouter
from scanlation.schema import BBox, Detection, TextBlock
from scanlation.vision.base import OcrResult
from scanlation.vision.magi import MagiV2
from scanlation.vision.ocr import SidecarOcr

from .conftest import SERIES

COLUMN = [BBox(x1=0, y1=0, x2=40, y2=200)]  # one vertical column, room for ~5 glyphs of 40 px


# ---- OCR checks: each trigger -----------------------------------------------------------------


def test_check_empty_read():
    assert check_read("", COLUMN, "ja", 40) == ["ocr_empty"]
    assert check_read("  \n ", COLUMN, "ja", 40) == ["ocr_empty"]


def test_check_no_source_script():
    assert check_read("ABC", COLUMN, "ja", 40) == ["no_source_script"]
    assert check_read("！？", COLUMN, "ja", 40) == []  # punctuation only: nothing to check
    assert check_read("まさか…", COLUMN, "ja", 40) == []
    assert check_read("ABC", COLUMN, "en", 40) == []  # no script rule for English


def test_check_repeated_character():
    assert "repeated_char" in check_read(
        "あああああああ", [BBox(x1=0, y1=0, x2=40, y2=400)], "ja", 40
    )
    assert check_read("ああああ", COLUMN, "ja", 40) == []  # a short scream is fine


def test_check_length_far_from_the_region():
    big = [BBox(x1=0, y1=0, x2=200, y2=400)]  # about 50 glyph cells
    # D25: a short read in a big region is normal in manga ("うん", "…" in a large bubble), so
    # only a read far too long for its region is flagged (Test 3 rerun: 11 of 11 short-read
    # flags were correct reads)
    assert check_read("あ", big, "ja", 40) == []
    assert check_read("…", big, "ja", 40) == []
    assert check_read("おはようございます", big, "ja", 40) == []
    many = "星" * 30  # in a column with room for 5
    assert check_read(many, COLUMN, "ja", 40) == ["repeated_char", "length_mismatch"]
    assert check_read("あ", big, "ja", 0) == []  # no glyph size: no length check


# ---- OCR fallback: the reread stage -------------------------------------------------------------


class Garbled(SidecarOcr):
    """The demo truth, except one bubble is read as Latin noise or as nothing."""

    def __init__(self, target: str, reply: str):
        super().__init__()
        self.target, self.reply = target, reply

    def read(self, image, bbox, *, source=None) -> OcrResult:
        result = super().read(image, bbox, source=source)
        return OcrResult(text=self.reply) if result.text == self.target else result


def vlm(reply: str):
    def handler(call: FakeCall) -> dict:
        return {"text": reply}

    return handler


def setup_reread(cfg: Config, raws: Path, router: FakeRouter, monkeypatch, first: str, second: str):
    target = "遅刻するよ、早く！"
    cfg.vision.ocr_fallback = "vlm"
    monkeypatch.setattr("scanlation.deps.build_ocr", lambda cfg, router: Garbled(target, first))
    router.handlers["ocr"] = vlm(second)
    deps = build_deps(cfg, SERIES, "1", router=router)
    ids = raw_prep.run(deps, raws)
    page_reader.run(deps, ids)
    block = next(b for b in deps.ws.load("p001").blocks if b.read_flags)
    return deps, ids, block.id


def test_reread_fixes_an_empty_read(cfg, raws, router, monkeypatch):
    deps, ids, bid = setup_reread(cfg, raws, router, monkeypatch, "", "遅刻するよ、早く！")
    try:
        assert deps.ws.load("p001").block(bid).read_flags == ["ocr_empty"]  # type: ignore[union-attr]
        assert fallback.run(deps, ids) == 1
        block = deps.ws.load("p001").block(bid)
        assert block is not None
        assert block.source_text == "遅刻するよ、早く！" and block.read_flags == []
        assert block.ocr_engine == "vlm"
        assert block.read_log == ["sidecar: ocr_empty", "vlm: ok"]
        call = next(c for c in router.calls if c.role == "ocr")
        assert call.tag == "p001:ocr" and call.images == 1
    finally:
        deps.close()


def test_reread_agreement_clears_a_false_alarm(cfg, raws, router, monkeypatch):
    deps, ids, bid = setup_reread(cfg, raws, router, monkeypatch, "OK!", "ＯＫ！")
    try:
        fallback.run(deps, ids)
        block = deps.ws.load("p001").block(bid)
        assert block is not None
        assert block.source_text == "OK!" and block.read_flags == []  # both engines agree
        assert block.ocr_engine == "sidecar"
    finally:
        deps.close()


def test_reread_disagreement_goes_to_a_person(cfg, raws, router, monkeypatch):
    deps, ids, bid = setup_reread(cfg, raws, router, monkeypatch, "XQZW", "VVKK")
    try:
        fallback.run(deps, ids)
        block = deps.ws.load("p001").block(bid)
        assert block is not None
        assert block.source_text == "XQZW" and block.read_flags == ["no_source_script"]
        from scanlation.agents import qc
        from scanlation.schema import PageScript

        page = deps.ws.load("p001")
        assert isinstance(page, PageScript)
        qc.check_source(page, qc.TicketMaker(page, 0))
        ticket = next(t for t in page.tickets if t.block_id == bid)
        assert (ticket.category, ticket.severity, ticket.route) == ("source_text", "major", "human")
    finally:
        deps.close()


def test_reread_that_reads_nothing_marks_needs_human(cfg, raws, router, monkeypatch):
    deps, ids, bid = setup_reread(cfg, raws, router, monkeypatch, "", "")
    try:
        fallback.run(deps, ids)
        block = deps.ws.load("p001").block(bid)
        assert block is not None and block.read_flags == ["ocr_empty", "needs_human"]
    finally:
        deps.close()


def test_reread_is_off_by_default(cfg, raws, router, monkeypatch):
    monkeypatch.setattr(
        "scanlation.deps.build_ocr", lambda cfg, router: Garbled("遅刻するよ、早く！", "")
    )
    result = run_chapter(
        cfg, SERIES, "1", str(raws), deps=build_deps(cfg, SERIES, "1", router=router)
    )
    assert router.count("ocr") == 0
    assert result.waiting  # the unread bubble waits for a person (D3)


def test_a_full_run_with_the_fallback_reports_its_rate(cfg, raws, router, monkeypatch):
    cfg.vision.ocr_fallback = "vlm"
    monkeypatch.setattr(
        "scanlation.deps.build_ocr", lambda cfg, router: Garbled("遅刻するよ、早く！", "")
    )
    router.handlers["ocr"] = vlm("遅刻するよ、早く！")
    deps = build_deps(cfg, SERIES, "1", router=router)
    try:
        result = run_chapter(cfg, SERIES, "1", str(raws), deps=deps)
    finally:
        deps.close()
    assert result.report is not None  # the fallback read it, so the chapter closed
    reading = result.report["reading"]
    assert reading["ocr_flagged"] == {"ocr_empty": 1}
    assert reading["ocr_fallback_reads"] == 1 and reading["unread_bubbles"] == 0


def test_read_stats_counts_each_step():
    blocks = [
        TextBlock(
            id="b01",
            bbox=BBox(x1=0, y1=0, x2=1, y2=1),
            source_text="あ",
            read_log=["manga_ocr: ok"],
        ),
        TextBlock(
            id="b02",
            bbox=BBox(x1=0, y1=0, x2=1, y2=1),
            source_text="い",
            read_log=["detected by magi", "manga_ocr: ocr_empty", "vlm: ok"],
            speaker="#1",
        ),
    ]
    stats = read_stats(blocks)
    assert stats["ocr_flagged"] == {"ocr_empty": 1}
    assert stats["ocr_fallback_reads"] == 1 and stats["ocr_fallback_rate"] == 0.5
    assert stats["fallback_detector_blocks"] == 1 and stats["speakers_linked"] == 1


# ---- detector fallback ------------------------------------------------------------------------


def test_detector_fallback_triggers():
    bubble = Detection(label="bubble", bbox=BBox(x1=0, y1=0, x2=100, y2=100))
    text = Detection(label="text_bubble", bbox=BBox(x1=30, y1=30, x2=60, y2=70))
    assert page_reader.needs_more_text([])  # nothing found
    assert page_reader.needs_more_text([bubble])  # a bubble with no text in it
    assert not page_reader.needs_more_text([bubble, text])


def test_detector_fallback_adds_only_what_was_missed():
    bubbles = [
        Detection(label="bubble", bbox=BBox(x1=0, y1=0, x2=100, y2=100)),
        Detection(label="bubble", bbox=BBox(x1=200, y1=0, x2=300, y2=100)),
    ]
    found = Detection(label="text_bubble", bbox=BBox(x1=30, y1=30, x2=60, y2=70))
    extra = [
        Detection(label="text_bubble", bbox=BBox(x1=32, y1=30, x2=62, y2=70)),  # same text
        Detection(label="text_free", bbox=BBox(x1=230, y1=30, x2=260, y2=70)),  # the missed one
    ]
    dets = page_reader.add_fallback_texts([*bubbles, found], extra, "magi")
    added = dets[3:]
    assert len(added) == 1
    assert added[0].label == "text_bubble" and added[0].source == "magi"  # it sits in a bubble
    blocks = page_reader.build_blocks(dets, rtl=True, free_text="skip")
    assert sorted(b.read_log[:1] == ["detected by magi"] for b in blocks) == [False, True]


# ---- Magi v2 adapter, with a stand-in model ---------------------------------------------------


class FakeMagi:
    """Answers like `predict_detections_and_associations` (boxes in page pixels)."""

    def __init__(self):
        self.calls = 0

    def predict_detections_and_associations(self, images):
        self.calls += 1
        return [
            {
                "panels": [[300, 0, 600, 400], [0, 0, 300, 400]],  # manga order: right first
                "texts": [[400, 50, 450, 200], [100, 60, 150, 220], [500, 300, 560, 320]],
                "characters": [[350, 100, 450, 380], [50, 100, 150, 380]],
                "tails": [],
                "text_character_associations": [[0, 0], [1, 1]],
                "text_tail_associations": [],
                "character_cluster_labels": [0, 1],
                "is_essential_text": [True, True, False],
            }
        ]

    def assign_names_to_characters(self, images, characters, bank, clusters):
        return ["Rudo", "Other"]


@pytest.fixture
def page_image() -> Image.Image:
    image = Image.new("RGB", (600, 400), "white")
    ImageDraw.Draw(image).line((300, 0, 300, 400), fill="black", width=4)
    return image


def test_magi_panels_texts_and_speakers(page_image: Image.Image):
    model = FakeMagi()
    magi = MagiV2(model=model)
    assert magi.detect_panels(page_image, rtl=True) == [
        BBox(x1=300, y1=0, x2=600, y2=400),
        BBox(x1=0, y1=0, x2=300, y2=400),
    ]
    assert magi.detect_panels(page_image, rtl=False)[0].x1 == 0  # re-sorted left to right
    dets = magi.detect(page_image)
    assert [d.label for d in dets] == ["text_bubble", "text_bubble", "text_free"]
    ours = [
        BBox(x1=398, y1=48, x2=452, y2=205),
        BBox(x1=100, y1=60, x2=150, y2=220),
        BBox(x1=0, y1=380, x2=20, y2=399),
    ]
    assert magi.speakers(page_image, ours) == ["#1", "#2", None]  # no bank: page-local labels
    assert model.calls == 1  # one prediction answered all three steps


def test_magi_names_speakers_from_a_character_bank(page_image: Image.Image, tmp_path: Path):
    bank = tmp_path / "bank"
    bank.mkdir()
    Image.new("RGB", (32, 32), "grey").save(bank / "Rudo.png")
    Image.new("RGB", (32, 32), "grey").save(bank / "Engine.png")
    magi = MagiV2(character_bank=str(bank), model=FakeMagi())
    assert magi.bank is not None and magi.bank["names"] == ["Engine", "Rudo"]
    ours = [BBox(x1=400, y1=50, x2=450, y2=200), BBox(x1=100, y1=60, x2=150, y2=220)]
    assert magi.speakers(page_image, ours) == ["Rudo", "#2"]  # "Other" keeps its label


def test_magi_speakers_reach_the_page_script_and_the_translator(cfg, raws, router, monkeypatch):
    class DemoMagi(FakeMagi):
        """Links every demo bubble on the right half of the page to one character."""

        def predict_detections_and_associations(self, images):
            return [
                {
                    "panels": [],
                    "texts": [[555, 75, 825, 305]],  # the first demo bubble
                    "characters": [[600, 300, 800, 500]],
                    "text_character_associations": [[0, 0]],
                    "character_cluster_labels": [0],
                    "is_essential_text": [True],
                }
            ]

    cfg.vision.speakers = "magi"
    monkeypatch.setattr("scanlation.deps.build_magi", lambda cfg, log: MagiV2(model=DemoMagi()))
    deps = build_deps(cfg, SERIES, "1", router=router)
    try:
        ids = raw_prep.run(deps, raws)
        page_reader.run(deps, ids)
        page = deps.ws.load("p001")
        first = page.ordered()[0]
        assert first.source_text == "おはよう、ユキ！" and first.speaker == "#1"
        from scanlation.agents import translator

        translator.translate_page(deps, page)
        prompt = next(c.user for c in router.calls if c.role == "translator")
        assert "speaker #1" in prompt
    finally:
        deps.close()


def test_a_runaway_read_is_flagged_whatever_the_box_d45():
    # p164's recap box: small type in a big box, so capacity is large, but no bubble line
    # runs to 141 characters. manga-ocr kept going and the translator invented a synopsis.
    runaway = "現実の手の取りにはタクト治れたスコミュニケーションについていただけ" * 4
    big_box = [BBox(x1=0, y1=0, x2=385, y2=184)]
    assert check_read(runaway, big_box, "ja", 10, "manga_ocr") == ["length_mismatch"]
    # the longest right reads seen (46 characters) pass, and the cap is Japanese only
    long_line = (
        "イヤになっちゃうよね見たくなくても"
        "ここで生活してたら誰かの処刑を見なくちゃいけないなんてさ…"
    )
    assert check_read(long_line, big_box, "ja", 10, "manga_ocr") == []
    assert check_read("가나다라마바사아자차" * 12, big_box, "ko", 10, "manga_ocr") == []


def test_a_long_vlm_reread_of_a_recap_box_is_kept_d45():
    # 4 Dec, p164 with the OCR fallback on: the VLM read the recap box right (a
    # 170-character synopsis), the 80-character cap flagged it too, and the fallback
    # kept manga-ocr's nonsense. The cap is for manga-ocr's runaway decoder only.
    synopsis = (
        "犯罪者の子孫・ルドはレグトに拾われ、スラム街で育てられていた。"
        "だがある日、レグト殺しの無実の罪を着せられ『奈落』へと落とされてしまう。"
        "そこで出会ったエンジニアから、元いた世界が『天界』で、"
        "今いる奈落が『下界』であることを知らされる。"
    )
    box = [BBox(x1=0, y1=0, x2=385, y2=184)]
    assert check_read(synopsis, box, "ja", 10, "vlm") == []
    assert check_read(synopsis, box, "ja", 10, "manga_ocr") == ["length_mismatch"]
    # still held to the region's size: far too much text for a small box
    small = [BBox(x1=0, y1=0, x2=40, y2=40)]
    assert check_read(synopsis, small, "ja", 10, "vlm") == ["length_mismatch"]


def test_vlm_ocr_strips_leading_furigana_list_and_asks_away_furigana_d51(router: FakeRouter):
    from scanlation.vision.ocr import VlmOcr, strip_furigana_prefix

    # D51 (p164 recap box): VLM returned 9 short hiragana furigana lines before the kanji body.
    with_furigana = (
        "はなしじゅん\nししょう\nひがけ\nりょうき\n"
        "「犯罪者の子孫・ルドはレグトに拾われ、スラム街で育てられていた。」"
    )
    assert strip_furigana_prefix(with_furigana, "ja") == (
        "「犯罪者の子孫・ルドはレグトに拾われ、スラム街で育てられていた。」"
    )
    # Normal Japanese dialogue without a multi-line furigana prefix is untouched.
    assert strip_furigana_prefix("ちょっと\n待って！", "ja") == "ちょっと\n待って！"
    assert strip_furigana_prefix("ほんとうに\nありがとう", "ja") == "ほんとうに\nありがとう"
    assert strip_furigana_prefix(with_furigana, "ko") == with_furigana

    router.handlers["ocr"] = vlm(with_furigana)
    img = Image.new("RGB", (200, 200), "white")
    ocr = VlmOcr(router, "ja")
    result = ocr.read(img, BBox(x1=10, y1=10, x2=180, y2=180))
    assert result.text == "「犯罪者の子孫・ルドはレグトに拾われ、スラム街で育てられていた。」"
    assert "furigana" in router.calls[-1].system.lower()
