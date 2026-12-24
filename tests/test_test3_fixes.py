"""Regression tests for the defects found on the first real chapter (Test 3, RTX 3080):
D17 QC that never converges, D18 swapped bubbles, D19 margin text, D20 a sound effect
read as dialogue, D21 ellipses read as colons, D22 one term with two translations,
D23 too few panels. The rerun on 2 Dec added D24 to D27 (QC read the page left to right,
OCR length false alarms, interjections as names, one-character glossary terms). The fresh
rerun from an empty memory reopened D22 and added D28 (a ticket that would rename a glossary
term blocked the run). Each test uses the case that was seen on the real pages."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from scanlation.agents import page_reader, qc, translator
from scanlation.config import VisionConfig
from scanlation.deps import Deps
from scanlation.router import FakeCall
from scanlation.schema import BBox, PageScript, TextBlock, Ticket
from scanlation.textrules import (
    is_margin_text,
    normalize_source,
    plausible_term,
    same_text,
    symbol_line,
    tidy_translation,
)
from scanlation.vision.panels import XYCutPanels, gutter_panels, ink_mask, order_boxes


def make_page(blocks: list[TextBlock], page_id: str = "p001") -> PageScript:
    return PageScript(
        page_id=page_id,
        series="Test Series",
        chapter="1",
        index=0,
        width=1115,
        height=1600,
        images={"raw": "raw/p001.png"},
        blocks=blocks,
    )


def block(block_id: str, source: str, translation: str = "", **kwargs) -> TextBlock:
    box = kwargs.pop("bbox", BBox(x1=100, y1=100, x2=160, y2=300))
    return TextBlock(
        id=block_id,
        order=int(block_id[1:]),
        bbox=box,
        source_text=source,
        translation=translation,
        **kwargs,
    )


# ---- D21: ellipses -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ocr", "vertical", "fixed"),
    [
        ("「人間」に対しても：", True, "「人間」に対しても…"),  # p006
        ("〝族民〟よ：：", True, "〝族民〟よ…"),  # p018
        ("どうせまた〝族民〟が：", False, "どうせまた〝族民〟が…"),  # trailing, any layout
        ("まさか．．．", True, "まさか…"),
        ("．．．．．．", True, "…"),
        ("Ｔｗｉｔｔｅｒ：＠ＶＲ＿ＷＲＡＮＡ", False, "Ｔｗｉｔｔｅｒ：＠ＶＲ＿ＷＲＡＮＡ"),
        ("ルド・アーネスト", True, "ルド・アーネスト"),  # a single middle dot stays
    ],
)
def test_ocr_ellipses_are_repaired(ocr: str, vertical: bool, fixed: str):
    assert normalize_source(ocr, "ja", vertical) == fixed


def test_korean_text_is_left_alone():
    assert normalize_source("뭐야：", "ko", True) == "뭐야："


def test_a_trailing_colon_in_the_translation_becomes_an_ellipsis():
    assert tidy_translation("どうせまた〝族民〟が：", "They're the tribesfolk again:") == (
        "They're the tribesfolk again..."
    )
    assert tidy_translation("報告：", "Report:") == "Report..."
    assert tidy_translation("こう言った", "He said:") == "He said:"  # source does not trail off


# ---- D18: punctuation-only lines and swapped bubbles ---------------------------------------


def test_symbol_lines_are_rendered_without_a_model():
    assert symbol_line("！") == "!"
    assert symbol_line("！？") == "!?"
    assert symbol_line("…") == "..."
    assert symbol_line("．．．．．．") == "..."
    assert symbol_line("まさか…") is None
    assert symbol_line("ッ…！") is None  # a grunt is a word


def test_punctuation_bubble_is_not_sent_to_the_translator(deps: Deps):
    page = make_page([block("b01", "！"), block("b02", "まさか…")])
    deps.ws.save(page)
    Image.new("RGB", (1115, 1600), "white").save(deps.ws.root / "raw" / "p001.png")
    seen: list[list[str]] = []

    def translate(call: FakeCall):
        ids = [item["id"] for item in call.payload["lines"]]
        seen.append(ids)
        # the model answers for both ids, swapped, as it did on page 9
        return {
            "lines": [
                {"id": "b01", "translation": "...no way..."},
                {"id": "b02", "translation": "No way..."},
            ],
            "new_terms": [],
        }

    deps.router.handlers["translator"] = translate  # type: ignore[attr-defined]
    out = translator.translate_page(deps, page)
    assert seen == [["b02"]]
    assert out.block("b01").translation == "!"  # type: ignore[union-attr]
    assert out.block("b02").translation == "No way..."  # type: ignore[union-attr]


def test_a_wordless_translation_of_a_wordy_line_is_ticketed():
    page = make_page([block("b01", "まさか…", "!?"), block("b02", "ぐっ", "!")])
    make = qc.TicketMaker(page, 0)
    qc.check_text(page, make)
    by_block = {t.block_id: t for t in page.tickets}
    assert by_block["b01"].category == "omission" and by_block["b01"].severity == "major"
    assert by_block["b02"].severity == "minor"  # a grunt may well be just "!"


# ---- D17: QC that converges -------------------------------------------------------------


def llm_ticket(block_id: str, text: str, status: str = "open", severity: str = "major"):
    return Ticket(
        id=f"t-{block_id}-{status}",
        page_id="p001",
        block_id=block_id,
        category="fluency",
        severity=severity,  # type: ignore[arg-type]
        message="A bit stiff.",
        source="llm",
        status=status,  # type: ignore[arg-type]
        text=text,
    )


def test_unchanged_line_keeps_its_ticket_and_a_changed_one_closes_it():
    page = make_page([block("b01", "いたぞ！！", "There you are!!"), block("b02", "うん", "Yeah.")])
    page.tickets = [
        llm_ticket("b01", "I'm here!!"),  # the fix changed the line
        llm_ticket("b02", "Yeah.", severity="minor"),  # nobody touched it
        Ticket(
            id="t3",
            page_id="p001",
            block_id="b02",
            category="overflow",
            message="x",
            source="overflow_check",
            text="Yeah.",
        ),
    ]
    qc.settle_tickets(page)
    assert [t.status for t in page.tickets] == ["addressed", "open", "addressed"]


def qc_deps(deps: Deps, issues: list[dict]) -> list[FakeCall]:
    calls: list[FakeCall] = []

    def review(call: FakeCall):
        calls.append(call)
        return {"issues": issues}

    deps.router.handlers["qc"] = review  # type: ignore[attr-defined]
    deps.cfg.pipeline.use_image = False
    return calls


def test_reviewer_sees_only_typeset_lines_with_words(deps: Deps):
    page = make_page(
        [
            block("b01", "新連載「ガチアクタ」", "New series: Gachiakta", skip=True),
            block("b02", "！", "!"),
            block("b03", "貴様何者だ！！", "Who are you!!"),
        ]
    )
    calls = qc_deps(
        deps,
        [
            {"block_id": "b01", "severity": "major", "message": "Title is misspelled."},
            {"block_id": "b03", "severity": "minor", "message": "Plain.", "suggestion": "x"},
        ],
    )
    qc.check_llm(deps, page, qc.TicketMaker(page, 0))
    assert [item["id"] for item in calls[0].payload["lines"]] == ["b03"]
    assert [t.block_id for t in page.tickets] == ["b03"]  # promo text is not reviewed


def test_repeats_suggestions_equal_to_the_line_and_revised_lines(deps: Deps):
    page = make_page(
        [
            block("b01", "大人しく捕まれ！！", "Surrender quietly!!"),
            block("b02", "ひっゴミが！！", "Hih— trash!!"),
            block("b03", "そういうことで、", "So,"),
        ]
    )
    page.tickets = [
        llm_ticket("b01", "Surrender!", status="addressed"),  # b01 was revised once
        llm_ticket("b03", "So,", severity="minor"),  # raised before, line unchanged
    ]
    qc_deps(
        deps,
        [
            {"block_id": "b01", "severity": "major", "message": "Stiff.", "suggestion": "Give up!"},
            {"block_id": "b02", "severity": "major", "message": "Hm.", "suggestion": "Hih— trash!"},
            {"block_id": "b03", "severity": "minor", "message": "Abrupt.", "suggestion": "So..."},
        ],
    )
    qc.check_llm(deps, page, qc.TicketMaker(page, 1))
    new = [t for t in page.tickets if t.round == 1]
    assert [(t.block_id, t.severity) for t in new] == [("b01", "minor")]


def test_critical_findings_still_reopen_a_revised_line(deps: Deps):
    page = make_page([block("b01", "なっ…", "Natsu...")])
    page.tickets = [llm_ticket("b01", "Natsu", status="addressed")]
    qc_deps(deps, [{"block_id": "b01", "severity": "critical", "message": "Not a name."}])
    qc.check_llm(deps, page, qc.TicketMaker(page, 1))
    assert page.tickets[-1].severity == "critical"


# ---- D19 / D22: glossary terms ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("term", "translation", "ok"),
    [
        ("ゴミ場荒らし", "trash thief", True),
        ("族民", "tribesfolk", True),
        ("廃棄物集積所", "Waste Collection Facility", True),
        ("ルド・アーネスト", "Rudo Arnest", True),
        ("なっ．．", "Natsu...", False),  # an interjection, which then blocked the QC fix
        ("カン", "Kan!", False),  # a sound effect
        ("貴様", "you (insulting)", False),  # a gloss, not something to letter
        ("何者だ", "who are you", False),  # a phrase
        ("自分の価値は", "your value is", False),
        ("この手で決める", "decided by this hand", False),
        ("関係者以外立ち入り禁止", "no unauthorized personnel allowed", False),
        ("Seiha Ruri", "Seiha Ruri", False),  # not a source-language term
    ],
)
def test_only_real_terms_go_into_the_glossary(term: str, translation: str, ok: bool):
    assert plausible_term(term, translation, "ja") is ok


def test_junk_proposed_terms_are_ignored_by_prompts_and_locking(deps: Deps):
    deps.memory.ensure_series("Test Series", "ja", "en")
    deps.memory.propose_term("なっ．．", "Natsu...", "name")
    deps.memory.propose_term("ゴミ場荒らし", "trash thief")
    deps.memory.bump_seen("なっ．． ゴミ場荒らし")
    deps.memory.bump_seen("なっ．． ゴミ場荒らし")
    found = deps.memory.retrieve("なっ．．ゴミ場荒らし")
    assert [e.term for e in found.proposed] == ["ゴミ場荒らし"]
    assert [e.term for e in deps.memory.lock_candidates(2)] == ["ゴミ場荒らし"]


def test_a_fix_may_not_rename_a_term(deps: Deps):
    deps.memory.ensure_series("Test Series", "ja", "en")
    deps.memory.propose_term("ゴミ場荒らし", "trash thief")
    page = make_page(
        [block("b01", "絶対にあの”ゴミ場荒らし”を探し出せ！！", "Find that trash thief!!")]
    )
    page.block("b01").translation = "Find that trash-yard vandal!!"  # type: ignore[union-attr]
    restored = translator.keep_terms(deps, page, {"b01": "Find that trash thief!!"})
    assert restored == ["b01"]
    assert page.block("b01").translation == "Find that trash thief!!"  # type: ignore[union-attr]


def test_new_terms_must_come_from_a_typeset_line(deps: Deps):
    from scanlation.schema import NewTerm, TranslationOut

    page = make_page(
        [
            block("b01", "新連載「ガチアクタ」", skip=True),  # margin promo text
            block("b02", "貴様！！報告にあった«ゴミ場荒らし〟か！！"),
        ]
    )
    out = TranslationOut(
        new_terms=[
            NewTerm(term="ガチアクタ", translation="Gachiakta", type="title"),
            NewTerm(term="ゴミ場荒らし", translation="trash thief"),
            NewTerm(term="Seiha Ruri", translation="Seiha Ruri", type="name"),
        ]
    )
    translator.apply(deps, page, out, first_pass=True, allowed=set())
    assert [e.term for e in deps.memory.glossary()] == ["ゴミ場荒らし"]


# ---- D19 / D20: margin text and sound effects ------------------------------------------------


def test_margin_strips_are_found():
    assert is_margin_text(BBox(x1=14, y1=44, x2=85, y2=1587), 1115, 1600)  # p001 left edge
    assert is_margin_text(BBox(x1=15, y1=3, x2=1003, y2=157), 1115, 1600)  # p001 top banner
    assert not is_margin_text(BBox(x1=21, y1=501, x2=258, y2=731), 1115, 1600)  # a bubble


def draw_page_with_sfx() -> tuple[Image.Image, BBox, BBox]:
    """A white bubble with small dialogue glyphs, and a white burst with two huge SFX
    glyphs (the カチッ case on page 9)."""
    image = Image.new("RGB", (1115, 1600), (120, 120, 120))
    draw = ImageDraw.Draw(image)
    draw.ellipse((100, 100, 400, 500), fill="white", outline="black", width=4)
    dialogue = BBox(x1=200, y1=180, x2=300, y2=420)
    for col in range(3):
        for row in range(7):
            x, y = 210 + col * 32, 190 + row * 32
            draw.rectangle((x, y, x + 22, y + 22), outline="black", width=3)
    draw.rectangle((600, 900, 1000, 1400), fill="white")
    sfx = BBox(x1=650, y1=950, x2=950, y2=1350)
    draw.rectangle((660, 960, 800, 1130), outline="black", width=12)
    draw.rectangle((700, 1170, 900, 1330), outline="black", width=12)
    return image, dialogue, sfx


def test_huge_glyphs_in_a_bubble_are_a_sound_effect_left_in_the_art():
    image, dialogue, sfx = draw_page_with_sfx()
    blocks = [
        block("b01", "", bbox=dialogue, bubble=BBox(x1=100, y1=100, x2=400, y2=500)),
        block("b02", "", bbox=sfx, bubble=BBox(x1=600, y1=900, x2=1000, y2=1400)),
        block(
            "b03",
            "",
            bbox=BBox(x1=14, y1=44, x2=85, y2=1587),
            det_class="text_free",
            kind="free_text",
        ),
    ]
    page_reader.classify_blocks(blocks, image, VisionConfig(free_text="translate"))
    talk, bang, margin = blocks
    assert talk.kind == "dialogue" and not talk.skip and talk.bubble is not None
    assert bang.kind == "sfx" and bang.bubble is None and not bang.skip  # free_text: translate
    assert margin.kind == "sign" and margin.skip  # margin text is never typeset

    again = block("b02", "", bbox=sfx, bubble=BBox(x1=600, y1=900, x2=1000, y2=1400))
    page_reader.classify_blocks([again], image, VisionConfig(free_text="skip"))
    assert again.kind == "sfx" and again.skip


def test_sfx_check_can_be_turned_off():
    image, _, sfx = draw_page_with_sfx()
    b = block("b01", "", bbox=sfx, bubble=BBox(x1=600, y1=900, x2=1000, y2=1400))
    page_reader.classify_blocks([b], image, VisionConfig(sfx_glyph_ratio=0))
    assert b.kind == "dialogue"


# ---- D23: panels ---------------------------------------------------------------------------


def draw_bleeding_page() -> Image.Image:
    """Five panels: a top strip, a tall left panel and two stacked on the right, and a
    bottom strip. Art crosses the gutter under the top strip and a margin note runs down
    the whole page, so there is no straight blank line across the page anywhere."""
    image = Image.new("RGB", (1000, 1500), "white")
    draw = ImageDraw.Draw(image)
    for box in (
        (40, 40, 960, 400),  # top
        (520, 440, 960, 760),  # right, upper
        (520, 800, 960, 1100),  # right, lower
        (40, 440, 480, 1100),  # left, tall
        (40, 1140, 960, 1460),  # bottom
    ):
        draw.rectangle(box, outline="black", width=6)
        draw.line((box[0], box[1], box[2], box[3]), fill="black", width=3)  # some "art"
    draw.rectangle((600, 380, 640, 470), fill="black")  # art bleeding across the gutter
    draw.rectangle((4, 20, 20, 1480), fill="black")  # margin text strip
    draw.rectangle((980, 20, 996, 1480), fill="black")
    return image


def test_gutter_fill_finds_panels_that_xy_cut_merges():
    image = draw_bleeding_page()
    assert len(XYCutPanels(gutter_fill=False).detect_panels(image)) < 5
    panels = XYCutPanels().detect_panels(image, rtl=True)
    # the bleed merges the top strip with the panel under it into one L shape; the other
    # three are found, and read right column first
    assert [(p.x1 // 10, p.y1 // 10) for p in panels] == [(3, 3), (51, 79), (3, 43), (3, 113)]


def test_box_order_reads_right_column_first_for_manga():
    boxes = [
        BBox(x1=40, y1=40, x2=960, y2=400),
        BBox(x1=40, y1=440, x2=480, y2=1100),  # left, tall
        BBox(x1=520, y1=440, x2=960, y2=760),  # right, upper
        BBox(x1=520, y1=800, x2=960, y2=1100),  # right, lower
        BBox(x1=40, y1=1140, x2=960, y2=1460),
    ]
    assert order_boxes(boxes, rtl=True) == [0, 2, 3, 1, 4]
    assert order_boxes(boxes, rtl=False) == [0, 1, 2, 3, 4]


def test_slanted_border_overlap_does_not_merge_rows():
    boxes = [BBox(x1=0, y1=423, x2=1069, y2=1267), BBox(x1=121, y1=1230, x2=1066, y2=1600)]
    assert order_boxes(boxes, rtl=True) == [0, 1]  # p012: 37 px of overlap


def test_gutter_fill_ignores_blank_pages_and_small_fragments():
    blank = Image.new("RGB", (400, 600), "white")
    assert gutter_panels(ink_mask(blank)) == []
    speck = blank.copy()
    ImageDraw.Draw(speck).rectangle((100, 100, 130, 130), fill="black")
    assert gutter_panels(ink_mask(speck)) == []


def test_same_text_ignores_case_and_punctuation():
    assert same_text("Hih— trash!!", "hih trash!")
    assert not same_text("There you are!!", "I'm here!!")


def test_page_reader_blanks_margin_text_before_finding_panels(tmp_path: Path):
    image = draw_bleeding_page()
    from scanlation.schema import Detection

    dets = [Detection(label="text_free", bbox=BBox(x1=2, y1=18, x2=22, y2=1482))]
    boxes = page_reader.margin_boxes(dets, image.width, image.height)
    assert boxes == [dets[0].bbox]
    cleaned = page_reader.without_boxes(image, boxes)
    assert cleaned.getpixel((10, 700)) == (255, 255, 255)


# ---- Test 3 rerun (2 Dec): D24 to D27, what the fixed run still got wrong ---------------------


def test_japanese_notes_give_reading_order_and_interjections():
    """D24 (reading order for QC) and D26 (interjections, -chan nouns)."""
    from scanlation import prompts

    note = prompts.source_notes("ja")
    assert "right to left" in note  # QC called p001's correctly placed boxes swapped
    assert "なっ" in note and "never a name" in note  # "なっ…" => "Natsu..."
    assert "ねこちゃん" in note  # "次はねこちゃんがいいなあ" => "Next is Nekochan!"
    assert "left to right" in prompts.source_notes("ko")  # Korean keeps its own direction


def test_qc_is_told_the_reading_direction(deps: Deps):
    """D24: QC called p001's correctly placed narration boxes swapped."""
    page = make_page(
        [
            block("b01", "大事に扱ってきた「物」には", "Things we've treated with care"),
            block("b02", "〝魂〟が宿ると言う", "are said to house a soul."),
        ]
    )
    calls = qc_deps(deps, [])
    qc.check_llm(deps, page, qc.TicketMaker(page, 0))
    assert "right to left" in calls[0].system


@pytest.mark.parametrize(
    ("text", "width", "height"),
    [
        ("…", 100, 173),  # p010 b02: 1 character, room for about 173
        ("うん", 31, 50),  # p004 b12: room for about 15
        ("まさか…", 58, 59),  # p009 b02: room for about 34
        ("…くそったれが", 60, 70),  # p014 b03: room for about 42
    ],
)
def test_short_correct_reads_in_big_bubbles_are_not_flagged(text: str, width: int, height: int):
    """D25: the too-short length rule flagged 11 correct reads."""
    from scanlation.reader.checks import check_read

    assert check_read(text, [BBox(x1=0, y1=0, x2=width, y2=height)], "ja", 10) == []


@pytest.mark.parametrize(
    ("term", "translation", "kind", "ok"),
    [
        ("物", "things", "term", False),  # an everyday word, and it matches inside 汚物
        ("魂", "soul", "term", False),
        ("凛", "Rin", "name", True),  # a one-kanji given name is still a term
        ("ルド", "Rudo", "name", True),
        ("族民", "tribesfolk", "term", True),
    ],
)
def test_one_character_terms_only_as_names(term: str, translation: str, kind: str, ok: bool):
    """D27: everyday one-character words proposed as glossary terms."""
    assert plausible_term(term, translation, "ja", kind) is ok


def test_one_character_terms_stay_out_of_prompts_and_locking(deps: Deps):
    deps.memory.ensure_series("Test Series", "ja", "en")
    deps.memory.propose_term("物", "things")
    deps.memory.propose_term("族民", "tribesfolk")
    for _ in range(2):
        deps.memory.bump_seen("汚物 族民")
    assert [e.term for e in deps.memory.retrieve("汚物を持ち出す族民").proposed] == ["族民"]
    assert [e.term for e in deps.memory.lock_candidates(2)] == ["族民"]


# ---- fresh rerun from an empty memory (2 Dec): D22 reopened, D26, D27, D28 ---------------------


def save_pages(deps: Deps, rows: list[tuple[str, str, str]]) -> list[str]:
    """One page per (page_id, source, translation), saved where QC loads them."""
    for page_id, source, translation in rows:
        deps.ws.save(make_page([block("b01", source, translation)], page_id))
    return [page_id for page_id, _, _ in rows]


def test_chapter_settles_one_wording_per_term(deps: Deps):
    """D22: with an empty memory the translator proposed ゴミ場荒らし three ways; the chapter
    keeps the wording most lines use and the glossary check holds the others to it."""
    deps.memory.ensure_series("Test Series", "ja", "en")
    for wording in ("trashing the dump", "dump trasher", "dump trashing"):
        deps.memory.propose_term("ゴミ場荒らし", wording)
    ids = save_pages(
        deps,
        [
            (
                "p009",
                "報告にあった«ゴミ場荒らし〟か！！",
                "The one reported for trashing the dump?!",
            ),
            ("p014", "あの”ゴミ場荒らし”を探し出せ！！", 'Find that "dump trasher"!!'),
            ("p017", "昨夜また“ゴミ場荒らし»が出たらしいわよ", "The dump trashers were out again."),
            ("p019", "ああ。ゴミ場荒らし〟か", "Ah. 'Dump trashing'?"),
        ],
    )
    assert qc.settle_terms(deps, ids) == ["ゴミ場荒らし => dump trasher"]
    active = [e.translation for e in deps.memory.glossary() if e.status != "deprecated"]
    assert active == ["dump trasher"]
    flagged = {}
    for page_id in ids:
        page = deps.ws.load(page_id)
        qc.check_glossary(deps, page, qc.TicketMaker(page, 0))
        flagged[page_id] = [t.suggestion for t in page.tickets]
    assert flagged == {
        "p009": ["Use 'dump trasher'."],
        "p014": [],
        "p017": [],  # a plural counts as the same wording
        "p019": ["Use 'dump trasher'."],
    }


def test_a_tie_keeps_the_first_proposed_wording(deps: Deps):
    deps.memory.ensure_series("Test Series", "ja", "en")
    deps.memory.propose_term("族民", "tribe folk")
    deps.memory.propose_term("族民", "Tribefolk")
    ids = save_pages(
        deps,
        [
            ("p017", "どうせまた〝族民〟が…", "Probably the 'tribe folk' again..."),
            ("p018", "〝族民〟よ…", "'Tribefolk'..."),
        ],
    )
    assert qc.settle_terms(deps, ids) == ["族民 => tribe folk"]


def test_a_term_inside_a_longer_one_is_not_checked_on_its_own(deps: Deps):
    deps.memory.ensure_series("Test Series", "ja", "en")
    deps.memory.propose_term("ゴミ", "trash")
    deps.memory.propose_term("ゴミ場荒らし", "dump trasher")
    page = make_page(
        [
            block("b01", "あの”ゴミ場荒らし”を探し出せ！！", 'Find that "dump trasher"!!'),
            block("b02", "ゴミなんて持ち出して", "Carrying garbage out like that"),
        ]
    )
    qc.check_glossary(deps, page, qc.TicketMaker(page, 0))
    assert [(t.block_id, t.suggestion) for t in page.tickets] == [("b02", "Use 'trash'.")]


def test_plurals_and_possessives_use_a_term():
    from scanlation.memory import uses_term

    assert uses_term("Find those dump trashers!", "dump trasher")
    assert uses_term("The dump trasher's bag", "dump trasher")
    assert not uses_term("Morning, Yukie!", "Yuki")


def test_a_kept_glossary_term_turns_the_ticket_into_a_note(deps: Deps):
    """D28: QC asked to rename "dump trasher" on p017; the guard kept the term, and the
    ticket then blocked the chapter. Now it stays as a minor note."""
    deps.memory.ensure_series("Test Series", "ja", "en")
    deps.memory.propose_term("ゴミ場荒らし", "dump trasher")
    deps.cfg.pipeline.use_image = False
    line = "It seems the 'dump trasher' was out again last night."
    page = make_page([block("b02", "昨夜また“ゴミ場荒らし»が出たらしいわよ", line)], "p017")
    ticket = llm_ticket("b02", line)
    ticket.category, ticket.tries = "accuracy", 1
    page.tickets = [ticket]
    deps.ws.save(page)

    def reviser(call: FakeCall):
        out = [{"id": "b02", "translation": "It seems the dump trashing was out again."}]
        return {"lines": out, "new_terms": []}

    deps.router.handlers["translator"] = reviser  # type: ignore[attr-defined]
    out = translator.revise_page(deps, page, [ticket])
    assert out.block("b02").translation == line  # type: ignore[union-attr]
    assert ticket.severity == "minor" and "glossary term" in ticket.message
    assert not out.open_tickets("major")


def test_each_exclamation_sits_next_to_its_meaning():
    """D26: the first note listed kana and English as two lists, and ひっ became "Hup!"."""
    from scanlation import prompts

    note = prompts.source_notes("ja")
    for pair in ('なっ = "Wha-"', 'ひっ = "Eek!"', 'ぐっ = "Ngh!"', 'うわっ = "Whoa!"'):
        assert pair in note
    assert "Hup" not in note


@pytest.mark.parametrize(
    ("term", "translation", "kind", "ok"),
    [
        ("貴様", "You", "name", False),  # D27: a pronoun stored as a name
        ("貴様", "you", "term", False),
        ("ルド", "Rudo", "name", True),
    ],
)
def test_pronouns_are_not_glossary_terms(term: str, translation: str, kind: str, ok: bool):
    assert plausible_term(term, translation, "ja", kind) is ok
