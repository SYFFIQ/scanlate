"""Comic mode (planned): English and Malay either way. The prompt notes for both languages,
the untranslated-line check for two Latin-script languages, captions in capitals and the
gutter splitter when Magi v2 finds no panels. No GPU, no real comic pages."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from scanlation import prompts
from scanlation.agents import page_reader, qc, raw_prep, translator
from scanlation.agents.typesetter import prepare_text
from scanlation.config import Config, TypesetConfig
from scanlation.deps import Deps, build_deps
from scanlation.modes import get_mode
from scanlation.router import FakeCall, FakeRouter
from scanlation.schema import BBox, PageScript, TextBlock
from scanlation.textrules import left_in_source_language

from .conftest import SERIES
from .test_characters import page

# ---- prompt notes --------------------------------------------------------------------------


def test_each_direction_gets_its_notes(deps: Deps):
    to_malay = prompts.language_notes("en", "ms")
    assert "English source notes" in to_malay and "Writing Malay" in to_malay
    assert "boleh, not bisa" in to_malay  # Malaysian Malay, never Indonesian
    to_english = prompts.language_notes("ms", "en")
    assert "Malay source notes" in to_english and "Writing Malay" not in to_english
    assert "abang, kak, adik" in to_english  # the style guide decides; the note says so
    assert prompts.language_notes("ja", "en") == prompts.source_notes("ja")  # manga unchanged

    seen: list[FakeCall] = []

    def reply(call: FakeCall) -> dict:
        seen.append(call)
        return {"lines": [{"id": "b01", "translation": "Saya tak tahu."}]}

    deps.cfg.pipeline.use_image = False
    deps.router.handlers["translator"] = reply  # type: ignore[attr-defined]
    script = page(["I don't know."])
    script.source_lang, script.target_lang = "en", "ms"
    deps.ws.save(script)
    translator.translate_page(deps, deps.ws.load("p001"))
    assert "Writing Malay" in seen[0].system and "English source notes" in seen[0].system


# ---- a line left in the source language ----------------------------------------------------


def test_a_line_left_as_it_is_is_caught_between_latin_script_languages():
    left = left_in_source_language
    source = "I don't know what you mean."
    assert left(source, source, "en", "ms")  # copied over
    assert not left(source, "Saya tak faham maksud awak.", "en", "ms")
    assert left(source, "I don't know apa maksud you.", "en", "ms")  # mostly English still
    assert not left("OK, Ali.", "OK, Ali.", "en", "ms")  # a name and "OK" can stay
    assert not left("Don't worry!", "Jangan worry lah, it's okay.", "en", "ms")  # mixed speech
    malay = "Saya tak tahu apa yang berlaku."
    assert left(malay, malay, "ms", "en")
    assert left(malay, "I tak tahu apa yang happened.", "ms", "en")
    assert not left(malay, "I don't know what happened.", "ms", "en")
    assert not left("ルドだ", "ルドだ", "ja", "en")  # other scripts: has_source_script's job


def test_qc_tickets_an_untranslated_comic_line():
    script = PageScript(
        page_id="p001", series=SERIES, chapter="1", index=0, source_lang="en", target_lang="ms"
    )
    box = BBox(x1=0, y1=0, x2=9, y2=9)
    script.blocks = [
        TextBlock(
            id="b01",
            bbox=box,
            source_text="Where are you going?",
            translation="Where are you going?",
        ),
        TextBlock(id="b02", bbox=box, source_text="Wait for me!", translation="Tunggu saya!"),
    ]
    qc.check_text(script, qc.TicketMaker(script, 0))
    assert [(t.block_id, t.category, t.source) for t in script.tickets] == [
        ("b01", "untranslated", "text_check")
    ]


# ---- lettering -----------------------------------------------------------------------------


def test_comic_captions_are_lettered_in_capitals_too():
    caption = TextBlock(id="b01", bbox=BBox(x1=0, y1=0, x2=9, y2=9), kind="narration")
    bubble = caption.model_copy(update={"kind": "dialogue"})
    manga = TypesetConfig()
    assert prepare_text("Meanwhile, in town", caption, manga) == "Meanwhile, in town"
    assert prepare_text("Wait!", bubble, manga) == "WAIT!"
    comic = TypesetConfig(**get_mode("comic").settings["typeset"])
    assert prepare_text("Sementara itu, di bandar", caption, comic) == "SEMENTARA ITU, DI BANDAR"


# ---- panels left to right ------------------------------------------------------------------


class NoPanelsMagi:
    """Magi v2 that finds no panels on the page."""

    def detect_panels(self, image: Image.Image, rtl: bool = True) -> list[BBox]:
        return []

    def close(self) -> None:
        return None


def test_the_gutter_splitter_steps_in_when_magi_finds_no_panels(
    cfg: Config, router: FakeRouter, raws: Path, monkeypatch
):
    found = [BBox(x1=0, y1=0, x2=500, y2=700), BBox(x1=500, y1=0, x2=1000, y2=700)]
    calls: list[bool] = []

    class SpyXYCut:
        def detect_panels(self, image: Image.Image, rtl: bool = True) -> list[BBox]:
            calls.append(rtl)
            return found

    cfg.vision.reading_order = "panels"
    cfg.vision.panel_detector = "magi"
    cfg.vision.reading_direction = "ltr"
    monkeypatch.setattr("scanlation.deps.build_magi", lambda cfg, log: NoPanelsMagi())
    monkeypatch.setattr(page_reader, "XYCutPanels", SpyXYCut)
    deps = build_deps(cfg, SERIES, "1", router=router)
    try:
        ids = raw_prep.run(deps, raws)
        page_reader.run(deps, ids)
        assert deps.ws.load(ids[0]).panels == found
    finally:
        deps.close()
    assert calls and not any(calls)  # every page, cut left to right


# ---- bidirectional language pairs & Latin OCR hyphen rejoining -----------------------------


def test_comic_mode_supports_both_directions_and_keeps_series_direction(cfg: Config):
    import pytest

    from scanlation.memory import SeriesMemory
    from scanlation.modes import ModeError, resolve_run_config
    from scanlation.workspace import Workspace

    to_ms = resolve_run_config(cfg, mode="comic", check_ready=False)
    assert (to_ms.pipeline.source_lang, to_ms.pipeline.target_lang) == ("en", "ms")

    to_en = resolve_run_config(
        cfg, mode="comic", source_lang="ms", target_lang="en", check_ready=False
    )
    assert (to_en.pipeline.source_lang, to_en.pipeline.target_lang) == ("ms", "en")

    with pytest.raises(ModeError, match="Supported: en->ms, ms->en"):
        resolve_run_config(cfg, mode="comic", source_lang="ja", target_lang="en", check_ready=False)

    # Once a series starts in ms->en, chapter 2 keeps ms->en and refuses en->ms.
    mem = SeriesMemory(Workspace(cfg.work_dir, SERIES, "_").memory_db)
    mem.ensure_series(SERIES, "ms", "en", "comic")
    mem.close()
    kept = resolve_run_config(cfg, mode="comic", series=SERIES, check_ready=False)
    assert (kept.pipeline.source_lang, kept.pipeline.target_lang) == ("ms", "en")
    with pytest.raises(ModeError, match="is ms->en"):
        resolve_run_config(
            cfg, mode="comic", series=SERIES, source_lang="en", target_lang="ms", check_ready=False
        )


def test_latin_ocr_rejoins_words_hyphenated_across_line_breaks():
    from scanlation.vision.ocr import PADDLE_LANGS, join_lines

    assert PADDLE_LANGS["ms"] == "latin" and PADDLE_LANGS["en"] == "en"
    boxes = [[10, 10, 120, 30], [10, 45, 120, 65]]
    assert join_lines(["IMPOS-", "SIBLE!"], [0.9, 0.9], boxes, "en").text == "IMPOSSIBLE!"
    assert join_lines(["menye-", "lesaikan"], [0.9, 0.9], boxes, "ms").text == "menyelesaikan"
    # Interrupted double-dash and in-line compounds stay intact.
    assert join_lines(["WAIT--", "STOP!"], [0.9, 0.9], boxes, "en").text == "WAIT-- STOP!"
    assert join_lines(["SPIDER-MAN", "IS HERE"], [0.9, 0.9], boxes, "en").text == (
        "SPIDER-MAN IS HERE"
    )
