"""SFX subtitles (phase 7, `sfx.mode: subtitle`): the sound-word table, the read stage with
scripted models, label placement beside the SFX, QC notes and the report. No GPU."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image, ImageDraw

from scanlation.agents import qc, sfx, typesetter
from scanlation.config import Config, SfxConfig, apply_preset
from scanlation.context_test import condition_config
from scanlation.deps import Deps
from scanlation.graph import STAGES, run_chapter
from scanlation.router import FakeCall, FakeRouter, ReplyError
from scanlation.run_options import RunOptions, apply_run_options
from scanlation.schema import BBox, PageScript, SfxLabel, TextBlock

from .conftest import SERIES, make_deps

# ---- the sound-word table -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("read", "word"),
    [
        ("ゴゴゴ", "RUMBLE"),
        ("ゴゴゴゴゴ", "RUMBLE"),  # a repeated sound finds its unit
        ("どきどき", "BA-DUMP"),  # hiragana finds katakana
        ("ドキドキッ！", "BA-DUMP"),  # trailing ッ and punctuation dropped
        ("カチッ", "CLICK"),
        ("ドーン", "BOOM"),
        ("ドーーン", "BOOM"),  # an odd long vowel falls back to ドン
        ("シーン…", "SILENCE"),
    ],
)
def test_common_sounds_always_get_the_same_word(read: str, word: str):
    assert sfx.table_word(read, sfx.sound_table()) == word


def test_the_config_adds_to_the_table():
    table = sfx.sound_table({"ズドン": "ka-boom", "ゴゴゴ": "grrr"})
    assert sfx.table_word("ズドン", table) == "KA-BOOM"
    assert sfx.table_word("ゴゴゴ", table) == "GRRR"
    assert sfx.table_word("ハハハ", table) is None
    assert sfx.table_word("！！", table) is None


def test_labels_are_short_english_capitals():
    assert sfx.tidy_word(' "Thud!" ') == "THUD!"
    assert sfx.tidy_word("crash bang wallop boom") == "CRASH BANG WALLOP"
    assert sfx.is_english("BA-DUMP") and sfx.is_english("THUD!")
    assert not sfx.is_english("ゴゴゴ") and not sfx.is_english("") and not sfx.is_english("...")


def test_the_switch_is_off_by_default_and_a_bare_yaml_off_means_off():
    assert Config().sfx.mode == "off"
    assert SfxConfig.model_validate(yaml.safe_load("mode: off")).mode == "off"
    assert SfxConfig.model_validate({"mode": "subtitle"}).mode == "subtitle"
    shipped = yaml.safe_load(Path("config/pipeline.yaml").read_text(encoding="utf-8"))
    assert SfxConfig.model_validate(shipped["sfx"]).mode == "off"


def test_run_option_turns_it_on_and_evaluation_runs_turn_it_off(cfg: Config):
    on = apply_run_options(cfg, RunOptions.from_saved({"sfx": "subtitle"}))
    assert on.sfx.mode == "subtitle"
    assert RunOptions.from_saved({"sfx": "loud"}).sfx is None
    assert condition_config(on, "memory").sfx.mode == "off"
    assert condition_config(on, "no_memory").sfx.mode == "off"
    assert apply_preset(on, "full").sfx.mode == "subtitle"  # a normal run keeps it


# ---- placement ----------------------------------------------------------------------------


def test_a_label_goes_below_then_above_and_never_over_a_bubble():
    sound = BBox(x1=400, y1=400, x2=600, y2=500)
    below = sfx.place(sound, (100, 30), (1000, 1000), [], gap=5)
    assert below == BBox(x1=450, y1=505, x2=550, y2=535)
    bubble_below = BBox(x1=300, y1=500, x2=700, y2=700)
    above = sfx.place(sound, (100, 30), (1000, 1000), [bubble_below], gap=5)
    assert above is not None and above.y2 <= sound.y1
    boxed_in = [
        BBox(x1=0, y1=0, x2=1000, y2=399),
        bubble_below,
        BBox(x1=0, y1=0, x2=399, y2=1000),
        BBox(x1=601, y1=0, x2=1000, y2=1000),
    ]
    inside = sfx.place(sound, (100, 30), (1000, 1000), boxed_in, gap=5)
    assert inside is not None and sound.y1 <= inside.y1 and inside.y2 <= sound.y2
    assert sfx.place(sound, (100, 30), (1000, 1000), [*boxed_in, sound], gap=5) is None


def test_a_label_at_the_page_edge_stays_on_the_page():
    corner = BBox(x1=0, y1=960, x2=60, y2=1000)
    box = sfx.place(corner, (100, 30), (1000, 1000), [], gap=5)
    assert box is not None and box.x1 >= 0 and box.y2 <= 1000


# ---- the stage, lettering and QC, on one drawn page --------------------------------------


def sfx_page(deps: Deps) -> PageScript:
    """A page with one typeset bubble and three pieces of text left in the art: a sound
    the table knows, one it does not, and a sign."""
    image = Image.new("RGB", (1000, 1400), (200, 200, 200))
    draw = ImageDraw.Draw(image)
    draw.ellipse((80, 80, 420, 380), fill="white", outline="black", width=4)
    for x1, y1, x2, y2 in ((600, 200, 800, 420), (150, 800, 350, 1000), (650, 900, 900, 960)):
        draw.rectangle((x1, y1, x2, y2), outline="black", width=14)
    deps.ws.ensure()
    raw = deps.ws.image_path("raw", "p001")
    raw.parent.mkdir(parents=True, exist_ok=True)
    image.save(raw)
    blocks = [
        TextBlock(
            id="b01",
            order=0,
            bbox=BBox(x1=150, y1=130, x2=350, y2=330),
            bubble=BBox(x1=80, y1=80, x2=420, y2=380),
            source_text="行くぞ",
            translation="Let's go!",
        ),
        TextBlock(
            id="b02",
            order=1,
            bbox=BBox(x1=600, y1=200, x2=800, y2=420),
            det_class="text_free",
            kind="sfx",
            skip=True,
            source_text="ゴゴゴ",
        ),
        TextBlock(
            id="b03",
            order=2,
            bbox=BBox(x1=150, y1=800, x2=350, y2=1000),
            det_class="text_free",
            kind="free_text",
            skip=True,
            source_text="ズモモ",
        ),
        TextBlock(
            id="b04",
            order=3,
            bbox=BBox(x1=650, y1=900, x2=900, y2=960),
            det_class="text_free",
            kind="free_text",
            skip=True,
            source_text="喫茶店",
        ),
    ]
    page = PageScript(
        page_id="p001",
        series=SERIES,
        chapter="1",
        index=0,
        width=1000,
        height=1400,
        images={"raw": deps.ws.rel(raw)},
        blocks=blocks,
    )
    deps.ws.save(page)
    return page


def sfx_router() -> FakeRouter:
    def translator(call: FakeCall):
        assert call.payload["mode"] == "sfx" and call.images == 1
        if call.payload["text"] == "喫茶店":
            return {"is_sfx": False, "reading": "きっさてん", "sound": ""}
        return {"is_sfx": True, "reading": "ズモモ", "sound": "Rumble rumble"}

    return FakeRouter(handlers={"translator": translator})


@pytest.fixture
def subtitled(cfg: Config) -> Config:
    cfg.sfx.mode = "subtitle"
    return cfg


def test_the_stage_reads_each_sound_and_skips_signs(subtitled: Config):
    router = sfx_router()
    deps = make_deps(subtitled, router)
    try:
        sfx_page(deps)
        assert sfx.run(deps, ["p001"]) == 3
        page = deps.ws.load("p001")
        talk, known, unknown, sign = page.ordered()
        assert talk.sfx is None  # dialogue is typeset, never subtitled
        assert known.sfx == SfxLabel(reading="ゴゴゴ", text="RUMBLE", source="table")
        assert unknown.sfx is not None and unknown.sfx.text == "RUMBLE RUMBLE"
        assert unknown.sfx.source == "model"
        assert sign.sfx is None  # the model said it is a sign
        assert router.count("translator") == 2  # the table answered ゴゴゴ without a call
    finally:
        deps.close()


def test_the_stage_does_nothing_when_off(cfg: Config):
    router = sfx_router()
    deps = make_deps(cfg, router)
    try:
        sfx_page(deps)
        assert sfx.run(deps, ["p001"]) == 0 and router.count("translator") == 0
        assert all(b.sfx is None for b in deps.ws.load("p001").blocks)
    finally:
        deps.close()


def test_the_table_alone_when_the_model_is_off(subtitled: Config):
    subtitled.sfx.use_model = False
    router = sfx_router()
    deps = make_deps(subtitled, router)
    try:
        sfx_page(deps)
        sfx.run(deps, ["p001"])
        blocks = deps.ws.load("p001").ordered()
        assert router.count("translator") == 0
        assert blocks[1].sfx is not None and blocks[1].sfx.text == "RUMBLE"
        assert blocks[2].sfx is not None and blocks[2].sfx.text == ""  # QC will note it
    finally:
        deps.close()


def test_labels_are_lettered_beside_the_sfx_and_nothing_is_erased(subtitled: Config):
    deps = make_deps(subtitled, sfx_router())
    try:
        sfx_page(deps)
        sfx.run(deps, ["p001"])
        page = typesetter.typeset_page(deps, deps.ws.load("p001"))
        raw = np.asarray(Image.open(deps.ws.root / page.images["raw"]).convert("L"))
        out = np.asarray(Image.open(deps.ws.root / page.images["typeset"]).convert("L"))
        talk, known, unknown, _ = page.ordered()
        assert talk.render is not None
        bubble = talk.bubble
        assert bubble is not None
        for block in (known, unknown):
            label = block.sfx
            assert label is not None and label.box is not None and label.size >= 10
            box = label.box
            assert not sfx._overlaps(box, [bubble, talk.render.box])
            region = out[box.y1 : box.y2, box.x1 : box.x2]
            assert (region < 60).any() and (region > 240).any()  # black text, white outline
        assert unknown.sfx is not None and known.sfx is not None
        assert not sfx._overlaps(known.sfx.box, [unknown.sfx.box])  # type: ignore[list-item]
        # the SFX itself is untouched: nothing erased, its strokes are still there
        x1, y1, x2, y2 = 600, 200, 800, 214
        assert (out[y1:y2, x1:x2] == raw[y1:y2, x1:x2]).all()
        assert sfx.problems(page) == []
    finally:
        deps.close()


def test_qc_notes_a_missing_word_a_bad_word_and_no_room(subtitled: Config):
    deps = make_deps(subtitled, sfx_router())
    try:
        page = sfx_page(deps)
        _, known, unknown, sign = page.ordered()
        known.sfx = SfxLabel(reading="ゴゴゴ", text="", source="model")
        unknown.sfx = SfxLabel(reading="ズモモ", text="ズモモ", source="model")
        sign.sfx = SfxLabel(reading="x", text="BOOM", source="table", box=None)
        make = qc.TicketMaker(page, 0)
        qc.check_sfx(deps, page, make)
        tickets = page.tickets
        assert [t.block_id for t in tickets] == ["b02", "b03", "b04"]
        assert all(t.category == "sfx_label" and t.severity == "minor" for t in tickets)
        assert all(t.route == "human" and t.source == "sfx_check" for t in tickets)
        assert "No English label" in tickets[0].message
        assert "not English" in tickets[1].message
        assert "No free space" in tickets[2].message
        assert qc.to_fix(page, "minor") == []  # never sent to a fix round
    finally:
        deps.close()


def test_a_bad_model_reply_leaves_the_label_empty_for_a_person(subtitled: Config):
    def broken(call: FakeCall):
        raise ReplyError("cut off", ["{"])

    deps = make_deps(subtitled, FakeRouter(handlers={"translator": broken}))
    try:
        sfx_page(deps)
        sfx.run(deps, ["p001"])
        unknown = deps.ws.load("p001").ordered()[2]
        assert unknown.sfx == SfxLabel(reading="ズモモ", text="", source="model")
    finally:
        deps.close()


# ---- in a whole run ------------------------------------------------------------------------


def test_the_stage_runs_between_reread_and_translate(cfg: Config, raws: Path):
    assert STAGES.index("reread") + 1 == STAGES.index("sfx") == STAGES.index("translate") - 1
    cfg.sfx.mode = "subtitle"
    seen: list[str] = []
    result = run_chapter(
        cfg, SERIES, "1", str(raws), on_event=lambda kind, node: seen.append(f"{kind}:{node}")
    )
    starts = [e.split(":")[1] for e in seen if e.startswith("start:")]
    assert starts.index("reread") < starts.index("sfx") < starts.index("translate")
    report = result.report or {}
    assert report["sfx"]["mode"] == "subtitle" and report["sfx"]["labels"] == 0  # no SFX drawn
    assert report["run_options"]["sfx"] == "subtitle"


def test_sound_table_includes_lighter_sfx_d44():
    table = sfx.sound_table()
    assert sfx.table_word("シュボ", table) == "FLICK"
    assert sfx.table_word("シュボッ", table) == "FLICK"
