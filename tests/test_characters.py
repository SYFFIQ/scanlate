"""Series bible: characters corrected by hand, and placeholders kept out at close (D29).

Run 6 (3 Dec) closed Gachiakuta ch. 1 with a wrong bible: "Ludo" for ルド, unnamed people
("Guard Captain", "Townsperson A", source name 不明) and guessed notes. These tests run
without a GPU.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scanlation.agents import director
from scanlation.cli import main
from scanlation.config import Config
from scanlation.deps import Deps
from scanlation.memory import SeriesMemory, bible_databases
from scanlation.router import FakeCall
from scanlation.schema import BBox, CharacterUpdate, PageScript, TextBlock
from scanlation.workspace import Workspace

from .conftest import SERIES


@pytest.fixture
def memory():
    mem = SeriesMemory()
    mem.ensure_series("s", "ja", "en")
    yield mem
    mem.close()


def test_edit_changes_given_fields_only(memory: SeriesMemory):
    memory.upsert_character("Chiwa", "チワ", "bossy", "the protagonist")
    assert memory.edit_character("Chiwa", notes="a girl who scolds Rudo") == "changed"
    assert memory.character("Chiwa") == memory.characters()[0]
    chiwa = memory.character("Chiwa")
    assert chiwa is not None
    assert (chiwa.source_name, chiwa.speech_style, chiwa.notes) == (
        "チワ",
        "bossy",
        "a girl who scolds Rudo",
    )
    memory.edit_character("Chiwa", speech_style="")  # "" clears a field
    assert memory.character("Chiwa").speech_style == ""  # type: ignore[union-attr]
    assert memory.edit_character("Nobody", notes="x") == "missing"


def test_rename_moves_address_terms_and_line_speakers(memory: SeriesMemory):
    memory.upsert_character("Ludo", "ルド", "rough", "a pet")
    memory.set_address_term("Chiwa", "Ludo", "ルド", "Rudo")
    memory.add_line("1", "p001", "b01", "うるせえ", "Shut up", "Ludo")
    assert memory.edit_character("Ludo", new_name="Rudo", notes="the protagonist") == "changed"
    assert memory.character("Ludo") is None
    rudo = memory.character("Rudo")
    assert rudo is not None and rudo.notes == "the protagonist" and rudo.speech_style == "rough"
    rows = memory.db.execute("SELECT speaker, addressee FROM address_term").fetchall()
    assert [tuple(r) for r in rows] == [("Chiwa", "Rudo")]
    assert memory.db.execute("SELECT speaker FROM tm_line").fetchone()[0] == "Rudo"


def test_rename_onto_an_existing_name_merges(memory: SeriesMemory):
    memory.upsert_character("Rudo", "ルド", "", "")
    memory.upsert_character("Ludo", "ルド", "rough", "a pet")
    assert memory.edit_character("Ludo", new_name="Rudo", notes="the protagonist") == "merged"
    assert [c.name for c in memory.characters()] == ["Rudo"]
    rudo = memory.character("Rudo")
    assert rudo is not None
    assert (rudo.source_name, rudo.speech_style, rudo.notes) == ("ルド", "rough", "the protagonist")


def test_delete_removes_the_character_and_its_address_terms(memory: SeriesMemory):
    memory.upsert_character("Townsperson A", "不明")
    memory.set_address_term("Townsperson A", "Rudo", "お前", "you")
    assert memory.delete_character("Townsperson A") is True
    assert memory.characters() == []
    assert memory.db.execute("SELECT COUNT(*) FROM address_term").fetchone()[0] == 0
    assert memory.delete_character("Townsperson A") is False


def test_bible_databases_are_the_live_memory_and_after_snapshots(tmp_path: Path):
    live = tmp_path / "memory.sqlite"
    snaps = tmp_path / "snapshots"
    snaps.mkdir()
    for path in (
        live,
        snaps / "after_1.sqlite",
        snaps / "after_2.sqlite",
        snaps / "before_2.sqlite",
    ):
        path.write_bytes(b"")
    assert bible_databases(live) == [live, snaps / "after_1.sqlite", snaps / "after_2.sqlite"]


# ---- D29: placeholder characters at chapter close ------------------------------------------


def page(lines: list[str]) -> PageScript:
    return PageScript(
        page_id="p001",
        series=SERIES,
        chapter="1",
        index=0,
        width=1000,
        height=1500,
        images={"raw": "raw/p001.png"},
        blocks=[
            TextBlock(
                id=f"b{i:02d}",
                order=i,
                bbox=BBox(x1=100, y1=100 * i, x2=200, y2=100 * i + 80),
                source_text=text,
                translation="line",
            )
            for i, text in enumerate(lines, start=1)
        ],
    )


def test_close_keeps_only_characters_named_in_the_chapter_d29(deps: Deps):
    deps.memory.upsert_character("Chiwa", "チワ", "bossy", "")
    deps.memory.propose_term("ルド", "Rudo", "name")  # the translator reported the name (D40)
    deps.ws.save(page(["ルド！ 待って！", "チワ、うるさい", "ゴミを拾え"]))
    bible = {
        "summary": "Rudo picks up trash.",
        "characters": [
            {"name": "Rudo", "source_name": "ルド", "notes": "the protagonist"},
            {"name": "Chiwa", "source_name": "", "notes": "scolds Rudo"},  # known: stored name
            {"name": "Guard Captain", "source_name": "不明", "notes": ""},
            {"name": "Townsperson A", "source_name": "町人A", "notes": ""},
        ],
    }
    deps.router.handlers["director"] = lambda call: bible  # type: ignore[attr-defined]
    report = director.close_chapter(deps, rounds=1)
    names = {c.name: c for c in deps.memory.characters()}
    assert sorted(names) == ["Chiwa", "Rudo"]
    assert names["Chiwa"].source_name == "チワ" and names["Chiwa"].notes == "scolds Rudo"
    assert report["characters_dropped"] == ["Guard Captain [不明]", "Townsperson A [町人A]"]
    saved = json.loads(deps.ws.report_path.read_text(encoding="utf-8"))
    assert saved["characters_dropped"] == report["characters_dropped"]


def test_text_left_in_the_art_does_not_count_as_a_name_d29(deps: Deps):
    script = page(["ルドだ"])
    script.blocks.append(
        TextBlock(
            id="b09",
            order=9,
            bbox=BBox(x1=0, y1=0, x2=50, y2=50),
            source_text="カチッ",
            skip=True,
        )
    )
    deps.ws.save(script)
    updates = [CharacterUpdate(name="Kachi", source_name="カチッ")]
    kept, dropped = director.keep_characters(deps, updates)
    assert kept == [] and dropped == ["Kachi [カチッ]"]


def test_a_name_only_ever_alone_on_its_line_is_a_sound_d37(deps: Deps):
    # Run 7b: p170 シュボ (a lighter) was read as dialogue, "Shubo!", and stored as a character.
    deps.ws.save(
        page(
            [
                "シュボッ!!",
                "ルド！",
                "ルド、待って！",
                "エンジンさんだ",
                "エンジン！",
                "ドン…",
                "ドン",
            ]
        )
    )  # Engine twice (D40: one line alone is not enough evidence)
    updates = [
        CharacterUpdate(name="Shubo", source_name="シュボ"),
        CharacterUpdate(name="Rudo", source_name="ルド"),  # alone once, in a sentence once
        CharacterUpdate(name="Engine", source_name="エンジン"),
        CharacterUpdate(name="Don", source_name="ドン"),  # alone twice is still a sound
    ]
    kept, dropped = director.keep_characters(deps, updates)
    assert [c.name for c in kept] == ["Rudo", "Engine"]
    assert dropped == ["Shubo [シュボ]", "Don [ドン]"]


def test_a_name_called_out_alone_is_kept_with_other_evidence_d37(deps: Deps):
    # Run 6's 20 pages name Chiwa and Rudo only as calls: "チワ…", "ルド！".
    deps.ws.save(page(["チワ…", "ルド！", "レグト!!", "シュボ"]))
    deps.memory.propose_term("チワ", "Chiwa", "name")  # the translator reported a name
    deps.memory.propose_term("シュボ", "Shubo", "term")  # reported, but not as a name
    deps.memory.upsert_character("Rudo", "ルド")  # an earlier chapter's bible has him
    deps.memory.lock_term("レグト", "Regto", "name")
    deps.memory.lock_term("レグト", "Leguto", "term")  # the name entry is now deprecated
    updates = [
        CharacterUpdate(name=n, source_name=s)
        for n, s in [("Chiwa", "チワ"), ("Rudo", "ルド"), ("Regto", "レグト"), ("Shubo", "シュボ")]
    ]
    kept, dropped = director.keep_characters(deps, updates)
    assert [c.name for c in kept] == ["Chiwa", "Rudo"]
    assert dropped == ["Regto [レグト]", "Shubo [シュボ]"]


def test_correcting_a_locked_name_keeps_it_a_name_d38(memory: SeriesMemory):
    # Run 7b locked チワ => Chiva; the fix must stay a name, or D37 stops counting it as one.
    memory.lock_term("チワ", "Chiva", "name", "a girl")
    memory.add_line("1", "p001", "b01", "チワ、待って", "Chiva, wait")
    stale = memory.change_locked_term("チワ", "Chiwa")
    entry = memory.locked_for("チワ")
    assert entry is not None
    assert (entry.translation, entry.type, entry.note) == ("Chiwa", "name", "a girl")
    assert stale == [("1", "p001", "b01")]  # the approved line still says Chiva


def test_words_of_address_and_names_inside_words_are_not_characters_d40(deps: Deps):
    # Run 9 stored Mother [ママ], Old Man [ジジィ], Boy [坊ヤ], Kora [コラクソ猫] and Mae [メー].
    deps.ws.save(
        page(
            [
                "だからみんな悪いイメージを消すために働いてんのによぉ",  # メー only inside イメージ
                "あ…ママ！",
                "ママ、ただいま",
                "運が良かったネ坊ヤ！！！",
                "うおっなんだジジィ！！",
                "ジジィ、どけ",
                "待てコラクソ猫おお！！",  # "hey, you damn cat": once, never a name
                "ルドはどこだ",
                "ルド、待て",
                "ギルドに行く",  # not ルド
            ]
        )
    )
    deps.memory.propose_term("坊ヤ", "Bo-ya", "name")  # the translator's mistake: still a role
    updates = [
        CharacterUpdate(name=n, source_name=s)
        for n, s in [
            ("Mae", "メー"),
            ("Mother", "ママ"),
            ("Boy", "坊ヤ"),
            ("Old Man", "ジジィ"),
            ("Kora", "コラクソ猫"),
            ("Rudo", "ルド"),  # two lines in sentences, no glossary needed
        ]
    ]
    kept, dropped = director.keep_characters(deps, updates)
    assert [c.name for c in kept] == ["Rudo"]
    assert dropped == [
        "Mae [メー]",
        "Mother [ママ]",
        "Boy [坊ヤ]",
        "Old Man [ジジィ]",
        "Kora [コラクソ猫]",
    ]


def test_a_katakana_name_must_stand_as_a_word_d40():
    lines = ["イメージが悪い", "ギルドに行く", "ルドーッ！！", "チワァ！", "ルド・チワ"]
    assert director.lines_naming("メー", lines) == []
    assert director.lines_naming("ルド", lines) == ["ルドーッ！！", "ルド・チワ"]  # not ギルド
    assert director.lines_naming("チワ", lines) == ["チワァ！", "ルド・チワ"]
    assert director.lines_naming("悪い", lines) == ["イメージが悪い"]  # kanji: plain match


def test_merge_keeps_the_first_speech_style_d40():
    found: dict[str, CharacterUpdate] = {}
    director.merge_characters(
        found, [CharacterUpdate(name="Rudo", source_name="ルド", speech_style="rough, informal")]
    )
    director.merge_characters(
        found,
        [
            CharacterUpdate(
                name="Rudo", source_name="ルド", speech_style="polite/neutral", notes="a Giver"
            )
        ],
    )
    rudo = found["ルド"]
    assert (rudo.speech_style, rudo.notes) == ("rough, informal", "a Giver")


def test_named_in_ignores_marks_around_a_cry_d37():
    assert not director.named_in("シュボ", ["「シュボッ」", "シュボ……"])
    assert director.named_in("シュボ", ["シュボ", "シュボって誰？"])
    assert not director.named_in("ルド", ["チワだ"])  # not there at all


def test_director_prompt_leaves_out_sounds_d37(deps: Deps):
    seen: list[FakeCall] = []

    def reply(call: FakeCall) -> dict:
        seen.append(call)
        return {"summary": "x"}

    deps.ws.save(page(["ルド！"]))
    deps.router.handlers["director"] = reply  # type: ignore[attr-defined]
    director.summarise(deps)
    assert "sound effects or cries" in seen[0].system


def test_director_prompt_asks_for_named_characters_only(deps: Deps):
    seen: list[FakeCall] = []

    def reply(call: FakeCall) -> dict:
        seen.append(call)
        return {"summary": "x"}

    deps.ws.save(page(["ルド！"]))
    deps.router.handlers["director"] = reply  # type: ignore[attr-defined]
    director.summarise(deps)
    assert "leave out unnamed people" in seen[0].system


# ---- scanlate characters -----------------------------------------------------------------


def test_cli_corrects_the_bible_in_memory_and_snapshots(
    cfg: Config, capsys: pytest.CaptureFixture[str]
):
    ws = Workspace(cfg.work_dir, SERIES, "1")
    live = SeriesMemory(ws.memory_db)
    live.ensure_series(SERIES, "ja", "en")
    live.upsert_character("Ludo", "ルド", "rough", "Chiwa's pet")
    live.upsert_character("Guard Captain", "不明")
    live.snapshot(ws.snapshot_path)
    live.close()
    args = ["characters", "--series", SERIES, "--work-dir", cfg.work_dir, "--fake"]

    assert main([*args, "--set", "Ludo", "--rename", "Rudo", "--notes", "the protagonist"]) == 0
    assert main([*args, "--delete", "Guard Captain"]) == 0
    assert main([*args, "--set", "Chiwa", "--source-name", "チワ", "--notes", "scolds Rudo"]) == 0
    out = capsys.readouterr().out
    assert "Changed Rudo (snapshot after_1.sqlite)" in out
    assert "Deleted Guard Captain (snapshot after_1.sqlite)" in out
    assert "Added Chiwa" in out

    for path in (ws.memory_db, ws.snapshot_path):
        memory = SeriesMemory(path)
        names = {c.name: c.notes for c in memory.characters()}
        memory.close()
        assert names == {"Chiwa": "scolds Rudo", "Rudo": "the protagonist"}, path


def test_cli_refuses_fields_without_set_and_reports_unknown_names(
    cfg: Config, capsys: pytest.CaptureFixture[str]
):
    ws = Workspace(cfg.work_dir, SERIES, "_")
    SeriesMemory(ws.memory_db).close()
    args = ["characters", "--series", SERIES, "--work-dir", cfg.work_dir, "--fake"]
    assert main([*args, "--notes", "x"]) == 1
    assert main([*args, "--delete", "Nobody"]) == 1
    out = capsys.readouterr().out
    assert "go with --set NAME" in out and "No character named 'Nobody'" in out


def test_pronouns_and_descriptions_are_not_characters_d42(deps: Deps):
    # Item 16 (4 Dec, Gemma 4 12B, 188 pages) stored "The mysterious man [コイツ]": コイツ is
    # "this guy", in many lines of the chapter.
    deps.ws.save(
        page(
            [
                "だってコイツ",
                "コイツの親が人を殺しまくったせいで",
                "そんなのコイツらも可哀想だろ",
                "師匠、行きましょう",
                "師匠はどこだ",
                "エンジンが来た",
                "エンジン、待て",
            ]
        )
    )
    deps.memory.propose_term("コイツ", "this guy", "name")  # even reported as a name
    updates = [
        CharacterUpdate(name="The mysterious man", source_name="コイツ"),
        CharacterUpdate(name="Shisho", source_name="師匠"),
        CharacterUpdate(name="A cleaner", source_name="エンジン"),  # a description, not a name
        CharacterUpdate(name="Engine", source_name="エンジン"),
    ]
    kept, dropped = director.keep_characters(deps, updates)
    assert [c.name for c in kept] == ["Engine"]
    assert dropped == [
        "The mysterious man [コイツ]",
        "Shisho [師匠]",
        "A cleaner [エンジン]",
    ]
    assert not director.is_description("The") and not director.is_description("Theo")


def test_a_speaker_called_null_is_no_speaker_d43(deps: Deps):
    from scanlation.agents import translator
    from scanlation.schema import TLLine, TranslationOut
    from scanlation.textrules import real_speaker

    # Item 16 (4 Dec): 11 lines carried the speaker "null"; run 9 had 4 and a sentence.
    script = page(["待て", "行くぞ", "どこだ", "ルド！", "はい"])
    out = TranslationOut(
        lines=[
            TLLine(id="b01", translation="Wait", speaker="null"),
            TLLine(id="b02", translation="Let's go", speaker=" None "),
            TLLine(id="b03", translation="Where?", speaker="The boy who was framed for murder"),
            TLLine(id="b04", translation="Rudo!", speaker="Chiwa"),
            TLLine(id="b05", translation="Yes", speaker='"unknown"'),
        ],
        new_terms=[],
    )
    translator.apply(deps, script, out, first_pass=True, allowed={b.id for b in script.blocks})
    assert [b.speaker for b in script.ordered()] == [None, None, None, "Chiwa", None]
    assert real_speaker("Akane-senpai") == "Akane-senpai" and real_speaker(None) is None


def test_magi_speaker_numbers_are_not_shown_to_the_close_d49():
    # Item 14, 4 Dec: with Magi on, the close saw "#1: ..." on every page ("#1" is a
    # different person on each page) and stored "Rudo [#1]", which the filter then dropped.
    script = page(["ルド！", "チワ…", "うるせぇ"])
    script.blocks[0].speaker = "#1"
    script.blocks[1].speaker = "1"  # the translator echoed "#1" back as "1"
    script.blocks[2].speaker = "Rudo"
    for block in script.blocks:
        block.translation = "x"
    rows = director.page_rows(script)
    assert rows[1].startswith("  x") and rows[2].startswith("  x")
    assert rows[3].startswith("  Rudo: x")


def test_a_source_name_copied_with_its_line_or_a_speaker_number_is_mended_d49(deps: Deps):
    # Item 14, 4 Dec (20 pages of ch. 1): the director gave "Rudo [[ルド！]]" and
    # "Chiwa [[チワ…]]" (the bracketed line) and, with Magi on, "Rudo [#1]"; all were dropped.
    deps.ws.save(page(["ルド！", "チワ…", "ルドは？", "買ったばかりなのに残念ねぇ"]))
    deps.memory.propose_term("ルド", "Rudo", "name")
    deps.memory.propose_term("チワ", "Chiwa", "name")
    updates = [
        CharacterUpdate(name="Rudo", source_name="[ルド！]"),
        CharacterUpdate(name="Chiwa", source_name="「チワ…」"),
        CharacterUpdate(name="Rudo", source_name="#1"),
        CharacterUpdate(name="Female Character 1", source_name="[買ったばかりなのに残念ねぇ]"),
        CharacterUpdate(name="Unnamed Woman 1", source_name="#2"),
    ]
    kept, dropped = director.keep_characters(deps, updates)
    assert [(c.name, c.source_name) for c in kept] == [
        ("Rudo", "ルド"),
        ("Chiwa", "チワ"),
        ("Rudo", "ルド"),
    ]
    assert dropped == [
        "Female Character 1 [[買ったばかりなのに残念ねぇ]]",
        "Unnamed Woman 1 [#2]",
    ]


def test_dropped_sfx_names_are_passed_to_summary_join_d44(deps: Deps):
    # Item 16 (4 Dec, D44): p170 シュボ (a lighter sound) was dropped as a character by D37,
    # but the part summary still wrote "a woman named Shu". The join call now receives the
    # dropped non-characters under NOT CHARACTERS so it keeps them out of the final summary.
    deps.cfg.memory.close_part_tokens = 20  # force a multi-part close
    deps.memory.propose_term("ルド", "Rudo", "name")
    p1 = page(["ルドは走る", "ゴミを拾う"])
    p2 = PageScript(
        page_id="p002",
        series=SERIES,
        chapter="1",
        index=1,
        width=1000,
        height=1500,
        images={"raw": "raw/p002.png"},
        blocks=[
            TextBlock(
                id="b01",
                order=1,
                bbox=BBox(x1=100, y1=100, x2=200, y2=180),
                source_text="シュボ",
                translation="Shu",
            )
        ],
    )
    deps.ws.save(p1)
    deps.ws.save(p2)

    seen_join_user: list[str] = []

    def fake_director(call: FakeCall) -> dict:
        if call.payload.get("mode") == "summary_join":
            seen_join_user.append(call.user)
            return {"summary": "Rudo runs and picks up trash.", "open_threads": []}
        if call.payload.get("part") == 1:
            return {
                "summary": "Rudo runs.",
                "open_threads": [],
                "characters": [{"name": "Rudo", "source_name": "ルド", "notes": "protagonist"}],
            }
        return {
            "summary": "A woman named Shu appears.",
            "open_threads": [],
            "characters": [{"name": "Shu", "source_name": "シュボ", "notes": "mysterious woman"}],
        }

    deps.router.handlers["director"] = fake_director  # type: ignore[attr-defined]
    report = director.close_chapter(deps, rounds=0)
    assert len(seen_join_user) == 1
    assert "NOT CHARACTERS" in seen_join_user[0]
    assert "Shu [シュボ]" in seen_join_user[0]
    assert "Rudo [ルド]" not in seen_join_user[0]
    assert report["characters_dropped"] == ["Shu [シュボ]"]
