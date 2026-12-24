"""D30: one spelling for each name, within a chapter and across runs.

ルド came out "Rudo" in run 4 and "Ludo" in run 6, and run 7 wrote チワ and レグト as "Chiva"
and "Leguto" (Gemma 4 12B wrote Chiwa and Regto). The fix: a Hepburn rule in the Japanese
note, names reported to the glossary the first time they appear, and the bible written with
the glossary's spelling. These tests run without a GPU.
"""

from __future__ import annotations

from scanlation import prompts
from scanlation.agents import director, translator
from scanlation.deps import Deps
from scanlation.router import FakeCall
from scanlation.schema import CharacterUpdate

from .test_characters import page


def test_japanese_note_romanises_new_names_in_hepburn_d30():
    note = prompts.SOURCE_NOTES["ja"]
    assert "ルド = Rudo" in note and "チワ = Chiwa" in note
    assert "never l" in note and "never va" in note
    assert "アリス = Alice" in note  # a foreign name keeps its English spelling
    assert "LOCKED GLOSSARY, PROPOSED TERMS" in note  # a spelling the series has wins
    assert "Hepburn" not in prompts.SOURCE_NOTES["ko"]


def test_translator_reports_a_name_the_first_time_it_appears_d30(deps: Deps):
    seen: list[FakeCall] = []

    def reply(call: FakeCall) -> dict:
        seen.append(call)
        return {
            "lines": [{"id": "b01", "translation": "Rudo, wait!"}],
            "new_terms": [{"term": "ルド", "translation": "Rudo", "type": "name"}],
        }

    deps.cfg.pipeline.use_image = False
    deps.router.handlers["translator"] = reply  # type: ignore[attr-defined]
    deps.ws.save(page(["ルド、待って！"]))
    translator.translate_page(deps, deps.ws.load("p001"))
    system = seen[0].system
    assert "the first time you see it, even if it appears only once" in system
    assert "ルド = Rudo" in system  # the Japanese note goes with every translator call
    entry = deps.memory.terms_in("ルド")[0]
    assert (entry.translation, entry.type, entry.status) == ("Rudo", "name", "proposed")


def test_close_writes_characters_with_the_glossary_spelling_d30(deps: Deps):
    deps.ws.save(page(["ルド、待って！", "チワ、うるさい", "ルドだ", "チワだ"]))
    deps.memory.lock_term("ルド", "Rudo", "name")
    deps.memory.propose_term("チワ", "Chiwa", "name")
    updates = [
        CharacterUpdate(name="Ludo", source_name="ルド", notes="the protagonist"),
        CharacterUpdate(name="Chiva", source_name="チワ", notes="scolds him"),
        CharacterUpdate(name="Engine", source_name="エンジン"),  # no glossary name: as given
    ]
    spelled = director.glossary_spelling(deps, updates)
    assert [(c.name, c.notes) for c in spelled] == [
        ("Rudo", "the protagonist"),
        ("Chiwa", "scolds him"),
        ("Engine", ""),
    ]


def test_a_locked_spelling_renames_the_stored_character_d30(deps: Deps):
    # Run 6's bible: "Ludo" for ルド. Once ルド => Rudo is locked, the next close renames him.
    deps.memory.upsert_character("Ludo", "ルド", "rough", "a pet")
    deps.memory.upsert_character("Chiva", "チワ", "bossy", "")
    deps.memory.add_line("1", "p001", "b01", "うるせえ", "Shut up", "Ludo")
    deps.memory.lock_term("ルド", "Rudo", "name")
    deps.memory.propose_term("チワ", "Chiwa", "name")  # proposed only: the bible keeps Chiva
    director.glossary_spelling(deps, [])
    assert [c.name for c in deps.memory.characters()] == ["Chiva", "Rudo"]
    assert deps.memory.character("Rudo").speech_style == "rough"  # type: ignore[union-attr]
    assert deps.memory.db.execute("SELECT speaker FROM tm_line").fetchone()[0] == "Rudo"


def test_the_most_used_proposed_spelling_wins_and_deprecated_ones_never_d30(deps: Deps):
    deps.memory.propose_term("レグト", "Leguto", "name")
    deps.memory.propose_term("レグト", "Regto", "name")
    deps.memory.db.execute("UPDATE glossary SET seen_count = 5 WHERE translation = 'Regto'")
    deps.memory.propose_term("グリス", "Gris", "name")
    deps.memory.lock_term("グリス", "Griss", "term")  # the name entry is now deprecated
    updates = [
        CharacterUpdate(name="Leguto", source_name="レグト"),
        CharacterUpdate(name="Gris", source_name="グリス"),
    ]
    assert [c.name for c in director.glossary_spelling(deps, updates)] == ["Regto", "Gris"]


def test_close_stores_the_glossary_spelling_d30(deps: Deps):
    deps.ws.save(page(["ルド、待って！", "ルドだ"]))
    deps.memory.lock_term("ルド", "Rudo", "name")
    bible = {
        "summary": "A boy picks up trash.",
        "characters": [{"name": "Ludo", "source_name": "ルド", "notes": "the protagonist"}],
    }
    deps.router.handlers["director"] = lambda call: bible  # type: ignore[attr-defined]
    director.close_chapter(deps, rounds=1)
    assert [c.name for c in deps.memory.characters()] == ["Rudo"]
