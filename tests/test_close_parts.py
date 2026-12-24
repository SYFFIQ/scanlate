"""D35 and D36: the chapter close sends a long chapter to the director in parts, then joins
the part summaries into one for the whole chapter.

Test 3 run 7b (3 Dec) approved all 188 pages of Gachiakuta ch. 1, then the close failed:
the whole chapter script went to the director in one prompt of about 21,400 tokens, and
Ollama (16,384-token context) refused it with HTTP 400. No summary, characters or snapshot
were written. These tests run without a GPU, with made-up lines.
"""

from __future__ import annotations

from scanlation.agents import director
from scanlation.deps import Deps
from scanlation.router import FakeCall, RouterError
from scanlation.schema import BBox, CharacterUpdate, PageScript, TextBlock

from .conftest import SERIES

FILLER = "ゴミを拾うのは俺の仕事だ。文句があるなら言ってみろ。"  # 26 wide characters


def page(index: int, lines: list[str]) -> PageScript:
    return PageScript(
        page_id=f"p{index + 1:03d}",
        series=SERIES,
        chapter="1",
        index=index,
        width=1000,
        height=1500,
        images={"raw": f"raw/p{index + 1:03d}.png"},
        blocks=[
            TextBlock(
                id=f"b{i:02d}",
                order=i,
                bbox=BBox(x1=100, y1=100 * i, x2=200, y2=100 * i + 80),
                source_text=text,
                translation=f"line {i} of page {index + 1}",
            )
            for i, text in enumerate(lines, start=1)
        ],
    )


def long_chapter(deps: Deps, pages: int = 12) -> None:
    """Pages of about 150 estimated tokens each; Rudo on the first pages, Chiwa later."""
    for i in range(pages):
        name = "ルド" if i < pages // 2 else "チワ"
        deps.ws.save(page(i, [f"{name}、待て！", FILLER, FILLER, FILLER, FILLER]))


JOINED = {"summary": "The whole chapter.", "open_threads": ["Why is Chiwa here?"]}


def record(deps: Deps, replies: list[dict], join: dict | Exception = JOINED) -> list[FakeCall]:
    """Part calls get `replies` in turn (the last one repeats); the join call gets `join`."""
    seen: list[FakeCall] = []

    def reply(call: FakeCall) -> dict:
        seen.append(call)
        if call.tag == "chapter_close:join":
            if isinstance(join, Exception):
                raise join
            return join
        parts = [c for c in seen if c.tag != "chapter_close:join"]
        return replies[min(len(parts), len(replies)) - 1]

    deps.router.handlers["director"] = reply  # type: ignore[attr-defined]
    return seen


def test_estimate_counts_wide_characters_as_tokens_d35():
    assert director.estimate_tokens("ルド") == 3  # 2 wide + 1
    assert director.estimate_tokens("abcdef") == 3  # 6 // 3 + 1
    assert director.estimate_tokens("ルド: hey!") == director.estimate_tokens("ルド") + 2


def test_parts_end_between_pages_and_stay_under_budget_d35(deps: Deps):
    long_chapter(deps)
    parts = director.script_parts(deps.ws.pages(), budget=500)
    assert len(parts) > 1
    for rows in parts:
        assert rows[0].startswith("Page ")  # a part starts at a page
        assert director.estimate_tokens("\n".join(rows)) <= 500
    joined = [row for rows in parts for row in rows]
    assert joined == [row for p in deps.ws.pages() for row in director.page_rows(p)]


def test_a_page_bigger_than_the_budget_is_cut_between_lines_d35(deps: Deps):
    deps.ws.save(page(0, [FILLER] * 30))
    parts = director.script_parts(deps.ws.pages(), budget=200)
    assert len(parts) > 1
    assert all(director.estimate_tokens("\n".join(rows)) <= 200 for rows in parts)
    assert sum(len(rows) for rows in parts) == 31  # the page header and 30 lines


def test_long_chapter_is_summarised_in_parts_with_the_summary_so_far_d35(deps: Deps):
    deps.cfg.memory.close_part_tokens = 500
    long_chapter(deps)
    seen = record(
        deps,
        [
            {
                "summary": "Rudo picks up trash.",
                "open_threads": ["Who is Rudo's father?"],
                "characters": [{"name": "Ludo", "source_name": "ルド", "notes": "a boy"}],
            },
            {
                "summary": "Rudo picks up trash and meets Chiwa.",
                "open_threads": ["Who is Rudo's father?", "Why is Chiwa here?"],
                "characters": [
                    {"name": "Rudo", "source_name": "ルド", "speech_style": "rough"},
                    {"name": "Chiwa", "source_name": "チワ", "notes": "a girl"},
                ],
            },
        ],
    )
    out = director.summarise(deps)

    parts, join = seen[:-1], seen[-1]
    assert len(parts) > 1
    n = len(parts)
    assert [c.tag for c in parts] == [f"chapter_close:{k}/{n}" for k in range(1, n + 1)]
    assert [c.payload["part"] for c in parts] == list(range(1, n + 1))
    for call in parts:
        script = call.user.split("SCRIPT, PART", 1)[1]
        assert director.estimate_tokens(script) <= 500 + 10  # the part's own title line
        assert "comes in parts" in call.system
        assert "for this part only" in call.system  # D36
    assert "THIS CHAPTER SO FAR" not in parts[0].user
    assert "THIS CHAPTER SO FAR" in parts[1].user
    assert "Part 1: Rudo picks up trash." in parts[1].user
    assert "Ludo [ルド]" in parts[1].user  # the characters found so far

    assert join.tag == "chapter_close:join"
    assert out.summary == "The whole chapter."  # the join's, not the last part's (D36)
    assert out.open_threads == ["Why is Chiwa here?"]
    by_source = {c.source_name: c for c in out.characters}
    assert sorted(by_source) == ["チワ", "ルド"]  # one entry per person
    rudo = by_source["ルド"]
    assert (rudo.name, rudo.speech_style, rudo.notes) == ("Rudo", "rough", "a boy")


def test_a_short_chapter_is_still_one_call_d35(deps: Deps):
    deps.ws.save(page(0, ["ルド！", "チワ、うるさい"]))
    seen = record(deps, [{"summary": "x"}])
    director.summarise(deps)
    assert [c.tag for c in seen] == ["chapter_close"]
    assert "comes in parts" not in seen[0].system
    assert "PART" not in seen[0].user


def test_close_of_a_long_chapter_writes_summary_characters_and_snapshot_d35(deps: Deps):
    deps.cfg.memory.close_part_tokens = 500
    long_chapter(deps)
    record(
        deps,
        [
            {"summary": "Part one.", "characters": [{"name": "Rudo", "source_name": "ルド"}]},
            {
                "summary": "A later part.",
                "characters": [
                    {"name": "Chiwa", "source_name": "チワ"},
                    {"name": "Townsperson A", "source_name": "不明"},
                ],
            },
        ],
    )
    report = director.close_chapter(deps, rounds=1)
    assert sorted(c.name for c in deps.memory.characters()) == ["Chiwa", "Rudo"]
    assert deps.memory.recent_summaries(1)[0][1].startswith("The whole chapter.")
    assert report["characters_dropped"] == ["Townsperson A [不明]"]  # D29 still applies
    assert deps.ws.snapshot_path.exists()


# ---- D36: the summary of a chapter closed in parts -----------------------------------------
# Run 7b's re-close: every part summed up only itself, and the last part's summary was stored.

PART_REPLIES = [
    {"summary": "Leguto dies and Rudo is thrown down.", "open_threads": ["Who killed Leguto?"]},
    {"summary": "Engine rescues Rudo.", "open_threads": ["Who killed Leguto?"]},
    {"summary": "Rudo joins the Cleaners.", "open_threads": ["Who killed Leguto?", "A thief"]},
]


def test_join_gets_every_part_summary_in_order_d36(deps: Deps):
    deps.cfg.memory.close_part_tokens = 500
    long_chapter(deps, pages=18)
    seen = record(deps, PART_REPLIES)
    director.summarise(deps)
    parts, join = seen[:-1], seen[-1]
    assert len(parts) >= 3
    last = parts[-1].user  # every earlier part's summary, not just the latest
    assert "Part 1: Leguto dies" in last and "Part 2: Engine rescues" in last
    assert join.tag == "chapter_close:join"
    assert join.payload["mode"] == "summary_join"
    order = [join.user.index(s) for s in ("Leguto dies", "Engine rescues", "Rudo joins")]
    assert order == sorted(order)
    assert "- A thief" in join.user  # the last part's open threads
    assert "SCRIPT" not in join.user  # summaries only: a short call


def test_a_failed_join_keeps_every_part_summary_d36(deps: Deps):
    deps.cfg.memory.close_part_tokens = 500
    long_chapter(deps, pages=18)
    record(deps, PART_REPLIES, join=RouterError("Ollama HTTP 500"))
    out = director.summarise(deps)
    assert out.summary.startswith("Leguto dies and Rudo is thrown down. Engine rescues Rudo.")
    assert out.summary.endswith("Rudo joins the Cleaners.")
    assert out.open_threads == ["Who killed Leguto?", "A thief"]


def test_an_empty_join_or_part_summary_loses_nothing_d36(deps: Deps):
    deps.cfg.memory.close_part_tokens = 500
    long_chapter(deps, pages=18)
    replies = [PART_REPLIES[0], {"summary": "  ", "open_threads": []}, PART_REPLIES[2]]
    seen = record(deps, replies, join={"summary": ""})
    out = director.summarise(deps)
    parts, join = seen[:-1], seen[-1]
    assert join.user.count(", PART ") == len(parts) - 1  # the empty part summary is skipped
    assert out.summary.startswith("Leguto dies and Rudo is thrown down. Rudo joins")


def test_merge_matches_by_name_when_the_source_name_is_missing_d35():
    found: dict[str, CharacterUpdate] = {}
    director.merge_characters(found, [CharacterUpdate(name="Rudo", source_name="ルド")])
    director.merge_characters(found, [CharacterUpdate(name="rudo", notes="the protagonist")])
    director.merge_characters(found, [CharacterUpdate(name="", source_name="")])  # ignored
    assert list(found.values()) == [
        CharacterUpdate(name="rudo", source_name="ルド", notes="the protagonist")
    ]
