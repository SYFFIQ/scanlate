"""Schema, config, router and series memory."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from PIL import Image

from scanlation.config import ModelSpec, apply_preset, default_config, load_config
from scanlation.memory import MemorySlice, PastLine, SeriesMemory, embed, estimate_tokens
from scanlation.router import OpenAICompatRouter, RouterError, extract_json
from scanlation.schema import BBox, PageScript, TextBlock, Ticket, TranslationOut

REPO = Path(__file__).resolve().parents[1]


# ---- schema ------------------------------------------------------------------------------


def test_bbox_geometry():
    a = BBox(x1=0, y1=0, x2=10, y2=10)
    b = BBox(x1=5, y1=5, x2=15, y2=15)
    assert a.area == 100
    assert a.intersection(b) == 25
    assert a.iou(b) == pytest.approx(25 / 175)
    assert a.pad(5, 12, 12).as_tuple() == (0, 0, 12, 12)
    assert a.shrink(0.5).as_tuple() == (2, 2, 8, 8)
    assert a.contains_point(9.5, 0) and not a.contains_point(10, 0)


def test_page_script_roundtrip(tmp_path: Path):
    page = PageScript(
        page_id="p001",
        series="s",
        chapter="1",
        index=0,
        blocks=[TextBlock(id="b01", bbox=BBox(x1=0, y1=0, x2=5, y2=5), source_text="こんにちは")],
        tickets=[
            Ticket(id="t1", page_id="p001", category="fluency", severity="minor", message="m"),
            Ticket(id="t2", page_id="p001", category="accuracy", severity="major", message="m"),
        ],
    )
    path = tmp_path / "scripts" / "p001.json"
    page.save(path)
    loaded = PageScript.load(path)
    assert loaded == page
    assert "こんにちは" in path.read_text(encoding="utf-8")  # stored readable, not escaped
    assert [t.id for t in loaded.open_tickets("major")] == ["t2"]
    assert len(loaded.open_tickets("minor")) == 2


# ---- config ------------------------------------------------------------------------------


def test_shipped_config_loads_and_matches_defaults():
    cfg = load_config(REPO / "config" / "pipeline.yaml")
    assert cfg.model_for("translator").model == "qwen3.5:9b"
    assert cfg.model_for("translator").vision is True
    assert cfg.model_for("proofreader").vision is False
    assert cfg.model_for("qc").model != cfg.model_for("translator").model
    assert cfg.model_dump() == default_config().model_dump()


def test_presets_are_switches():
    cfg = default_config()
    b1 = apply_preset(cfg, "b1")
    assert (b1.pipeline.use_memory, b1.pipeline.use_proofreader, b1.pipeline.use_qc) == (
        False,
        False,
        False,
    )
    assert cfg.pipeline.use_qc is True  # original untouched
    with pytest.raises(ValueError):
        apply_preset(cfg, "nope")


# ---- router ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "reply",
    [
        '{"lines": []}',
        'Sure!\n```json\n{"lines": []}\n```',
        '<think>hmm { not json }</think>{"lines": []}',
        'Here you go: {"lines": []} hope it helps',
    ],
)
def test_extract_json_handles_model_chatter(reply: str):
    assert json.loads(extract_json(reply)) == {"lines": []}


def test_extract_json_rejects_plain_text():
    with pytest.raises(ValueError):
        extract_json("no json here")


def _router(handler, **spec_kwargs) -> OpenAICompatRouter:
    cfg = default_config()
    cfg.models = {"default": ModelSpec(model="m1", **spec_kwargs)}
    return OpenAICompatRouter(cfg, client=httpx.Client(transport=httpx.MockTransport(handler)))


def _reply(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3},
        },
    )


def test_router_request_shape(tmp_path: Path):
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        assert request.url.path == "/v1/chat/completions"
        return _reply('{"lines": [{"id": "b01", "translation": "Hi"}]}')

    image = tmp_path / "page.png"
    Image.new("RGB", (2000, 1000), "white").save(image)
    result = _router(handler, vision=True).chat(
        "translator", "sys", "user", images=[image], schema=TranslationOut
    )
    body = seen[0]
    assert body["model"] == "m1"
    assert body["reasoning_effort"] == "none"
    assert body["response_format"]["type"] == "json_schema"
    parts = body["messages"][1]["content"]
    assert parts[0] == {"type": "text", "text": "user"}
    assert parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert isinstance(result.parsed, TranslationOut)
    assert result.parsed.lines[0].translation == "Hi"
    assert (result.prompt_tokens, result.completion_tokens) == (7, 3)


def test_router_text_only_model_gets_no_image(tmp_path: Path):
    def handler(request: httpx.Request) -> httpx.Response:
        assert isinstance(json.loads(request.content)["messages"][1]["content"], str)
        return _reply("ok")

    image = tmp_path / "page.png"
    Image.new("RGB", (10, 10)).save(image)
    assert _router(handler, vision=False).chat("x", "s", "u", images=[image]).text == "ok"


def test_router_retries_once_on_bad_json_then_fails():
    calls = []

    def bad_then_good(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        return _reply("not json" if len(calls) == 1 else '{"lines": []}')

    result = _router(bad_then_good).chat("x", "s", "u", schema=TranslationOut)
    assert isinstance(result.parsed, TranslationOut)
    assert len(calls) == 2 and len(calls[1]["messages"]) == 4  # error fed back to the model

    with pytest.raises(RouterError, match="not valid JSON"):
        _router(lambda r: _reply("still not json")).chat("x", "s", "u", schema=TranslationOut)


def test_router_falls_back_when_server_rejects_json_schema():
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if "response_format" in body:
            return httpx.Response(400, json={"error": "response_format is not supported"})
        return _reply('{"lines": []}')

    router = _router(handler)
    assert isinstance(router.chat("x", "s", "u", schema=TranslationOut).parsed, TranslationOut)
    router.chat("x", "s", "u", schema=TranslationOut)
    # first call: rejected then retried without the schema; second call: no schema sent at all
    assert ["response_format" in b for b in bodies] == [True, False, False]


def test_router_explains_unreachable_server():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(RouterError, match="ollama pull m1"):
        _router(handler).chat("x", "s", "u")


def test_router_unloads_previous_ollama_model_on_switch():
    paths: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append((request.url.path, json.loads(request.content)))
        return _reply("ok")

    cfg = default_config()
    router = OpenAICompatRouter(cfg, client=httpx.Client(transport=httpx.MockTransport(handler)))
    router.chat("translator", "s", "u")
    router.chat("proofreader", "s", "u")  # same model: no unload
    router.chat("qc", "s", "u")  # different model: unload qwen first
    assert [p for p, _ in paths] == [
        "/v1/chat/completions",
        "/v1/chat/completions",
        "/api/generate",
        "/v1/chat/completions",
    ]
    assert paths[2][1] == {"model": "qwen3.5:9b", "keep_alive": 0}


# ---- memory ------------------------------------------------------------------------------


@pytest.fixture
def memory():
    mem = SeriesMemory()
    mem.ensure_series("s", "ja", "en")
    yield mem
    mem.close()


def test_glossary_lifecycle(memory: SeriesMemory):
    assert memory.propose_term("星ノ宮学園", "Hoshinomiya Academy", "place")
    assert memory.propose_term("星ノ宮学園", "Star Palace School")
    assert not memory.propose_term("", "x")
    memory.bump_seen("星ノ宮学園へようこそ")
    memory.bump_seen("星ノ宮学園の生徒")
    assert memory.lock_candidates(2) == []  # two competing translations: a human must choose

    memory.lock_term("星ノ宮学園", "Hoshinomiya Academy")
    statuses = {e.translation: e.status for e in memory.glossary()}
    assert statuses == {"Hoshinomiya Academy": "locked", "Star Palace School": "deprecated"}
    assert not memory.propose_term("星ノ宮学園", "Another")  # locked terms ignore new proposals
    assert [e.translation for e in memory.terms_in("ここは星ノ宮学園だ")] == ["Hoshinomiya Academy"]


def test_auto_lock_candidates_and_alias(memory: SeriesMemory):
    memory.propose_term("アカネ", "Akane", "name")
    memory.add_alias("アカネ", "茜")
    memory.bump_seen("茜さん")
    assert memory.lock_candidates(2) == []
    memory.bump_seen("アカネ先輩")
    assert [e.term for e in memory.lock_candidates(2)] == ["アカネ"]


def test_changing_locked_term_lists_lines_to_fix(memory: SeriesMemory):
    memory.lock_term("生徒会長", "student council president")
    memory.add_line("1", "p001", "b01", "生徒会長だ", "I'm the student council president.")
    memory.add_line("1", "p001", "b02", "おはよう", "Morning.")
    assert memory.name_consistency() == (1, 1)
    stale = memory.change_locked_term("生徒会長", "council chair")
    assert stale == [("1", "p001", "b01")]
    assert memory.name_consistency() == (0, 1)


def test_similar_lines_and_embedding(memory: SeriesMemory):
    assert embed("abc") @ embed("abc") == pytest.approx(1.0)
    memory.add_line("1", "p001", "b01", "まって、アカネ先輩！", "Wait, Akane-senpai!")
    memory.add_line("1", "p001", "b02", "今日は天気がいい", "Nice weather today.")
    found = memory.similar_lines("はい、アカネ先輩！", k=1)
    assert [p.target for p in found] == ["Wait, Akane-senpai!"]
    assert memory.similar_lines("xyz", k=3) == []


def test_retrieve_and_budget_order(memory: SeriesMemory):
    memory.lock_term("ユキ", "Yuki", "name")
    memory.upsert_character("Yuki", "ユキ", "casual")
    memory.add_summary("1", "Yuki arrives. " * 40, ["who is Akane"])
    memory.add_line("1", "p001", "b01", "ユキ、こっちだ！", "Yuki, over here!")
    page_text = "おはよう\nユキ、こっちに来て！"
    piece = memory.retrieve(page_text, chapter="2", previous_page=[("やあ", "Hey")])
    assert [g.term for g in piece.locked] == ["ユキ"]
    assert [c.name for c in piece.characters] == ["Yuki"]
    full = piece.render(5000)
    for heading in ("LOCKED GLOSSARY", "CHARACTERS", "STORY SO FAR", "PREVIOUS PAGE", "SIMILAR"):
        assert heading in full
    tight = piece.render(60)
    assert "SIMILAR" not in tight  # dropped first
    assert "ユキ => Yuki" in tight and "CHARACTERS" in tight  # never dropped
    assert estimate_tokens(tight) < estimate_tokens(full)
    # the current chapter's own summary is not fed back in
    assert memory.retrieve("ユキ", chapter="1").summaries == []


def test_empty_slice_renders_nothing():
    assert MemorySlice().render() == ""
    assert MemorySlice().is_empty()
    assert not MemorySlice(similar=[PastLine("a", "b", "1", 0.9)]).is_empty()


def test_snapshot_is_independent_copy(tmp_path: Path):
    memory = SeriesMemory(tmp_path / "memory.sqlite")
    memory.ensure_series("s", "ja", "en")
    memory.lock_term("ユキ", "Yuki")
    snap = memory.snapshot(tmp_path / "snapshots" / "after_1.sqlite")
    memory.lock_term("アカネ", "Akane")
    memory.close()
    frozen = SeriesMemory(snap)
    assert [e.term for e in frozen.glossary()] == ["ユキ"]
    frozen.close()
