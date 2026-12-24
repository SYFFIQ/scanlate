"""The B-MT baseline (`--preset bmt`): TranslateGemma's own prompt, one line at a time, no
image, memory, proofreader or QC; then cleaned and typeset as usual. No GPU: scripted
models and a mock server."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from scanlation import bmt
from scanlation.ablate import DEFAULT, ordered_presets
from scanlation.config import Config, ModelSpec, apply_preset
from scanlation.demo import TRANSLATIONS
from scanlation.graph import run_chapter
from scanlation.router import FakeCall, FakeRouter, OpenAICompatRouter, RouterError
from scanlation.workspace import Workspace

from .conftest import SERIES

# What TranslateGemma 12B's chat_template.jinja renders for a ja -> en text item.
EXPECTED = (
    "You are a professional Japanese (ja) to English (en) translator. Your goal is to "
    "accurately convey the meaning and nuances of the original Japanese text while adhering "
    "to English grammar, vocabulary, and cultural sensitivities.\n"
    "Produce only the English translation, without any additional explanations or "
    "commentary. Please translate the following Japanese text into English:\n\n\n"
    "おはよう、ユキ！"
)


def test_the_prompt_is_the_one_the_model_was_trained_on():
    assert bmt.prompt("  おはよう、ユキ！\n", "ja", "en") == EXPECTED
    assert "Korean (ko) to English (en)" in bmt.prompt("안녕", "ko", "en")
    assert "English (en) to Malay (ms)" in bmt.prompt("Hello", "en", "ms")
    with pytest.raises(ValueError, match="no language name"):
        bmt.prompt("x", "xx", "en")


def test_replies_are_one_clean_line():
    assert bmt.clean_reply(' "Morning,\n Yuki!" ') == "Morning, Yuki!"
    assert bmt.clean_reply("“Hi.”") == "Hi."
    assert bmt.clean_reply("It's") == "It's"


def test_the_preset_switches_everything_else_off(cfg: Config):
    run = apply_preset(cfg, "bmt").pipeline
    assert run.sentence_mt and not (run.use_memory or run.use_image)
    assert not (run.use_proofreader or run.use_qc)
    assert not cfg.pipeline.sentence_mt  # the config itself is untouched
    assert "bmt" in ordered_presets(["bmt", "full"]) and "bmt" not in DEFAULT


def test_a_bmt_run_translates_each_line_alone_and_typesets_it(cfg: Config, raws: Path):
    result = run_chapter(apply_preset(cfg, "bmt"), SERIES, "1-bmt", str(raws))
    assert not result.waiting and result.report is not None
    ws = Workspace(cfg.work_dir, SERIES, "1-bmt")
    calls = [json.loads(line) for line in ws.calls_log.read_text(encoding="utf-8").splitlines()]
    roles = [c["role"] for c in calls]
    assert "translator" not in roles and "qc" not in roles and "proofreader" not in roles
    lines = [b for p in ws.pages() for b in p.blocks if not b.skip]
    assert roles.count("bmt") == len(lines) == 8  # one call a line
    for block in lines:
        assert block.translation == TRANSLATIONS[block.source_text] == block.draft
        assert block.render is not None  # typeset as usual
    assert all(p.images.get("typeset") for p in ws.pages())


def test_each_call_sends_only_the_prompt(tmp_path: Path):
    seen: list[FakeCall] = []

    def model(call: FakeCall) -> str:
        seen.append(call)
        return "Morning, Yuki!"

    from scanlation.config import fake_config
    from scanlation.deps import build_deps
    from scanlation.schema import BBox, PageScript, TextBlock

    cfg = fake_config(str(tmp_path / "work"))
    deps = build_deps(cfg, SERIES, "1", router=FakeRouter(handlers={"bmt": model}))
    try:
        page = PageScript(
            page_id="p001",
            series=SERIES,
            chapter="1",
            index=0,
            width=900,
            height=1280,
            images={"raw": "raw/p001.png"},
            blocks=[
                TextBlock(
                    id="b01",
                    bbox=BBox(x1=10, y1=10, x2=200, y2=200),
                    source_text="おはよう、ユキ！",
                ),
                TextBlock(id="b02", bbox=BBox(x1=300, y1=10, x2=500, y2=200), source_text="！？"),
            ],
        )
        bmt.translate_page(deps, page)
        assert len(seen) == 1  # the punctuation line needs no model
        call = seen[0]
        assert call.system == "" and call.user == EXPECTED and call.images == 0
        assert call.schema is None  # plain text, no JSON
        assert page.blocks[0].translation == "Morning, Yuki!"
        assert page.blocks[1].translation == "!?"
    finally:
        deps.close()


def test_without_a_bmt_model_the_run_says_what_to_set_up(cfg: Config, raws: Path):
    real = cfg.model_copy(deep=True)
    real.models = {"translator": ModelSpec(provider="fake", model="fake")}
    with pytest.raises(RouterError, match="translategemma"):
        bmt.run(_deps(real), [])


def _deps(cfg: Config):
    from scanlation.deps import build_deps

    return build_deps(cfg, SERIES, "1", router=FakeRouter())


def test_the_router_sends_no_system_message_when_there_is_none():
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "Hi."}, "finish_reason": "stop"}]}
        )

    cfg = Config(
        models={
            "bmt": ModelSpec(model="translategemma:12b", json_schema=False, reasoning_effort=None),
            "qc": ModelSpec(model="gemma4:e4b"),
        }
    )
    router = OpenAICompatRouter(cfg, client=httpx.Client(transport=httpx.MockTransport(handler)))
    router._check_context = lambda spec: None  # type: ignore[method-assign]
    router._swap_to = lambda spec: None  # type: ignore[method-assign]
    assert router.chat("bmt", "", EXPECTED).text == "Hi."
    assert bodies[-1]["messages"] == [{"role": "user", "content": EXPECTED}]
    assert "response_format" not in bodies[-1]
    router.chat("qc", "You check.", "x")
    assert [m["role"] for m in bodies[-1]["messages"]] == ["system", "user"]
