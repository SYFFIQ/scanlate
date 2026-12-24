"""D33 (run 8 on the 3080): Qwen3.5-9B as QC wrote a comment on every line, hit max_tokens
(2048) on 8 of 321 pages, and on p166 twice in a row, so the router raised and the whole
chapter stopped after 57 minutes. One page's unusable QC reply must not end the run: the
complete issues before the cut are kept, and the page gets a note for the reviewer."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from scanlation.agents import qc
from scanlation.config import Config, ModelSpec, default_config
from scanlation.demo import demo_router
from scanlation.deps import Deps
from scanlation.graph import run_chapter
from scanlation.router import (
    FakeCall,
    OpenAICompatRouter,
    ReplyError,
    RouterError,
    salvage_items,
)
from scanlation.schema import QCOut

from .conftest import SERIES, make_deps
from .test_test3_fixes import block, make_page, qc_deps

# the shape of run 8's p166 reply: two whole issues, then cut inside the third
CUT = (
    '{"issues": [{"block_id": "b01", "category": "accuracy", "severity": "major", '
    '"message": "Wrong speaker.", "suggestion": "Hey, Regto!"}, '
    '{"block_id": "b02", "category": "style", "severity": "minor", "message": "Flat."},\n'
    '  {"block_id": "b03", "category": "accuracy", "severity": "major", "message": "The '
    "translation 'What's with the old man?!' lacks the emotional intensity"
)


def test_salvage_items_keeps_the_complete_objects_before_the_cut():
    assert [i["block_id"] for i in salvage_items(CUT, "issues")] == ["b01", "b02"]
    fenced = "<think>hmm</think>\n```json\n" + CUT  # the fence never closes
    assert len(salvage_items(fenced, "issues")) == 2
    assert salvage_items('{"issues": [', "issues") == []
    assert salvage_items("I could not review this page.", "issues") == []
    assert len(salvage_items(CUT.replace("The translation", "") + '"}]}', "issues")) == 3


def _reply(content: str, finish: str = "stop") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 2048},
        },
    )


def _router(handler) -> OpenAICompatRouter:
    cfg = default_config()
    cfg.models = {"default": ModelSpec(model="m1", max_tokens=2048)}
    return OpenAICompatRouter(cfg, client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_router_says_a_reply_was_cut_off_and_keeps_both_replies():
    bodies: list[dict] = []

    def cut(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _reply(CUT, finish="length")

    with pytest.raises(ReplyError, match="not valid JSON") as caught:
        _router(cut).chat("qc", "s", "u", schema=QCOut)
    assert isinstance(caught.value, RouterError)  # callers that catch RouterError still do
    assert caught.value.replies == [CUT, CUT]
    retry = bodies[1]["messages"][-1]["content"]
    assert "cut off at the 2048-token limit" in retry and "shorter" in retry


def test_qc_keeps_the_complete_issues_of_a_cut_off_reply(deps: Deps):
    page = make_page(
        [
            block("b01", "きけよレグト", "Listen to Chiwa..."),
            block("b02", "そうか", "I see."),
            block("b03", "何だこのジジィ！？", "What's with the old man?!"),
        ]
    )
    deps.router.handlers["qc"] = lambda call: CUT  # type: ignore[attr-defined]
    deps.cfg.pipeline.use_image = False
    qc.check_llm(deps, page, qc.TicketMaker(page, 1))  # no exception: the run goes on
    lines = [(t.block_id, t.category, t.severity) for t in page.tickets if t.block_id]
    assert lines == [("b01", "accuracy", "major"), ("b02", "style", "minor")]
    note = next(t for t in page.tickets if t.category == "qc_unchecked")
    assert (note.severity, note.route, note.block_id) == ("minor", "human", None)
    assert "2 complete issue(s) kept" in note.message


def test_qc_notes_a_page_it_could_not_review(deps: Deps):
    page = make_page([block("b01", "そうか", "I see.")])
    deps.router.handlers["qc"] = lambda call: "Sorry, I cannot help."  # type: ignore[attr-defined]
    deps.cfg.pipeline.use_image = False
    qc.check_llm(deps, page, qc.TicketMaker(page, 0))
    assert [t.category for t in page.tickets] == ["qc_unchecked"]
    assert "not reviewed by the LLM" in page.tickets[0].message
    assert not page.open_tickets("major")  # a note, not a blocker


def test_server_errors_still_stop_the_run(deps: Deps):
    page = make_page([block("b01", "そうか", "I see.")])

    def gone(call: FakeCall):
        raise RouterError("model server went away")

    deps.router.handlers["qc"] = gone  # type: ignore[attr-defined]
    deps.cfg.pipeline.use_image = False
    with pytest.raises(RouterError, match="went away"):
        qc.check_llm(deps, page, qc.TicketMaker(page, 0))


def test_a_cut_off_qc_reply_does_not_stop_the_chapter(cfg: Config, raws: Path):
    router = demo_router()
    review = router.handlers["qc"]

    def cut_on_the_first_page(call: FakeCall):
        return CUT if call.tag.startswith("p001:") else review(call)

    router.handlers["qc"] = cut_on_the_first_page
    deps = make_deps(cfg, router)
    try:
        result = run_chapter(cfg, SERIES, "1", str(raws), deps=deps)
        assert result.state.get("report") is not None or result.waiting  # it finished
        p001 = deps.ws.load("p001")
        assert any(t.category == "qc_unchecked" for t in p001.tickets)
    finally:
        deps.close()


def test_qc_prompt_asks_for_problems_only():
    from scanlation import prompts

    assert "never add an issue to say a line is fine" in prompts.QC_SYSTEM
    assert "under 30 words" in prompts.QC_SYSTEM


def test_existing_qc_helper_still_works(deps: Deps):
    # qc_deps (the scripted reviewer other tests use) is unaffected by the salvage path
    page = make_page([block("b01", "そうか", "I see.")])
    qc_deps(deps, [{"block_id": "b01", "severity": "major", "message": "Wrong."}])
    qc.check_llm(deps, page, qc.TicketMaker(page, 0))
    assert [t.category for t in page.tickets] == ["accuracy"]
