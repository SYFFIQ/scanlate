"""The orchestrator end to end, with scripted LLMs: QC loop, human review, ablations,
crash resume, memory across chapters, CLI, UI handlers and metrics."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import cast

import pytest
from PIL import Image

from scanlation import ui
from scanlation.cli import main
from scanlation.config import Config, apply_preset
from scanlation.demo import demo_router
from scanlation.eval import ab_summary, chrf_pp, export_lines, krippendorff_alpha_nominal
from scanlation.graph import pending_review, resume_chapter, run_chapter
from scanlation.memory import SeriesMemory
from scanlation.router import FakeCall, FakeRouter, RouterError
from scanlation.workspace import Workspace

from .conftest import SERIES, make_deps


def run(cfg: Config, router: FakeRouter, raws: Path, chapter: str = "1", **kwargs):
    deps = make_deps(cfg, router, chapter)
    try:
        return run_chapter(cfg, SERIES, chapter, str(raws), deps=deps, **kwargs), deps.ws
    finally:
        deps.close()


def test_full_run_fixes_overflow_through_the_qc_loop(cfg: Config, raws: Path):
    router = demo_router()
    result, ws = run(cfg, router, raws)
    assert not result.waiting
    report = result.report
    assert report is not None
    assert (report["pages"], report["blocks"]) == (2, 8)
    assert report["qc_rounds"] == 1  # one fix round was needed and was enough
    assert report["tickets_by_category"] == {"overflow": 1}
    assert report["unresolved_tickets"] == 0
    assert report["overflow_rate"] == 0 and report["leftover_text_rate"] == 0

    pages = ws.pages()
    huh = next(b for p in pages for b in p.blocks if b.source_text == "えっ？")
    assert huh.draft.startswith("Huh? What on earth")  # translator's first version is kept
    assert huh.translation == "Huh?!"  # the proofreader shortened it after the ticket
    assert huh.render is not None and not huh.render.overflow
    assert all(p.status == "done" for p in pages)
    for page in pages:
        for kind in ("raw", "mask", "clean", "typeset"):
            assert (ws.root / page.images[kind]).exists()
        typeset = Image.open(ws.root / page.images["typeset"])
        clean = Image.open(ws.root / page.images["clean"])
        assert typeset.size == clean.size and typeset.tobytes() != clean.tobytes()

    # one translate call per page, never per bubble; QC ran twice on every page
    modes = [c.payload.get("mode") for c in router.calls]
    assert modes.count("translate") == 2
    assert modes.count("qc") == 4
    assert modes.count("shorten") == 1
    # the translator saw the page image, the proofreader did not
    assert all(c.images == 1 for c in router.calls if c.role == "translator")
    assert all(c.images == 0 for c in router.calls if c.role == "proofreader")


def test_memory_carries_into_the_next_chapter(cfg: Config, raws: Path):
    run(cfg, demo_router(), raws, "1")
    ws = Workspace(cfg.work_dir, SERIES, "1")
    assert ws.snapshot_path.exists()
    memory = SeriesMemory(ws.memory_db)
    locked = {e.term: e.translation for e in memory.glossary("locked")}
    assert locked == {"星ノ宮学園": "Hoshinomiya Academy", "アカネ": "Akane", "ユキ": "Yuki"}
    assert len(memory.lines()) == 8
    assert {c.name for c in memory.characters()} == {"Yuki", "Akane"}
    assert memory.name_consistency() == (6, 6)
    memory.close()

    router = demo_router()
    run(cfg, router, raws, "2")
    prompt = next(c.user for c in router.calls if c.payload.get("mode") == "translate")
    assert "LOCKED GLOSSARY" in prompt and "ユキ => Yuki" in prompt
    assert "STORY SO FAR" in prompt and "CHARACTERS" in prompt
    assert "SIMILAR APPROVED LINES" in prompt


def test_glossary_violation_goes_back_to_the_translator(cfg: Config, raws: Path):
    run(cfg, demo_router(), raws, "1")  # locks ユキ => Yuki
    router = demo_router()
    original = router.handlers["translator"]

    def sloppy(call: FakeCall):
        out = cast(dict, original(call))
        if call.payload["mode"] == "translate":
            for line in out["lines"]:
                line["translation"] = line["translation"].replace("Yuki", "Yukie")
        else:  # revise: QC told us which term to use
            assert any("Yuki" in (t["suggestion"] or "") for t in call.payload["tickets"])
            for line in out["lines"]:
                line["translation"] = line["translation"].replace("Yukie", "Yuki")
        return out

    router.handlers["translator"] = sloppy
    result, ws = run(cfg, router, raws, "2")
    assert not result.waiting
    assert result.report is not None
    assert result.report["tickets_by_source"]["glossary_check"] == 2
    assert result.report["unresolved_tickets"] == 0
    assert not any("Yukie" in b.translation for p in ws.pages() for b in p.blocks)
    assert sum(1 for c in router.calls if c.payload.get("mode") == "revise") == 2


def stubborn_router() -> FakeRouter:
    """A QC model that keeps flagging one line, so the loop cannot converge."""
    router = demo_router()

    def qc(call: FakeCall):
        first = call.payload["lines"][0]["id"]
        return {
            "issues": [
                {
                    "block_id": first,
                    "category": "accuracy",
                    "severity": "major",
                    "message": "Tone is wrong.",
                    "suggestion": "Be more casual.",
                },
                {
                    "block_id": "b99",
                    "category": "accuracy",
                    "severity": "major",
                    "message": "Points at a line that does not exist.",
                },
            ]
        }

    router.handlers["qc"] = qc
    return router


def test_ticket_the_translator_keeps_goes_to_a_human_without_more_rounds(cfg: Config, raws: Path):
    """D17: the stubborn reviewer flags one line every round; the translator's fix keeps
    the line. Sending the same ticket again would change nothing, so the run asks a
    person after the first fix round instead of using up every round."""
    router = stubborn_router()
    result, ws = run(cfg, router, raws)
    assert result.waiting and result.report is None
    assert result.state["round"] == 1 < cfg.pipeline.max_qc_rounds
    interrupt = result.interrupt
    assert interrupt is not None
    assert {t["page_id"] for t in interrupt["tickets"]} == {"p001", "p002"}
    assert all(t["block_id"] != "b99" for t in interrupt["tickets"])  # hallucinated id dropped
    assert all(t["tries"] == 1 for t in interrupt["tickets"])
    assert sum(1 for c in router.calls if c.payload.get("mode") == "qc") == 2 * 2
    assert sum(1 for c in router.calls if c.payload.get("mode") == "revise") == 2
    page = ws.load("p001")
    assert len([t for t in page.tickets if t.source == "llm"]) == 1  # the repeat is not new

    deps = make_deps(cfg, router)
    try:
        assert pending_review(deps)
        edits = {"p001": {"b01": "Mornin', Yuki!"}}
        done = resume_chapter(cfg, SERIES, "1", {"action": "edit", "edits": edits}, deps=deps)
        assert not pending_review(deps)
    finally:
        deps.close()
    assert not done.waiting and done.report is not None
    assert done.report["unresolved_tickets"] == 0
    page = ws.load("p001")
    block = page.block("b01")
    assert block is not None and block.translation == "Mornin', Yuki!"
    assert block.render is not None and " ".join(block.render.lines) == "MORNIN', YUKI!"
    assert {t.status for t in page.tickets} == {"addressed", "resolved"}


def nitpicking_router() -> FakeRouter:
    """A reviewer that always finds something new to say about the first line, and a
    translator that rewrites the line every time it is asked (Test 3's "a bit stiff")."""
    router = demo_router()
    original = router.handlers["translator"]

    def qc(call: FakeCall):
        first = call.payload["lines"][0]
        return {
            "issues": [
                {
                    "block_id": first["id"],
                    "category": "accuracy",
                    "severity": "major",
                    "message": f"'{first['translation']}' is a bit stiff.",
                    "suggestion": first["translation"] + " (punchier)",
                }
            ]
        }

    def translator(call: FakeCall):
        if call.payload["mode"] != "revise":
            return original(call)
        return {
            "lines": [
                {"id": item["id"], "translation": item["translation"] + " Really."}
                for item in call.payload["lines"]
            ],
            "new_terms": [],
        }

    router.handlers["qc"] = qc
    router.handlers["translator"] = translator
    return router


def test_qc_cannot_argue_a_line_forever(cfg: Config, raws: Path):
    """D17: after one revision for an LLM ticket, later opinions on that line are minor
    notes, so the chapter closes instead of pausing with a ticket per page."""
    router = nitpicking_router()
    result, ws = run(cfg, router, raws)
    assert not result.waiting and result.report is not None
    assert result.report["qc_rounds"] == 1
    assert result.report["unresolved_tickets"] == 0
    assert result.report["qc_notes"] == 2  # one per page, kept for a reader
    assert sum(1 for c in router.calls if c.payload.get("mode") == "revise") == 2
    note = next(t for t in ws.load("p001").tickets if t.status == "open")
    assert note.severity == "minor" and note.round == 1
    # the reviewer was told the line had already been revised
    second = [c for c in router.calls if c.payload.get("mode") == "qc"][2]
    assert "revised after QC" in second.user


def test_loop_stops_after_max_rounds_and_asks_a_human(cfg: Config, raws: Path):
    cfg.pipeline.qc_line_revisions = 5  # let the reviewer send the line back every round
    router = nitpicking_router()
    result, _ = run(cfg, router, raws)
    assert result.waiting and result.report is None
    assert result.state["round"] == cfg.pipeline.max_qc_rounds == 2
    assert sum(1 for c in router.calls if c.payload.get("mode") == "qc") == 2 * 3
    assert interrupt_pages(result) == {"p001", "p002"}


def interrupt_pages(result) -> set[str]:
    return {t["page_id"] for t in (result.interrupt or {}).get("tickets", [])}


def test_human_review_never_releases_with_escalated_tickets(cfg: Config, raws: Path):
    cfg.pipeline.human_review = "never"
    result, ws = run(cfg, stubborn_router(), raws)
    assert not result.waiting and result.report is not None
    assert result.report["unresolved_tickets"] == 2
    assert "escalated" in {t.status for t in ws.load("p001").tickets}


def test_b1_baseline_is_one_call_per_page(cfg: Config, raws: Path):
    router = demo_router()
    result, ws = run(apply_preset(cfg, "b1"), router, raws)
    assert not result.waiting
    assert [c.role for c in router.calls] == ["translator", "translator"]
    assert not ws.memory_db.exists()  # the no-memory ablation never touches the series database
    assert "LOCKED" not in router.calls[0].user
    huh = next(b for p in ws.pages() for b in p.blocks if b.source_text == "えっ？")
    assert huh.render is not None and huh.render.overflow  # nobody caught the overflow
    assert result.report is not None and result.report["overflow_rate"] == pytest.approx(1 / 8)


def test_no_image_ablation_sends_text_only(cfg: Config, raws: Path):
    router = demo_router()
    run(apply_preset(cfg, "no_image"), router, raws)
    assert all(c.images == 0 for c in router.calls)


def test_crashed_run_continues_from_its_checkpoint(cfg: Config, raws: Path):
    router = demo_router()
    working = router.handlers["proofreader"]

    def crash(call: FakeCall):
        raise RouterError("model server went away")

    router.handlers["proofreader"] = crash
    with pytest.raises(RouterError):
        run(cfg, router, raws)
    before = len([c for c in router.calls if c.role == "translator"])
    assert before == 2

    router.handlers["proofreader"] = working
    result, _ = run(cfg, router, raws, continue_after_crash=True)
    assert not result.waiting and result.report is not None
    # translation was not redone: the run picked up at the proofreader
    assert len([c for c in router.calls if c.payload.get("mode") == "translate"]) == 2


def test_cli_demo(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    assert main(["demo", "--out", str(tmp_path / "demo")]) == 0
    out = capsys.readouterr().out
    assert "Done." in out and "unresolved tickets 0" in out
    work = tmp_path / "demo" / "work"
    assert main(["glossary", "--series", "Demo Series", "--work-dir", str(work), "--fake"]) == 0
    assert "Name consistency: 6/6" in capsys.readouterr().out
    lines = tmp_path / "lines.jsonl"
    args = ["--series", "Demo Series", "--chapter", "1", "--work-dir", str(work), "--fake"]
    assert main(["export", *args, "--out", str(lines)]) == 0
    refs = tmp_path / "refs.txt"
    rows = [json.loads(x) for x in lines.read_text(encoding="utf-8").splitlines()]
    refs.write_text("\n".join(r["translation"] for r in rows), encoding="utf-8")
    capsys.readouterr()
    assert main(["score", "--hyp", str(lines), "--ref", str(refs)]) == 0
    assert "chrF++: 100.00" in capsys.readouterr().out


def test_cli_run_pauses_then_resume_approves(
    cfg: Config, raws: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setattr("scanlation.demo.demo_router", lambda log_path=None: stubborn_router())
    args = ["--series", SERIES, "--chapter", "1", "--work-dir", cfg.work_dir, "--fake"]
    assert main(["run", *args, "--input", str(raws)]) == 2
    assert "Paused for human review" in capsys.readouterr().out
    assert main(["resume", *args]) == 0
    assert "Done." in capsys.readouterr().out


def test_ui_handlers(cfg: Config, raws: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ui, "get_config", lambda path, fake, preset=None: cfg)
    # The pages with their OCR sidecars: without them every bubble reads empty, and since
    # D3 an unread bubble pauses the run for a person instead of vanishing.
    files = [str(p) for p in sorted([*raws.glob("*.png"), *raws.glob("*.truth.json")])]
    status, images, script, tickets = ui.run_handler("", SERIES, "7", None, str(raws), "full", True)
    assert status.startswith("Done") and len(images) == 2 and len(script) == 8
    assert tickets and tickets[0][4] == "overflow"

    script[0][3] = "Good morning, Yuki!"
    status, _, script2, _ = ui.review_handler("", SERIES, "7", True, script)
    assert status == "Re-typeset 1 page(s)."
    assert script2[0][3] == "Good morning, Yuki!"
    assert ui.review_handler("", SERIES, "7", True, script2)[0] == "No changes."

    message, rows = ui.glossary_handler("", SERIES, True)
    assert "Name consistency" in message and len(rows) == 3
    message, rows = ui.glossary_handler("", SERIES, True, "ユキ=Yukiko")
    assert "Lines still using the old form" in message

    assert ui.run_handler("", "", "1", None, "", "full", True)[0].startswith("Enter a series")
    assert (
        "Run failed"
        in ui.run_handler("", SERIES, "8", None, str(tmp_path / "nope"), "full", True)[0]
    )
    assert files  # uploads path is exercised below
    status, images, _, tickets = ui.run_handler("", SERIES, "9", files, "", "full", True)
    assert len(images) == 2
    # The glossary edit above locked ユキ as "Yukiko"; the scripted translator still writes
    # "Yuki", so the glossary check holds chapter 9 for review.
    assert status.startswith("Paused") and "terminology" in {t[4] for t in tickets}


def test_ui_builds():
    pytest.importorskip("gradio")
    assert ui.build_app() is not None


def test_blind_ab_study(tmp_path: Path):
    a, b = tmp_path / "A", tmp_path / "B"
    for folder in (a, b):
        folder.mkdir()
        for n in range(1, 5):
            Image.new("RGB", (8, 8)).save(folder / f"p{n:03d}.png")
    votes = tmp_path / "votes.csv"
    for rater, prefers in (("r1", "A"), ("r2", "A"), ("r3", "B")):
        state = ui.ab_start(str(a), str(b), rater, str(votes))
        while state["index"] < len(state["items"]):
            left, right, label = ui.ab_current(state)
            assert left and right and label.startswith("Page")
            item = state["items"][state["index"]]
            a_is_left = item["a_left"]
            state = ui.ab_vote(state, "left" if (prefers == "A") == a_is_left else "right")
        assert ui.ab_current(state)[2].startswith("Finished")
    summary = ab_summary(votes)
    assert summary["items"] == 4 and summary["votes"] == 12
    assert summary["win_rate"]["A"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        ui.ab_start(str(a), str(tmp_path / "missing"), "r1", str(votes))


def test_metrics():
    assert chrf_pp(["hello there"], ["hello there"]) == pytest.approx(100.0)
    assert chrf_pp(["hello there"], ["completely different"]) < 30
    # Worked binary example from Krippendorff (2011): alpha = 0.095
    a = [0, 1, 0, 0, 0, 0, 0, 0, 1, 0]
    b = [1, 1, 1, 0, 0, 1, 0, 0, 0, 0]
    assert krippendorff_alpha_nominal(list(zip(a, b, strict=True))) == pytest.approx(
        0.0952, abs=1e-3
    )
    assert krippendorff_alpha_nominal([["x", "x"], ["y", "y"]]) == 1.0
    assert math.isnan(krippendorff_alpha_nominal([["x", None]]))


def test_export_lines(cfg: Config, raws: Path):
    _, ws = run(cfg, demo_router(), raws)
    rows = export_lines(ws)
    assert len(rows) == 8 and all(r["typeset"] for r in rows)
    assert {"source", "draft", "translation"} <= rows[0].keys()


def test_rerun_pinned_to_a_snapshot_leaves_live_memory_alone(cfg: Config, raws: Path):
    run(cfg, demo_router(), raws, "1")
    ws1 = Workspace(cfg.work_dir, SERIES, "1")
    live = SeriesMemory(ws1.memory_db)
    live.lock_term("先輩", "upperclassman")  # a later change the pinned rerun must not see
    lines_before = len(live.lines())
    live.close()

    router = demo_router()
    result = run_chapter(cfg, SERIES, "2-rerun", str(raws), memory_db=str(ws1.snapshot_path))
    assert not result.waiting
    ws2 = Workspace(cfg.work_dir, SERIES, "2-rerun")
    pinned = SeriesMemory(ws2.pinned_memory_db)
    assert "先輩" not in {e.term for e in pinned.glossary()}
    assert len(pinned.lines()) == lines_before + 8  # the rerun wrote to its own copy
    pinned.close()
    live = SeriesMemory(ws1.memory_db)
    assert len(live.lines()) == lines_before
    live.close()
    assert router.calls == []  # run_chapter built its own demo router from the fake config


def test_manual_locking_reports_candidates(cfg: Config, raws: Path):
    cfg.memory.auto_lock = False
    result, ws = run(cfg, demo_router(), raws)
    assert result.report is not None
    assert result.report["newly_locked_terms"] == []
    assert len(result.report["lock_candidates"]) == 3
    memory = SeriesMemory(ws.memory_db)
    assert memory.glossary("locked") == []
    memory.close()


def test_qc_and_fix_separate_vision_from_llm_for_vram_d55(
    cfg: Config, raws: Path, monkeypatch: pytest.MonkeyPatch
):
    """D55: QC must unload any resident LLM, run leftover detection across all pages, then
    release vision models BEFORE any LLM QC call loads — so RT-DETR and Gemma/Qwen never
    co-reside in 10 GB VRAM."""
    from scanlation.agents import qc as qc_agent

    events: list[str] = []
    router = demo_router()
    orig_chat = router.chat

    def tracked_chat(role, *args, **kwargs):
        if role == "qc":
            events.append("llm_qc")
        return orig_chat(role, *args, **kwargs)

    def tracked_unload():
        events.append("unload_llm")

    router.chat = tracked_chat  # type: ignore[method-assign]
    router.unload_all = tracked_unload  # type: ignore[method-assign]
    orig_leftover = qc_agent.check_leftover

    def tracked_leftover(d, page, make):
        events.append("leftover_detect")
        return orig_leftover(d, page, make)

    monkeypatch.setattr(qc_agent, "check_leftover", tracked_leftover)
    deps = make_deps(cfg, router, "1")
    orig_release = deps.release_vision

    def tracked_release():
        events.append("release_vision")
        orig_release()

    deps.release_vision = tracked_release  # type: ignore[method-assign]
    try:
        run_chapter(cfg, SERIES, "1", str(raws), deps=deps)
    finally:
        deps.close()

    # In QC round 0, unload_llm happens before leftover_detect, and release_vision happens
    # strictly between all leftover_detect calls and all llm_qc calls.
    first_qc = events.index("llm_qc")
    last_release_before_qc = max(
        i for i, e in enumerate(events[:first_qc]) if e == "release_vision"
    )
    last_detect_before_qc = max(
        i for i, e in enumerate(events[:first_qc]) if e == "leftover_detect"
    )
    last_unload_before_detect = max(
        i for i, e in enumerate(events[:last_detect_before_qc]) if e == "unload_llm"
    )
    assert last_unload_before_detect < last_detect_before_qc < last_release_before_qc < first_qc
