"""Phase 6, edit log: every change a person makes, with the old text, the new text and the
time, one file per chapter. Edits still reach series memory (D5). No GPU."""

from __future__ import annotations

import json
from pathlib import Path

from scanlation.config import Config
from scanlation.deps import build_deps
from scanlation.edit_log import Change, line_history, log_approval, log_changes, read_log
from scanlation.graph import apply_edits, paused_at, resume_chapter, run_chapter
from scanlation.gui import services
from scanlation.memory import SeriesMemory
from scanlation.workspace import Workspace

from .conftest import SERIES


def paused_run(cfg: Config, raws: Path) -> Workspace:
    cfg.pipeline.human_review = "always"
    result = run_chapter(cfg, SERIES, "1", str(raws))
    assert result.waiting
    return Workspace(cfg.work_dir, SERIES, "1")


def first_line(ws: Workspace) -> tuple[str, str]:
    block = ws.load("p001").ordered()[0]
    return block.id, block.translation


def test_edits_at_the_pause_are_logged_with_the_old_text_and_the_pause(cfg: Config, raws: Path):
    ws = paused_run(cfg, raws)
    block_id, machine = first_line(ws)
    deps = build_deps(cfg, SERIES, "1")
    try:
        assert paused_at(deps) is not None
    finally:
        deps.close()
    edits = {"p001": {block_id: "Mornin'!"}, "p002": {}}
    done = resume_chapter(cfg, SERIES, "1", {"action": "edit", "edits": edits})
    assert not done.waiting
    edit, approve = read_log(ws)
    assert (edit["event"], edit["page_id"], edit["block_id"], edit["field"]) == (
        "edit",
        "p001",
        block_id,
        "translation",
    )
    assert (edit["old"], edit["new"], edit["where"]) == (machine, "Mornin'!", "pause")
    assert edit["time"] and edit["ts"] > 0
    assert approve["event"] == "approve" and approve["edits"] == 1
    assert 0 < approve["paused_at"] <= approve["ts"]  # how long the chapter waited


def test_an_approval_without_edits_is_logged_too(cfg: Config, raws: Path):
    ws = paused_run(cfg, raws)
    resume_chapter(cfg, SERIES, "1")
    assert [(e["event"], e["edits"]) for e in read_log(ws)] == [("approve", 0)]


def test_edits_after_the_run_are_logged_and_still_reach_memory_d5(cfg: Config, raws: Path):
    assert run_chapter(cfg, SERIES, "1", str(raws)).report is not None
    ws = Workspace(cfg.work_dir, SERIES, "1")
    block_id, machine = first_line(ws)
    deps = build_deps(cfg, SERIES, "1")
    try:
        apply_edits(deps, {"p001": {block_id: machine}})  # no change: nothing logged
        assert read_log(ws) == []
        apply_edits(deps, {"p001": {block_id: "Mornin'!"}})
        apply_edits(deps, {"p001": {block_id: "Morning!"}})
    finally:
        deps.close()
    history = line_history(ws, "p001", block_id)
    assert [(e["old"], e["new"], e["where"]) for e in history] == [
        (machine, "Mornin'!", "after"),
        ("Mornin'!", "Morning!", "after"),
    ]
    memory = SeriesMemory(ws.memory_db)
    try:
        assert "Morning!" in {r["target"] for r in memory.lines()}  # D5 as before
    finally:
        memory.close()


def test_a_source_correction_in_the_app_is_logged(cfg: Config, raws: Path):
    ws = paused_run(cfg, raws)
    block = ws.load("p001").ordered()[0]
    services.retranslate_line(cfg, SERIES, "1", "p001", block.id, "おはよう、ルド！")
    (event,) = read_log(ws)
    assert (event["field"], event["old"], event["new"], event["where"]) == (
        "source_text",
        block.source_text,
        "おはよう、ルド！",
        "review",
    )


def test_a_rerun_moves_the_old_log_to_history(cfg: Config, raws: Path):
    ws = Workspace(cfg.work_dir, SERIES, "1")
    log_changes(ws, [Change("p001", "b01", "a", "b")], "after")
    ws.reset_pages()
    assert not ws.edit_log.exists()
    (moved,) = (ws.root / "history").glob("edit_log_*.jsonl")
    assert json.loads(moved.read_text(encoding="utf-8").splitlines()[0])["new"] == "b"


def test_the_app_lists_the_log(tmp_path: Path):
    ws = Workspace(str(tmp_path), SERIES, "1")
    at = 1_796_379_303.0
    log_changes(ws, [Change("p001", "b02", "Hi", "Hey")], "pause", now=at)
    log_changes(ws, [Change("p001", "b03", "ルト", "ルド", "source_text")], "review", now=at)
    log_approval(ws, at - 600, 1, now=at + 5)
    with ws.edit_log.open("a", encoding="utf-8") as fh:
        fh.write("not json\n")  # skipped, not fatal
    rows = services.edit_log_rows(ws)
    assert [r[1:] for r in rows] == [
        ("p001/b02", "translation", "Hi", "Hey", "at the review pause"),
        ("p001/b03", "source text", "ルト", "ルド", "in Review"),
        ("", "approved", "", "1 edit(s)", ""),
    ]
    assert services.edit_history(ws, "p001", "b02") == [(rows[0][0], "Hi", "Hey")]
