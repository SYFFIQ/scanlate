"""Evaluation, post-editing measure: lines touched, edit distance and minutes per chapter,
from the edit log, in the chapter report. No GPU."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scanlation.config import Config
from scanlation.deps import build_deps
from scanlation.edit_log import Change, log_approval, log_changes
from scanlation.eval.postedit import levenshtein, post_editing
from scanlation.graph import apply_edits, resume_chapter, run_chapter
from scanlation.workspace import Workspace

from .conftest import SERIES


@pytest.mark.parametrize(
    ("a", "b", "distance"),
    [("", "", 0), ("abc", "", 3), ("Mornin'!", "Morning!", 1), ("kitten", "sitting", 3)],
)
def test_levenshtein(a: str, b: str, distance: int):
    assert levenshtein(a, b) == distance == levenshtein(b, a)


def closed_chapter(cfg: Config, raws: Path) -> Workspace:
    assert run_chapter(cfg, SERIES, "1", str(raws)).report is not None
    return Workspace(cfg.work_dir, SERIES, "1")


def lines_of(ws: Workspace) -> list[tuple[str, str, str]]:
    return [(p, b.id, b.translation) for p in ws.page_ids() for b in ws.load(p).ordered()]


def test_no_edits_measure_zero(cfg: Config, raws: Path):
    ws = closed_chapter(cfg, raws)
    report = json.loads(ws.report_path.read_text(encoding="utf-8"))
    measure = report["post_editing"]
    assert measure["lines"] == report["blocks"] > 0
    assert (measure["lines_touched"], measure["char_edit_rate"], measure["active_minutes"]) == (
        0,
        0.0,
        0.0,
    )


def test_edits_at_the_pause_reach_the_report(cfg: Config, raws: Path):
    cfg.pipeline.human_review = "always"
    assert run_chapter(cfg, SERIES, "1", str(raws)).waiting
    ws = Workspace(cfg.work_dir, SERIES, "1")
    page_id, block_id, machine = lines_of(ws)[0]
    edits = {page_id: {block_id: machine + " Hey!"}}
    done = resume_chapter(cfg, SERIES, "1", {"action": "edit", "edits": edits})
    measure = done.report["post_editing"]  # type: ignore[index]
    lines = measure["lines"]
    assert (measure["lines_touched"], measure["lines_changed"]) == (1, 1)
    assert measure["touched_share"] == round(1 / lines, 4)
    assert measure["char_edit_distance"] == len(" Hey!")
    assert measure["review_pauses"] == 1 and measure["review_wait_minutes"] >= 0


def test_later_edits_refresh_the_report_and_an_undone_edit_is_not_a_change(cfg: Config, raws: Path):
    ws = closed_chapter(cfg, raws)
    (p1, b1, machine1), (p2, b2, _) = lines_of(ws)[:2]
    edits: dict[str, dict[str, str]] = {}
    edits.setdefault(p1, {})[b1] = "Totally new."
    edits.setdefault(p2, {})[b2] = "Also new."
    deps = build_deps(cfg, SERIES, "1")
    try:
        apply_edits(deps, edits)
        apply_edits(deps, {p1: {b1: machine1}})  # undone: touched, not changed
    finally:
        deps.close()
    measure = json.loads(ws.report_path.read_text(encoding="utf-8"))["post_editing"]
    assert (measure["lines_touched"], measure["lines_changed"]) == (2, 1)
    assert measure == post_editing(ws)


def test_minutes_have_an_upper_and_a_lower_bound(cfg: Config, raws: Path):
    ws = closed_chapter(cfg, raws)
    (p1, b1, t1), (p2, b2, t2), (p3, b3, t3) = lines_of(ws)[:3]
    start = 1_796_379_000.0
    log_changes(ws, [Change(p1, b1, t1, t1 + "!")], "pause", now=start)
    log_changes(ws, [Change(p2, b2, t2, t2 + "!")], "pause", now=start + 60)  # 1 min
    log_changes(ws, [Change(p3, b3, t3, t3 + "!")], "pause", now=start + 60 + 1200)  # capped
    log_approval(ws, start - 1800, 3, now=start + 1500)
    log_changes(ws, [Change(p1, b1, "ルト", "ルド", "source_text")], "review", now=start + 1510)
    measure = post_editing(ws)
    assert measure["active_minutes"] == 1 + 5 + round(250 / 60, 1)  # 60 s + 300 s cap + 250 s
    assert measure["review_wait_minutes"] == 55.0  # pause to approval, idle time included
    assert measure["source_corrections"] == 1
    assert measure["lines_touched"] == 3  # a source correction is not a translation edit
