"""Chapter queue: a folder of chapters run in chapter order (phase 5). No GPU."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scanlation.chapter_queue import check_plan, load_plan, run_queue, save_plan
from scanlation.chapters import find_chapters
from scanlation.cli import main
from scanlation.config import Config
from scanlation.demo import write_sample_chapter
from scanlation.deps import build_deps
from scanlation.graph import run_chapter
from scanlation.memory import SeriesMemory
from scanlation.router import FakeRouter
from scanlation.workspace import Workspace

from .conftest import SERIES


@pytest.fixture
def series_folder(tmp_path: Path) -> Path:
    folder = tmp_path / "Demo"
    for name in ("Demo c10", "Demo c2"):  # natural order would put c10 first
        write_sample_chapter(folder / name)
    return folder


def runner_for(router: FakeRouter):
    def run(cfg: Config, series: str, chapter: str, input_dir: str):
        deps = build_deps(cfg, series, chapter, router=router)
        try:
            return run_chapter(cfg, series, chapter, input_dir, deps=deps)
        finally:
            deps.close()

    return run


def test_chapters_run_in_chapter_order_and_build_memory(
    cfg: Config, router: FakeRouter, series_folder: Path
):
    chapters = find_chapters(series_folder)
    items = run_queue(cfg, SERIES, chapters, runner=runner_for(router), log=lambda _: None)
    assert [(i.source.chapter, i.status) for i in items] == [("2", "closed"), ("10", "closed")]
    ws = Workspace(cfg.work_dir, SERIES, "2")
    # chapter 10 ran after chapter 2 closed: its "after" snapshot holds both chapters' lines
    after_10 = SeriesMemory(ws.series_dir / "snapshots" / "after_10.sqlite")
    chapters_stored = {r["chapter"] for r in after_10.lines()}
    after_10.close()
    assert chapters_stored == {"2", "10"}
    assert ws.load_run_settings()["source"] == "Demo c2"
    assert (ws.series_dir / "snapshots" / "after_2.sqlite").exists()
    report = json.loads((ws.series_dir / "queue_report.json").read_text(encoding="utf-8"))
    assert [c["status"] for c in report["chapters"]] == ["closed", "closed"]

    again = run_queue(cfg, SERIES, chapters, runner=runner_for(router), log=lambda _: None)
    assert [i.status for i in again] == ["kept", "kept"]


def test_a_pause_does_not_stop_the_queue(cfg: Config, router: FakeRouter, series_folder: Path):
    cfg.pipeline.human_review = "always"
    chapters = find_chapters(series_folder)
    items = run_queue(cfg, SERIES, chapters, runner=runner_for(router), log=lambda _: None)
    assert [i.status for i in items] == ["paused", "paused"]
    # run again: the paused chapters are left waiting for their review, not run again
    again = run_queue(cfg, SERIES, chapters, runner=runner_for(router), log=lambda _: None)
    assert [i.status for i in again] == ["waiting", "waiting"]


def test_stop_at_pause(cfg: Config, router: FakeRouter, series_folder: Path):
    cfg.pipeline.human_review = "always"
    items = run_queue(
        cfg,
        SERIES,
        find_chapters(series_folder),
        runner=runner_for(router),
        stop_at_pause=True,
        log=lambda _: None,
    )
    assert [i.status for i in items] == ["paused", "not run"]


def test_a_failure_stops_the_queue(cfg: Config, series_folder: Path):
    def broken(*_args):
        raise RuntimeError("model server down")

    items = run_queue(cfg, SERIES, find_chapters(series_folder), runner=broken, log=lambda _: None)
    assert [i.status for i in items] == ["failed", "not run"]
    assert "model server down" in items[0].error


def test_plan_fixes_numbers_and_leaves_out_pages(tmp_path: Path, series_folder: Path):
    chapters = find_chapters(series_folder)
    plan = save_plan(tmp_path / "plan.json", SERIES, chapters)
    data = json.loads(plan.read_text(encoding="utf-8"))
    data["chapters"][1]["chapter"] = "3"
    data["chapters"][1]["skip"] = ["002.png"]
    plan.write_text(json.dumps(data), encoding="utf-8")
    loaded = load_plan(plan)
    assert [(c.chapter, c.skip) for c in loaded] == [("2", []), ("3", ["002.png"])]
    assert check_plan(loaded) == []
    loaded[1].chapter = "2"
    loaded[1].skip = ["missing.png"]
    assert check_plan(loaded) == [
        "chapter 2: both Demo c2 and Demo c10",
        "chapter 2: no page named missing.png",
    ]


def test_cli_lists_then_runs_a_queue(
    cfg: Config, series_folder: Path, capsys: pytest.CaptureFixture[str]
):
    args = ["queue", "--series", SERIES, "--work-dir", cfg.work_dir, "--fake"]
    assert main([*args, "--input", str(series_folder), "--list"]) == 0
    out = capsys.readouterr().out
    assert out.index("Demo c2") < out.index("Demo c10")
    assert main([*args, "--input", str(series_folder)]) == 0
    assert "Closed 2 of 2 chapter(s)." in capsys.readouterr().out
    assert main([*args]) == 1  # neither --input nor --plan
