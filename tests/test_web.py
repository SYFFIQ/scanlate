"""The Gradio app's logic (phase 6, `scanlation/web/`), tested as plain functions: no
browser, no GPU. Pipeline runs use the scripted models."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from scanlation.config import resolve_models
from scanlation.graph import StopRun
from scanlation.gui import services
from scanlation.web import runs
from scanlation.web.jobs import JobContext, JobManager, queue_rows, view_job
from scanlation.workspace import Workspace

from .conftest import SERIES


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> runs.AppSettings:
    monkeypatch.chdir(tmp_path)  # the scripted models' config works in ./work
    return runs.AppSettings(config_path="", fake=True)


@pytest.fixture
def manager():
    jobs = JobManager()
    yield jobs
    jobs.close()


# ---- the job manager --------------------------------------------------------------------


def test_jobs_run_one_at_a_time_in_order(manager: JobManager):
    gate = threading.Event()
    order: list[str] = []

    def first(ctx: JobContext) -> None:
        gate.wait(5)
        order.append("first")

    first_job = manager.submit("first", first, finish=None, tracked=False)
    second_job = manager.submit(
        "second", lambda ctx: order.append("second"), finish=None, tracked=False
    )
    assert second_job.state == "queued"
    assert [j.title for j in manager.queued()][-1] == "second"
    gate.set()
    manager.wait(second_job.id)
    assert order == ["first", "second"]
    assert first_job.state == second_job.state == "done"


def test_a_queued_job_can_be_taken_off_the_queue(manager: JobManager):
    gate = threading.Event()
    blocker = manager.submit("blocker", lambda ctx: gate.wait(5), finish=None, tracked=False)
    waiting = manager.submit("waiting", lambda ctx: None, finish=None, tracked=False)
    assert "off the queue" in manager.stop(waiting.id)
    gate.set()
    manager.wait(blocker.id)
    assert waiting.state == "stopped" and not waiting.started


def test_stop_after_this_stage(manager: JobManager):
    reached = threading.Event()
    go_on = threading.Event()

    def work(ctx: JobContext) -> None:
        ctx.on_event("start", "raw_prep")
        reached.set()
        go_on.wait(5)
        ctx.on_event("end", "raw_prep")
        ctx.on_event("start", "read_pages")  # the stop flag is checked here
        raise AssertionError("not reached")

    job = manager.submit("run", work, finish=None)
    reached.wait(5)
    assert "stops when the current stage finishes" in manager.stop(job.id)
    assert job.state == "stopping"
    go_on.set()
    manager.wait(job.id)
    assert job.state == "stopped"
    assert "Read pages" in job.message and "Continue" in job.message
    view = view_job(manager, job)
    assert view is not None and view.can_continue and not view.can_stop
    assert view.stages[0][:2] == ["✓", "Raw prep"]


def test_a_failed_job_names_its_stage_and_keeps_the_server_up(manager: JobManager):
    def work(ctx: JobContext) -> None:
        ctx.on_event("start", "translate")
        raise RuntimeError("model server down")

    job = manager.submit("run", work)
    manager.wait(job.id)
    assert job.state == "failed"
    assert "Translate" in job.message and "model server down" in job.message
    assert job.stages["translate"].state == "failed"
    assert "Traceback" in job.error
    later = manager.submit("next", lambda ctx: None, finish=None, tracked=False)
    assert manager.wait(later.id).state == "done"


def test_one_job_per_chapter(manager: JobManager, tmp_path: Path):
    gate = threading.Event()
    ws = Workspace(tmp_path / "work", SERIES, "1")
    manager.submit("run", lambda ctx: gate.wait(5), finish=None, ws=ws)
    with pytest.raises(ValueError, match="already has a job"):
        manager.submit("again", lambda ctx: None, ws=ws)
    assert manager.active_chapters() == {(SERIES, "1"): "running"} or manager.active_chapters() == {
        (SERIES, "1"): "queued"
    }
    gate.set()


def test_the_page_can_close_and_pick_the_job_up_again(settings, manager: JobManager, raws: Path):
    """The job belongs to the server: a page opened later finds it, with its stage list,
    the LLM calls it made and the run time written to the chapter folder."""
    job = runs.start_run(manager, settings, SERIES, "1", source=str(raws))
    manager.wait(job.id, timeout=120)
    assert manager.latest() is job
    view = view_job(manager, manager.latest())
    assert view is not None and view.state == "done"
    assert view.headline == "Done" and "Chapter done" in view.message
    marks = {row[1]: row[0] for row in view.stages}
    assert marks["Translate"] == "✓" and marks["Close chapter"] == "✓"
    assert marks["Human review"] == "–"  # not needed
    assert "LLM  translator" in view.log
    assert queue_rows(manager)[0][3] == "Done"
    record = json.loads((Workspace("work", SERIES, "1").root / "jobs.jsonl").read_text().strip())
    assert record["job"] == "run" and record["state"] == "done" and record["seconds"] > 0


# ---- starting work ------------------------------------------------------------------------


def test_start_run_checks_its_input(settings, manager: JobManager, tmp_path: Path, raws: Path):
    with pytest.raises(ValueError, match="series name"):
        runs.start_run(manager, settings, "", "1", source=str(raws))
    with pytest.raises(ValueError, match="raw pages"):
        runs.start_run(manager, settings, SERIES, "1")
    with pytest.raises(ValueError, match="Not a folder"):
        runs.start_run(manager, settings, SERIES, "1", source=str(tmp_path / "nope"))
    readme = tmp_path / "notes.txt"
    readme.write_text("x")
    with pytest.raises(ValueError, match="page image or a CBZ"):
        runs.start_run(manager, settings, SERIES, "1", uploads=[str(readme)])
    assert manager.jobs() == []


def test_a_rerun_must_be_asked_for(settings, manager: JobManager, raws: Path):
    manager.wait(runs.start_run(manager, settings, SERIES, "1", source=str(raws)).id, 120)
    with pytest.raises(ValueError, match="Run it again"):
        runs.start_run(manager, settings, SERIES, "1", source=str(raws))
    again = runs.start_run(manager, settings, SERIES, "1", source=str(raws), rerun=True)
    assert manager.wait(again.id, 120).state == "done"


def test_a_cbz_runs_as_a_chapter(settings, manager: JobManager, raws: Path, tmp_path: Path):
    import zipfile

    cbz = tmp_path / "Demo c001.cbz"
    with zipfile.ZipFile(cbz, "w") as zf:
        for page in sorted(raws.iterdir()):
            zf.write(page, page.name)
    job = runs.start_run(manager, settings, SERIES, "1", source=str(cbz))
    assert manager.wait(job.id, 120).state == "done"
    ws = Workspace("work", SERIES, "1")
    assert ws.load_run_settings()["source"] == "Demo c001.cbz"  # the CBZ name for the export


def test_stop_then_continue_from_the_app(
    settings, manager: JobManager, raws: Path, monkeypatch: pytest.MonkeyPatch
):
    original = JobContext.on_event

    def press_stop_during_raw_prep(self: JobContext, kind: str, node: str) -> None:
        original(self, kind, node)
        if (kind, node) == ("start", "raw_prep"):
            manager.stop(self.job.id)

    monkeypatch.setattr(JobContext, "on_event", press_stop_during_raw_prep)
    job = runs.start_run(manager, settings, SERIES, "1", source=str(raws))
    manager.wait(job.id, 120)
    monkeypatch.setattr(JobContext, "on_event", original)
    assert job.state == "stopped"
    assert services.pending_stage(settings.config(), SERIES, "1") == "read_pages"
    again = runs.continue_run(manager, settings, SERIES, "1")
    assert again.stages["raw_prep"].state == "done"  # shown as done before it starts
    assert manager.wait(again.id, 120).state == "done"
    with pytest.raises(ValueError, match="no unfinished run"):
        runs.continue_run(manager, settings, SERIES, "1")


def test_review_pause_then_approve_from_the_app(settings, manager: JobManager, raws: Path):
    job = runs.start_run(
        manager, settings, SERIES, "1", source=str(raws), review="Always pause before closing"
    )
    assert manager.wait(job.id, 120).state == "waiting"
    view = view_job(manager, job)
    assert view is not None and view.review and "Waiting for your review" in view.headline
    with pytest.raises(ValueError, match="waiting for review"):
        runs.continue_run(manager, settings, SERIES, "1")
    ws = Workspace("work", SERIES, "1")
    page = ws.pages()[0]
    block = page.ordered()[0]
    approval = runs.approve(manager, settings, SERIES, "1", {page.page_id: {block.id: "Edited."}})
    assert manager.wait(approval.id, 120).state == "done"
    assert "Chapter closed" in approval.message
    assert ws.load(page.page_id).block(block.id).translation == "Edited."  # type: ignore[union-attr]


def test_queue_a_folder_of_chapters(settings, manager: JobManager, raws: Path, tmp_path: Path):
    import shutil

    folder = tmp_path / "chapters"
    for number in ("1", "2"):
        shutil.copytree(raws, folder / f"Chapter {number}")
    job = runs.queue_folder(manager, settings, SERIES, str(folder))
    manager.wait(job.id, 240)
    assert job.state == "done" and "2 closed" in job.message
    assert "Chapter 2: closed" in (view_job(manager, job) or runs).log  # type: ignore[union-attr]


def test_a_stopped_queue_is_not_a_failure(settings, manager: JobManager, raws: Path, tmp_path):
    import shutil

    folder = tmp_path / "chapters"
    for number in ("1", "2"):
        shutil.copytree(raws, folder / f"Chapter {number}")
    job = runs.queue_folder(manager, settings, SERIES, str(folder))
    job.stop_flag.set()
    manager.wait(job.id, 120)
    assert "1 stopped" in job.message and "1 not run" in job.message
    assert job.result[0].status == "stopped"


def test_the_demo_runs_with_scripted_models(manager: JobManager, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    job = runs.run_demo(manager, runs.AppSettings())
    assert manager.wait(job.id, 120).state == "done"
    assert Workspace("work", "Demo Series", "1").report_path.exists()


def test_stop_run_is_what_the_stage_callback_raises(manager: JobManager):
    seen = []

    def work(ctx: JobContext) -> None:
        ctx.job.stop_flag.set()
        try:
            ctx.on_event("start", "clean")
        except StopRun as stop:
            seen.append(str(stop))
            raise

    manager.wait(manager.submit("x", work).id)
    assert seen == ["clean"]


# ---- the library -------------------------------------------------------------------------


def test_library_shows_each_chapter_with_its_status(settings, manager: JobManager, raws: Path):
    from scanlation.web import library

    cfg = settings.config()
    assert library.library(cfg, manager) == {}
    manager.wait(runs.start_run(manager, settings, SERIES, "1", source=str(raws)).id, 120)
    paused = runs.start_run(
        manager, settings, SERIES, "2", source=str(raws), review="Always pause before closing"
    )
    manager.wait(paused.id, 120)
    shelves = library.library(cfg, manager)
    one, two = shelves[SERIES]
    assert (one.chapter, one.status, one.status_text) == ("1", "done", "Done")
    assert two.status == "review" and two.status_text.startswith("Needs review (")
    pages = services.load_pages(Workspace(cfg.work_dir, SERIES, "2"))
    assert two.tickets == library.blocking_tickets(pages)
    assert one.pages == 2 and one.cover.endswith(".png") and "typeset" in one.cover
    assert one.run_seconds > 0 and one.run_time != "–"
    assert one.translator  # the scripted translator's model name, from the call log
    rows = library.library_rows(shelves)
    assert rows[0][:3] == [SERIES, "1", "Done"]
    assert len(library.covers(shelves, SERIES)) == 2

    message = library.export_cbz(cfg, SERIES, "1")
    assert message.startswith("Written: ") and message.endswith("(3 pages)")  # + credits
    card = library.chapter_card(cfg, SERIES, "1", manager)
    assert card.status == "exported" and card.export_path.endswith(".cbz")
    assert library.export_cbz(cfg, SERIES, "2").startswith("Not exported: ")
    assert library.export_cbz(cfg, SERIES, "2", draft=True).startswith("Draft written: ")
    assert library.chapter_card(cfg, SERIES, "2", manager).status == "review"  # a draft


def test_library_marks_a_running_and_a_stopped_chapter(settings, manager: JobManager, raws):
    from scanlation.web import library

    cfg = settings.config()
    gate = threading.Event()
    ws = Workspace(cfg.work_dir, SERIES, "3")
    ws.ensure()
    manager.submit("hold", lambda ctx: gate.wait(5), finish=None, ws=ws)
    assert library.chapter_card(cfg, SERIES, "3", manager).status in ("queued", "running")
    gate.set()

    job = runs.start_run(manager, settings, SERIES, "4", source=str(raws))
    job.stop_flag.set()
    manager.wait(job.id, 120)
    card = library.chapter_card(cfg, SERIES, "4", manager)
    assert card.status == "stopped" and card.pending == "raw_prep"
    assert card.status_text == "Stopped part way, before Raw prep"


def test_library_lists_a_series_bound_to_another_mode(settings, manager: JobManager, raws):
    """The Library crashed with SeriesModeError when the work folder held a manhwa series and
    the app was in manga mode: reading a chapter's checkpoint opened the series in the app's
    mode."""
    from scanlation.web import library

    cfg = settings.config()
    job = runs.start_run(manager, settings, SERIES, "5", source=str(raws))
    job.stop_flag.set()
    manager.wait(job.id, 120)
    bound = services.series_mode(cfg, SERIES)
    other = cfg.model_copy(update={"mode": "manhwa" if bound != "manhwa" else "manga"})
    shelves = library.library(other, manager)
    assert [c.status for c in shelves[SERIES] if c.chapter == "5"] == ["stopped"]
    assert services.series_mode(cfg, SERIES) == bound  # the binding is left as it was


def test_a_rerun_makes_the_old_export_out_of_date(settings, manager: JobManager, raws: Path):
    from scanlation.web import library

    cfg = settings.config()
    manager.wait(runs.start_run(manager, settings, SERIES, "1", source=str(raws)).id, 120)
    library.export_cbz(cfg, SERIES, "1")
    assert library.chapter_card(cfg, SERIES, "1", manager).status == "exported"
    rerun = runs.start_run(manager, settings, SERIES, "1", source=str(raws), rerun=True)
    manager.wait(rerun.id, 120)
    assert library.chapter_card(cfg, SERIES, "1", manager).status == "done"


def test_a_chapter_run_on_scripted_models_is_edited_on_them(
    manager: JobManager, tmp_path, monkeypatch
):
    """The demo runs on the scripted models; editing or approving it later must not load
    the real ones, even when the app is set to real models."""
    monkeypatch.chdir(tmp_path)
    real = runs.AppSettings(config_path="", fake=False)
    manager.wait(runs.run_demo(manager, real).id, 120)
    ws = Workspace("work", "Demo Series", "1")
    assert ws.load_run_settings()["models"] == runs.SCRIPTED
    cfg = runs.chapter_config(real, "Demo Series", "1")
    assert resolve_models(cfg).model_for("translator").provider == "fake"
