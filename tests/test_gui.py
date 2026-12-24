"""The desktop app: stage events from the orchestrator, the setup checks, the app's
non-drawing logic, and one end-to-end pass through the real window (skipped when this
machine has no Tkinter or no display)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

from scanlation.cli import main
from scanlation.config import Config, fake_config
from scanlation.deps import build_deps
from scanlation.doctor import problems, run_checks
from scanlation.eval import read_segments
from scanlation.graph import STAGES, StopRun, next_stage, resume_chapter, run_chapter
from scanlation.gui import services
from scanlation.workspace import Workspace

from .conftest import SERIES

# ---- orchestrator: stage events and stopping -----------------------------------------------


def test_stage_events_follow_the_run(cfg: Config, raws: Path):
    events: list[tuple[str, str]] = []
    result = run_chapter(cfg, SERIES, "1", str(raws), on_event=lambda k, n: events.append((k, n)))
    assert not result.waiting
    assert result.report is not None and result.report["qc_rounds"] == 1  # same as invoke
    order = [node for kind, node in events if kind == "start"]
    assert order == [
        "raw_prep", "read_pages", "clean", "reread", "sfx", "translate", "proofread", "typeset",
        "qc", "fix", "typeset", "qc", "close",
    ]  # fmt: skip
    assert set(order) <= set(STAGES)
    for index in range(0, len(events), 2):  # every stage reports its start, then its end
        assert events[index][0] == "start" and events[index + 1] == ("end", events[index][1])


def test_stop_between_stages_then_continue(cfg: Config, raws: Path):
    seen: list[str] = []

    def stop_at_translate(kind: str, node: str) -> None:
        if kind == "start":
            if node == "translate":
                raise StopRun(node)
            seen.append(node)

    with pytest.raises(StopRun):
        run_chapter(cfg, SERIES, "1", str(raws), on_event=stop_at_translate)
    assert seen == ["raw_prep", "read_pages", "clean", "reread", "sfx"]
    assert services.pending_stage(cfg, SERIES, "1") == "translate"
    ws = Workspace(cfg.work_dir, SERIES, "1")
    assert all(not b.translation for p in ws.pages() for b in p.blocks)  # translator never ran

    resumed: list[str] = []
    result = run_chapter(
        cfg,
        SERIES,
        "1",
        "",
        continue_after_crash=True,
        on_event=lambda k, n: resumed.append(n) if k == "start" else None,
    )
    assert resumed[0] == "translate" and resumed[-1] == "close"
    assert result.report is not None and result.report["pages"] == 2
    assert services.pending_stage(cfg, SERIES, "1") is None


def test_stage_events_report_the_review_pause(cfg: Config, raws: Path):
    cfg.pipeline.human_review = "always"
    result = run_chapter(cfg, SERIES, "1", str(raws), on_event=lambda k, n: None)
    assert result.waiting and result.interrupt is not None and "tickets" in result.interrupt
    deps = build_deps(cfg, SERIES, "1")
    try:
        assert next_stage(deps) == "human_review"
    finally:
        deps.close()
    events: list[tuple[str, str]] = []
    result = resume_chapter(cfg, SERIES, "1", on_event=lambda k, n: events.append((k, n)))
    assert [n for k, n in events if k == "start"] == ["human_review", "close"]
    assert not result.waiting and result.report is not None


def test_stage_events_name_the_stage_that_failed(
    cfg: Config, raws: Path, monkeypatch: pytest.MonkeyPatch
):
    from scanlation.agents import translator

    def boom(deps, page_ids):
        raise RuntimeError("model server went away")

    monkeypatch.setattr(translator, "run", boom)
    events: list[tuple[str, str]] = []
    with pytest.raises(RuntimeError, match="went away"):
        run_chapter(cfg, SERIES, "1", str(raws), on_event=lambda k, n: events.append((k, n)))
    assert events[-2:] == [("start", "translate"), ("error", "translate")]
    assert services.pending_stage(cfg, SERIES, "1") == "translate"  # Continue retries it


# ---- setup checks ----------------------------------------------------------------------------


def test_doctor_checks_pass_for_fake_models(cfg: Config, capsys: pytest.CaptureFixture[str]):
    checks = run_checks(cfg)
    assert problems(checks) == 0
    assert [c.section for c in checks if c.level == "note"] == ["Model files"]
    assert main(["doctor", "--fake"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Python packages\n") and out.rstrip().endswith("All good.")


def test_doctor_reports_missing_files_and_servers():
    cfg = Config.model_validate(
        {
            "models": {"default": {"base_url": "http://127.0.0.1:9/v1", "model": "nope"}},
            "vision": {"detector": "contour", "ocr": "sidecar", "lama_path": "missing/lama.pt"},
            "typeset": {"fonts": {"default": "missing/font.ttf"}},
        }
    )
    failed = [c.text for c in run_checks(cfg) if c.level == "fail"]
    assert any("LaMa weights" in text for text in failed)
    assert any("font for default" in text for text in failed)
    assert any("cannot reach http://127.0.0.1:9/v1" in text for text in failed)


# ---- app logic without a window ----------------------------------------------------------------


def test_workspace_listing_keeps_the_names_runs_used(cfg: Config, raws: Path):
    assert services.series_names(cfg.work_dir) == []
    run_chapter(cfg, "My Series!", "Ch 2", str(raws))
    run_chapter(cfg, "My Series!", "Ch 10", str(raws))
    assert services.series_names(cfg.work_dir) == ["My Series!"]  # folder is My_Series
    assert services.chapter_names(cfg.work_dir, "My Series!") == ["Ch 2", "Ch 10"]
    assert [p.stem for p in services.snapshots(cfg.work_dir, "My Series!")] == [
        "after_Ch_2",
        "after_Ch_10",
    ]
    assert services.chapter_names(cfg.work_dir, "Unknown") == []


def test_opening_an_unknown_chapter_creates_nothing(cfg: Config):
    view = services.load_chapter(cfg, "Nobody", "1")
    assert not view.exists and view.pending is None and view.report is None
    assert not Path(cfg.work_dir).exists()
    assert not services.load_memory(cfg, "Nobody").exists
    assert not Path(cfg.work_dir).exists()


def test_review_applies_edits_or_approves(cfg: Config, raws: Path):
    cfg.pipeline.human_review = "always"
    run_chapter(cfg, SERIES, "1", str(raws))
    view = services.load_chapter(cfg, SERIES, "1")
    assert view.waiting_for_review and len(view.pages) == 2 and view.report is None

    outcome = services.submit_review(cfg, SERIES, "1", {"p001": {"b01": "Good morning, Yuki!"}})
    assert outcome.closed and outcome.message == "Approved with 1 edit(s). Chapter closed."
    view = services.load_chapter(cfg, SERIES, "1")
    assert view.pending is None and view.report is not None
    assert view.pages[0].block("b01").translation == "Good morning, Yuki!"  # type: ignore[union-attr]
    for kind in services.IMAGE_KINDS:
        assert services.image_path(view.ws, view.pages[0], kind) is not None

    outcome = services.submit_review(cfg, SERIES, "1", {"p002": {"b01": "Yuki! Over here!"}})
    assert not outcome.closed and outcome.message == "Re-typeset 1 page(s)."
    assert services.submit_review(cfg, SERIES, "1", {}).message == "No changes."


def test_memory_view_and_locking(cfg: Config, raws: Path):
    run_chapter(cfg, SERIES, "1", str(raws))
    memory = services.load_memory(cfg, SERIES)
    assert memory.exists and len(memory.glossary) == 3 and len(memory.characters) == 2
    assert memory.approved_lines == 8 and memory.summaries[0][0] == "1"
    assert memory.consistency[0] == memory.consistency[1] > 0

    message = services.lock_term(cfg, SERIES, "ユキ", "Yukiko")
    assert message.startswith("Locked ユキ = Yukiko.") and "still use the old form" in message
    statuses = {(e.translation, e.status) for e in services.load_memory(cfg, SERIES).glossary}
    assert {("Yukiko", "locked"), ("Yuki", "deprecated")} <= statuses
    with pytest.raises(ValueError, match="both"):
        services.lock_term(cfg, SERIES, "ユキ", " ")
    with pytest.raises(ValueError, match="no memory"):
        services.lock_term(cfg, "Nobody", "a", "b")


def test_call_tail_reads_only_new_complete_lines(tmp_path: Path):
    log = tmp_path / "calls.jsonl"
    log.write_text('{"role": "old"}\n', encoding="utf-8")
    tail = services.CallTail(log)
    assert tail.read() == []  # calls from before the run are not repeated
    with log.open("a", encoding="utf-8") as fh:
        fh.write('{"role": "translator", "model": "m", "tag": "p001", "latency_s": 1.26,')
    assert tail.read() == []  # half a line: wait for the rest
    with log.open("a", encoding="utf-8") as fh:
        fh.write(' "prompt_tokens": 900, "completion_tokens": 100}\n{"role": "qc", "ok": false}\n')
    first, second = tail.read()
    assert services.describe_call(first) == "translator  ·  m  ·  p001  ·  1.3 s  ·  1000 tokens"
    assert "not valid JSON" in services.describe_call(second)
    assert tail.read() == []
    assert services.CallTail(tmp_path / "missing.jsonl").read() == []


def test_stage_progress_counts_files_written_since_the_stage_began(cfg: Config, raws: Path):
    before = time.time() - 1
    run_chapter(cfg, SERIES, "1", str(raws))
    ws = Workspace(cfg.work_dir, SERIES, "1")
    assert services.stage_progress(ws, "raw_prep", before) == "2 page(s) prepared"
    assert services.stage_progress(ws, "clean", before) == "2 / 2 pages cleaned"
    assert services.stage_progress(ws, "translate", before) == "2 / 2 pages translated"
    assert services.stage_progress(ws, "clean", time.time() + 60) == "0 / 2 pages cleaned"
    assert services.stage_progress(ws, "close", before) == ""


def test_config_resolution(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Config file not found"):
        services.resolve_config(str(tmp_path / "nope.yaml"), fake=False)
    cfg = services.resolve_config("", fake=True, preset="full", human_review="always")
    assert cfg.pipeline.human_review == "always"
    assert services.resolve_config("", fake=True).pipeline.human_review == "on_tickets"
    b1 = services.resolve_config("", fake=True, preset="b1", human_review="always")
    assert not b1.pipeline.use_qc and b1.pipeline.human_review == "never"  # no QC, no review
    rows = dict(services.config_rows(cfg, "", True))
    assert rows["Config file"] == "(built-in defaults)" and rows["Detector"] == "contour"
    assert rows["Switched on"] == "memory, page image, proofreader, QC, LLM QC"
    assert set(services.PRESET_HELP) == {
        "full",
        "b1",
        "no_memory",
        "no_image",
        "no_proofreader",
        "no_qc",
        "same_family_qc",
        "bmt",
    }  # noqa: E501


def test_uploads_demo_raws_and_export(cfg: Config, raws: Path, tmp_path: Path):
    files = [str(p) for p in sorted(raws.glob("*.png"), reverse=True)]
    staged = Path(services.stage_uploads(cfg, SERIES, "9", files))
    assert sorted(p.name for p in staged.iterdir()) == ["001.png", "002.png"]
    demo = services.write_demo_raws(cfg)
    assert demo.parent == Path(cfg.work_dir) and len(list(demo.glob("*.png"))) == 2
    assert services.series_names(cfg.work_dir) == []  # helper folders are not series

    run_chapter(cfg, SERIES, "1", str(demo))
    out = tmp_path / "out" / "lines.jsonl"
    assert services.export_chapter(Workspace(cfg.work_dir, SERIES, "1"), out) == 8
    assert read_segments(out)[0] == "Morning, Yuki!"
    assert (
        json.loads(out.read_text(encoding="utf-8").splitlines()[0])["source"] == "おはよう、ユキ！"
    )
    assert services.format_duration(75) == "01:15" and services.format_duration(3700) == "1:01:40"


def test_run_settings_travel_with_the_chapter(cfg: Config):
    ws = Workspace(cfg.work_dir, SERIES, "4-no_memory")
    assert services.load_run_settings(ws) == {}
    services.save_run_settings(ws, "no_memory", "Never pause")
    assert services.load_run_settings(ws) == {"preset": "no_memory", "review": "Never pause"}
    assert services.chapter_names(cfg.work_dir, SERIES) == []  # settings alone are no chapter


# ---- the window itself ---------------------------------------------------------------------------


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    tk = pytest.importorskip("tkinter")
    monkeypatch.chdir(tmp_path)  # the fake config's work folder is ./work
    from scanlation.gui.app import App

    try:
        window = App(remember=False)
    except tk.TclError as exc:  # no display (a server, CI)
        pytest.skip(f"no display for Tkinter: {exc}")
    window.geometry("1280x800")
    yield window
    window.jobs.close()
    window.destroy()


def wait_idle(window, timeout: float = 60.0) -> None:
    """Pump Tk events until the pipeline job has finished."""
    deadline = time.time() + timeout
    window.update()
    while window.jobs.busy:
        assert time.time() < deadline, "the job did not finish"
        window.update()
        time.sleep(0.01)
    for _ in range(5):
        window.update()
        time.sleep(0.01)


def test_app_runs_the_demo_reviews_and_closes_the_chapter(app):
    run, review = app.run_tab, app.review_tab
    assert (
        run.banner_title.get() == "Ready" and str(run.continue_button.cget("state")) == "disabled"
    )
    run.start_run()
    assert "series name" in run.error_var.get()  # nothing typed yet

    run.review_var.set("Always pause before closing")
    run.run_demo()
    assert app.jobs.busy and str(run.run_button.cget("state")) == "disabled"
    wait_idle(app)
    assert run.banner_title.get() == "Waiting for your review"
    assert app.current_tab() == "review" and app.view.waiting_for_review
    assert run.rows["fix"].state == "done" and run.rows["human_review"].state == "waiting"
    assert run.rows["close"].state == "pending"
    assert "Fix round 1" in run.log.get("1.0", "end") or "fix round 1" in run.log.get("1.0", "end")
    assert len(review.pages.get_children()) == 2 and len(review.lines.get_children()) == 5
    assert review.apply_button.cget("text") == "Approve and close chapter"

    # click a line, type a new translation: the edit is staged, not written
    second = review._page().ordered()[1]
    review._box_clicked(second.id)
    review.editor.delete("1.0", "end")
    review.editor.insert("1.0", "We're going to be late! Hurry!")
    app.update()
    assert review.edits == {("p001", second.id): "We're going to be late! Hurry!"}
    assert review.lines.set("1", "fit") == "edited"
    assert review.apply_button.cget("text") == "Apply 1 edit(s) and close chapter"
    assert app.view.ws.load("p001").block(second.id).translation != "We're going to be late! Hurry!"

    review.submit()
    wait_idle(app)
    assert run.banner_title.get() == "Chapter done" and run.rows["close"].state == "done"
    assert app.view.pending is None and app.view.report is not None and not review.edits
    assert app.view.ws.load("p001").block(second.id).translation == "We're going to be late! Hurry!"
    assert "Chapter closed" in app.status_var.get()
    assert app.series_box.cget("values") == ("Demo Series",)
    assert len(app.memory_tab.glossary.get_children()) == 3
    assert app.eval_tab.stat_vars["pages"].get() == "2"

    # every image view of the page can be shown
    for kind in ("raw", "clean", "mask", "compare", "typeset"):
        review.kind_var.set(kind)
        review._show_page()
    app.update()

    # an edit after the chapter is closed re-typesets just that page
    review.editor.delete("1.0", "end")
    review.editor.insert("1.0", "Hurry up!")
    app.update()
    assert review.apply_button.cget("text") == "Apply 1 edit(s) and re-typeset"
    review.submit()
    wait_idle(app)
    assert app.status_var.get() == "Re-typeset 1 page(s)."


def test_app_stop_then_continue(app, monkeypatch: pytest.MonkeyPatch):
    run = app.run_tab
    cfg = fake_config("work")
    raws = services.write_demo_raws(cfg)
    app.fake_var.set(True)
    run.target_series_var.set("Stop Test")
    run.target_chapter_var.set("3")
    run.input_var.set(str(raws))
    # The scripted run is too fast to press Stop in time, so the stop flag is raised
    # before the run starts and kept raised while start_run() prepares the stage list.
    with monkeypatch.context() as patched:
        patched.setattr(run._stop, "clear", lambda: None)
        run._stop.set()
        run.start_run()
    wait_idle(app)
    assert run.banner_title.get() == "Stopped"
    assert services.pending_stage(cfg, "Stop Test", "3") == "raw_prep"
    assert "Raw prep" in run.banner_text.get()
    assert str(run.continue_button.cget("state")) == "normal"

    run.continue_run()
    wait_idle(app)
    assert run.banner_title.get() == "Chapter done"
    assert services.pending_stage(cfg, "Stop Test", "3") is None
    assert str(run.continue_button.cget("state")) == "disabled"

    # loading the chapter later brings back the preset it was run with
    ws = Workspace(cfg.work_dir, "Stop Test", "3")
    services.save_run_settings(ws, "no_proofreader", "Never pause")
    run.load_target("Stop Test", "other")
    assert run.preset_var.get() == "full"  # a chapter with no saved settings changes nothing
    run.load_target("Stop Test", "3")
    assert run.preset_var.get() == "no_proofreader" and run.review_var.get() == "Never pause"


def test_app_shows_which_stage_failed(app, monkeypatch: pytest.MonkeyPatch):
    from scanlation.agents import cleaner

    def boom(deps, page_ids):
        raise RuntimeError("out of memory")

    run = app.run_tab
    raws = services.write_demo_raws(fake_config("work"))
    app.fake_var.set(True)
    run.target_series_var.set("Crash Test")
    run.target_chapter_var.set("1")
    run.input_var.set(str(raws))
    with monkeypatch.context() as patched:
        patched.setattr(cleaner, "run", boom)
        run.start_run()
        wait_idle(app)
    assert run.banner_title.get() == "Run failed at “Clean”"
    assert "RuntimeError: out of memory" in run.banner_text.get()
    assert run.rows["read_pages"].state == "done" and run.rows["clean"].state == "failed"
    assert "Traceback" in run.log.get("1.0", "end")
    assert str(run.continue_button.cget("state")) == "normal"
    app.open_chapter("Crash Test", "1")
    assert "Run not finished" in app.review_tab.state_title.get()

    run.continue_run()  # the cause is fixed: the same stage runs again
    wait_idle(app)
    assert run.banner_title.get() == "Chapter done"
    assert run.rows["clean"].state == "done" and run.rows["raw_prep"].state == "done"


def test_app_blind_ab_and_setup(app, tmp_path: Path):
    from PIL import Image

    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        for name in ("1.png", "2.png"):
            Image.new("RGB", (60, 90), "white").save(tmp_path / folder / name)
    ab = app.ab_tab
    ab.start()
    assert "rater" in ab.progress_var.get().lower()  # asks for the rater's name
    ab.dir_a.set(str(tmp_path / "a"))
    ab.dir_b.set(str(tmp_path / "b"))
    ab.rater.set("r1")
    ab.votes.set(str(tmp_path / "votes.csv"))
    ab.start()
    assert ab.progress_var.get().startswith("Page 1 of 2")
    ab.vote("left")
    ab.vote("tie")
    assert ab.progress_var.get().startswith("Finished")
    ab.vote("right")  # ignored once the study is over
    assert len((tmp_path / "votes.csv").read_text(encoding="utf-8").splitlines()) == 3
    app.eval_tab.votes_var.set(str(tmp_path / "votes.csv"))
    app.eval_tab.summarise()
    assert "2 vote(s) on 2 page(s)" in app.eval_tab.ab_var.get()

    app.fake_var.set(True)
    app.setup_tab.run_checks()
    deadline = time.time() + 30
    while "Python packages" not in app.setup_tab.checks.get("1.0", "end"):
        assert time.time() < deadline
        app.update()
        time.sleep(0.01)
    assert app.setup_tab.result_var.get().startswith("All good for fake models")


def test_app_mode_bar_and_translator_choice(app, tmp_path: Path):
    """Phase 1 and 3 in the Run tab: planned modes cannot be picked, a series locks its
    mode, and the translator dropdown says which model QC will use."""
    run = app.run_tab
    assert str(run.mode_buttons["manga"].cget("state")) == "normal"
    assert str(run.mode_buttons["manhwa"].cget("state")) == "normal"
    assert str(run.mode_buttons["comic"].cget("state")) == "disabled"
    assert "(planned)" in str(run.mode_buttons["comic"].cget("text"))

    run.run_demo()  # the demo series is bound to manga on its first run
    wait_idle(app)
    run.load_target("Demo Series", "1")
    assert run.mode_var.get() == "manga"
    assert all(str(b.cget("state")) == "disabled" for b in run.mode_buttons.values())
    assert run.mode_note.get().startswith("This series is a Manga series")
    run.load_target("A New Series", "1")
    assert str(run.mode_buttons["manga"].cget("state")) == "normal"

    # the shipped config: three translators with speed labels, QC always on the other family
    shipped = Path(__file__).resolve().parent.parent / "config" / "pipeline.yaml"
    app.fake_var.set(False)
    app.config_var.set(str(shipped))
    app.open_selection()
    labels = list(run.translator_box.cget("values"))
    assert labels == [
        services.CONFIG_TRANSLATOR,
        "Fast: Qwen3.5-9B (Ollama)",
        "Balanced: Gemma 4 12B (Ollama)",
        "Best: Gemma 4 26B-A4B (llama.cpp)",
    ]
    run.translator_var.set("Best: Gemma 4 26B-A4B (llama.cpp)")
    run._update_qc_note()
    assert "QC will use Qwen3.5-9B (Ollama) (qwen" in run.qc_note.get()
    assert run.translator_name() == "gemma4-26b"
    cfg = run.run_config()
    assert cfg is not None and cfg.pipeline.translator == "gemma4-26b"


def settle(window) -> None:
    """Let Tk lay the window out after a change of size or contents."""
    for _ in range(5):
        window.update_idletasks()
        window.update()


def test_d41_run_form_scrolls_to_the_demo_on_a_short_window(app):
    """D41: on a 1080p screen the bottom of the Run tab's form (the demo) was cut off and
    could not be reached. The form now scrolls, with the wheel anywhere over it."""
    run, form = app.run_tab, app.run_tab.form
    app.geometry("1280x600")  # shorter than the form
    settle(app)
    assert form.scrolls and form.canvas.winfo_height() < form.inner.winfo_reqheight()

    def demo_in_view() -> bool:
        bottom = run.demo_button.winfo_rooty() + run.demo_button.winfo_height()
        return bottom <= form.canvas.winfo_rooty() + form.canvas.winfo_height()

    assert not demo_in_view()
    preset = run.preset_var.get()
    for _ in range(40):  # the wheel over a dropdown scrolls the form, not the dropdown
        run.preset_box.event_generate("<MouseWheel>", delta=-120)
    settle(app)
    assert run.preset_var.get() == preset
    assert form.canvas.yview()[1] == 1.0 and demo_in_view()

    for _ in range(40):  # and over a plain label, back up to the top
        run.demo_button.event_generate("<MouseWheel>", delta=120)
    settle(app)
    assert form.canvas.yview()[0] == 0.0


def test_d41_scroll_frame_shows_its_bar_only_when_needed():
    tk = pytest.importorskip("tkinter")
    from tkinter import ttk

    from scanlation.gui.widgets import ScrollFrame

    try:
        root = tk.Tk()
    except tk.TclError as exc:  # no display (a server, CI)
        pytest.skip(f"no display for Tkinter: {exc}")
    try:
        root.geometry("300x200")
        outside = ttk.Label(root, text="not in the form")
        outside.pack(side="bottom")
        frame = ScrollFrame(root)
        frame.pack(side="top", fill="both", expand=True)
        ttk.Label(frame.inner, text="one line").pack()
        settle(root)
        assert not frame.scrolls  # it fits: no scrollbar

        for n in range(30):
            ttk.Label(frame.inner, text=f"line {n}").pack()
        settle(root)
        assert frame.scrolls and frame.canvas.yview()[0] == 0.0
        outside.event_generate("<MouseWheel>", delta=-120)  # the wheel elsewhere: no scroll
        settle(root)
        assert frame.canvas.yview()[0] == 0.0
        frame.inner.winfo_children()[-1].event_generate("<MouseWheel>", delta=-120)
        settle(root)
        assert frame.canvas.yview()[0] > 0.0

        for label in frame.inner.winfo_children()[1:]:
            label.destroy()
        settle(root)
        assert not frame.scrolls and frame.canvas.yview()[0] == 0.0  # fits again: back to top
    finally:
        root.destroy()


def test_retranslate_a_line_after_correcting_its_source(cfg: Config, raws: Path):
    """Phase 2 Review tab: a person fixes the OCR read, and the translator redoes the line."""
    run_chapter(cfg, SERIES, "1", str(raws))
    ws = Workspace(cfg.work_dir, SERIES, "1")
    block = next(b for b in ws.load("p002").blocks if b.source_text == "ユキ、こっちだ！")
    text = services.retranslate_line(cfg, SERIES, "1", "p002", block.id, "はい、アカネ先輩！")
    assert text == "Coming, Akane-senpai!"  # the scripted translator's line for that source
    saved = ws.load("p002").block(block.id)
    assert saved is not None and saved.source_text == "はい、アカネ先輩！"
    assert saved.translation == "Yuki, over here!"  # held as an edit, not written
    assert services.read_status(saved) == "by hand" and saved.read_log[-1] == "person: corrected"


def test_read_status_marks_each_step_of_the_reader_chain():
    from scanlation.schema import BBox, TextBlock

    def make(**kw) -> TextBlock:
        return TextBlock(id="b01", bbox=BBox(x1=0, y1=0, x2=1, y2=1), **kw)

    assert services.read_status(make(source_text="あ", read_log=["manga_ocr: ok"])) == ""
    assert services.read_status(make(source_text="")) == "unread"
    assert services.read_status(make(source_text="XQ", read_flags=["no_source_script"])) == "check"
    fallback = make(
        source_text="あ", ocr_engine="vlm", read_log=["manga_ocr: ocr_empty", "vlm: ok"]
    )
    assert services.read_status(fallback) == "vlm"
    assert services.read_status(make(source_text="", skip=True)) == ""


def test_app_review_shows_panels_and_read_markers(app):
    run, review = app.run_tab, app.review_tab
    run.run_demo()
    wait_idle(app)
    app.show_tab("review")
    review.panels_var.set(True)
    review._show_page()
    keys = [box.key for box in review.image._boxes]
    assert [k for k in keys if k.startswith("panel:")] == ["panel:1", "panel:2", "panel:3"]
    assert "read" in review.lines["columns"]
    review._select_block(review._page().ordered()[0].id)
    assert str(review.retranslate_button.cget("state")) == "normal"
    assert review.source_var.get() == "おはよう、ユキ！"


def test_thumb_cache_lru_eviction_and_mtime_invalidation(tmp_path: Path):
    import os

    from scanlation.gui.library_tab import ThumbCache

    cache: ThumbCache[str] = ThumbCache(capacity=2)
    p1, p2, p3 = tmp_path / "1.png", tmp_path / "2.png", tmp_path / "3.png"
    for p in (p1, p2, p3):
        p.write_bytes(b"x")
    calls = 0

    def loader(path: Path, size: tuple[int, int]) -> str:
        nonlocal calls
        calls += 1
        return f"{path.name}#{calls}"

    v1 = cache.get_or_load(p1, (120, 170), loader)
    assert cache.get_or_load(p1, (120, 170), loader) == v1 and calls == 1  # cached hit
    cache.get_or_load(p2, (120, 170), loader)
    cache.get_or_load(p3, (120, 170), loader)  # evicts p1
    v1_reloaded = cache.get_or_load(p1, (120, 170), loader)
    assert v1_reloaded != v1 and calls == 4

    st = p1.stat()
    os.utime(p1, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    v1_stale = cache.get_or_load(p1, (120, 170), loader)
    assert v1_stale != v1_reloaded and calls == 5

    assert cache.get_or_load(tmp_path / "missing.png", (120, 170), loader) is None


def wait_library(app, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while app.library_tab.loading:
        assert time.time() < deadline
        app.update()
        time.sleep(0.01)


def test_app_library_tab_and_non_blocking_browsing_during_run(
    app, raws: Path, monkeypatch: pytest.MonkeyPatch
):
    # Run one chapter first so Library has a chapter card
    cfg = fake_config("work")
    run_chapter(cfg, "Lib Series", "1", str(raws))
    app.fake_var.set(True)
    app.show_tab("library")
    app.reload()
    wait_library(app)
    assert any(c.series == "Lib Series" and c.chapter == "1" for c in app.library_tab.cards)
    assert len(app.library_tab.table.get_children()) == 1

    try:
        # Simulate an active job on another chapter -> header stays enabled for browsing
        app.jobs.name = "Running chapter 2"
        app.jobs.set_active("Lib Series", "2")
        app.jobs._notify()
        assert str(app.series_box.cget("state")) == "normal"
        assert str(app.chapter_box.cget("state")) == "normal"
        assert str(app.open_button.cget("state")) == "normal"

        # Opening the ACTIVE chapter skips pending_stage (check_pending=False)
        with monkeypatch.context() as patched:
            patched.setattr(
                services,
                "pending_stage",
                lambda *a, **k: (_ for _ in ()).throw(AssertionError("touched db")),
            )
            app.open_chapter("Lib Series", "2")
            assert app.view is not None and app.view.pending is None

        # Opening a finished chapter to a specific review page works cleanly
        app.open_chapter("Lib Series", "1", tab="review", page_index=1)
        assert app.current_tab() == "review" and app.review_tab.page_index == 1

        # Exporting the active chapter is refused; exporting finished ch 1 is allowed
        app.show_tab("library")
        app.library_tab.select_card("Lib Series", "1")
        assert str(app.library_tab.export_cbz_btn.cget("state")) == "normal"
        app.jobs.set_active("Lib Series", "1")
        app.jobs._notify()
        assert str(app.library_tab.export_cbz_btn.cget("state")) == "disabled"
        app.library_tab.export_selected("cbz")
        assert "run in progress" in app.status_var.get().lower()

        app.new_work()
        assert app.current_tab() == "run"
    finally:
        app.jobs.name = ""
        app.jobs.set_active("", "")


def test_job_runner_start_tracks_active_and_rejects_concurrent(app):
    import threading

    gate = threading.Event()
    results: list[str] = []

    def work() -> str:
        gate.wait(timeout=5.0)
        return "ok"

    try:
        started = app.jobs.start(
            "Running S ch1",
            work,
            results.append,
            lambda exc: results.append(f"err:{exc}"),
            series="S",
            chapter="1",
        )
        assert started is True
        assert app.jobs.busy
        assert app.jobs.active_series == "S"
        assert app.jobs.active_chapter == "1"
        assert app.jobs.is_active("S", "1")
        assert app.jobs.active_map() == {("S", "1"): "running"}
        assert (
            app.jobs.start(
                "Concurrent job",
                lambda: "nope",
                lambda _v: None,
                lambda _e: None,
                series="S",
                chapter="2",
            )
            is False
        )
    finally:
        gate.set()
    wait_idle(app)
    assert results == ["ok"]
    assert not app.jobs.busy
    assert app.jobs.active_series == ""
    assert app.jobs.active_chapter == ""
    assert app.jobs.active_map() == {}


def test_library_tab_defers_reload_and_blocks_export_while_untargeted_job_busy(
    app, raws: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = fake_config("work")
    run_chapter(cfg, "Lib Series", "1", str(raws))
    app.fake_var.set(True)
    app.show_tab("library")
    app.reload()
    wait_library(app)
    app.library_tab.select_card("Lib Series", "1")
    assert str(app.library_tab.export_cbz_btn.cget("state")) == "normal"

    try:
        app.jobs.name = "Running untargeted job"
        app.jobs.set_active("", "")
        app.jobs._notify()
        assert str(app.library_tab.export_cbz_btn.cget("state")) == "disabled"
        assert str(app.library_tab.export_draft_btn.cget("state")) == "disabled"
        assert str(app.library_tab.export_folder_btn.cget("state")) == "disabled"
        app.library_tab.export_selected("cbz")
        assert "run in progress" in app.status_var.get().lower()

        with monkeypatch.context() as patched:
            patched.setattr(
                services,
                "pending_stage",
                lambda *a, **k: (_ for _ in ()).throw(AssertionError("touched db")),
            )
            app.library_tab.reload_library()
            assert not app.library_tab.loading
            assert app.library_tab._pending_reload is True

        # Finishing the untargeted job triggers the deferred reload cleanly.
        run_chapter(cfg, "Lib Series", "2", str(raws))
        app.jobs.name = ""
        app.jobs._notify()
        wait_library(app)
        assert not app.library_tab._pending_reload
        assert any(c.series == "Lib Series" and c.chapter == "2" for c in app.library_tab.cards)
        assert str(app.library_tab.export_cbz_btn.cget("state")) == "normal"
    finally:
        app.jobs.name = ""
        app.jobs.set_active("", "")


def test_library_tab_reloads_evicted_cover_on_filter(app, raws: Path):
    from scanlation.gui.library_tab import ThumbCache

    cfg = fake_config("work")
    for series in ("Series A", "Series B", "Series C"):
        run_chapter(cfg, series, "1", str(raws))
    app.fake_var.set(True)
    app.show_tab("library")
    app.library_tab._thumbs = ThumbCache(capacity=2)
    app.reload()
    wait_library(app)

    # Filtering to an evicted series reloads its cover instead of showing "No cover".
    app.library_tab.search_var.set("Series A")
    wait_library(app)
    thumb_a = app.library_tab._card_frames[("Series A", "1")].winfo_children()[0]
    assert str(thumb_a.cget("image")) != ""
    assert thumb_a.cget("text") == ""

    app.library_tab.search_var.set("Series B")
    wait_library(app)
    thumb_b = app.library_tab._card_frames[("Series B", "1")].winfo_children()[0]
    assert str(thumb_b.cget("image")) != ""
    assert thumb_b.cget("text") == ""


def test_reader_tab_never_imports_gradio_html_builder():
    source = (
        Path(__file__).resolve().parent.parent / "src" / "scanlation" / "gui" / "reader_tab.py"
    ).read_text("utf-8")
    assert "reader_html" not in source and "import gradio" not in source


def test_reader_cache_and_lazy_scroll_window(tmp_path: Path):
    import os

    from scanlation.gui.reader_tab import ReaderCache, is_typing_widget, visible_scroll_window

    cache: ReaderCache[str] = ReaderCache(capacity=2)
    p1, p2, p3 = tmp_path / "p1.png", tmp_path / "p2.png", tmp_path / "p3.png"
    for p in (p1, p2, p3):
        p.write_bytes(b"img")
    hits: list[str] = []
    cache.get_or_load(p1, 400, 600, lambda p, w, h: hits.append(p.name) or "a")
    cache.get_or_load(p1, 400, 600, lambda p, w, h: hits.append(p.name) or "b")
    assert hits == ["p1.png"]  # hit
    cache.get_or_load(p2, 400, 600, lambda p, w, h: "c")
    cache.get_or_load(p3, 400, 600, lambda p, w, h: "d")
    assert len(cache) == 2

    # mtime change invalidates cache entry
    st = p2.stat()
    os.utime(p2, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    assert cache.get_or_load(p2, 400, 600, lambda p, w, h: "c2") == "c2"

    # 10 tall pages of 1000px each; viewport 2500..3500 -> pages 2,3 + buffer 1 -> {1,2,3,4}
    offsets = [(i * 1000, (i + 1) * 1000) for i in range(10)]
    assert visible_scroll_window(offsets, 2500, 3500, buffer_pages=1) == {1, 2, 3, 4}
    assert visible_scroll_window([], 0, 100) == set()
    assert is_typing_widget(None) is False


def test_reader_tab_navigation_raw_peek_repeat_guard_and_typing_guard(app, raws: Path):
    cfg = fake_config("work")
    run_chapter(cfg, "Read Series", "1", str(raws))
    app.fake_var.set(True)
    app.open_chapter("Read Series", "1", tab="reader")
    rd = app.reader_tab
    assert len(rd.pages) == 2 and rd.page_index == 0 and rd.rtl is True

    # RTL: ArrowLeft moves to page 1; typing focus blocks key handling
    assert rd.handle_key("Left", pressed=True, focus_widget=app.series_box) is False
    assert rd.page_index == 0
    assert rd.handle_key("Left", pressed=True, focus_widget=rd.canvas) is True
    assert rd.page_index == 1

    # Hold R: first press activates raw peek; Windows auto-repeat is a no-op; release restores
    assert rd.handle_key("r", pressed=True, focus_widget=rd.canvas) is True
    assert rd.showing_raw is True
    assert rd.handle_key("r", pressed=True, focus_widget=rd.canvas) is False  # repeat ignored
    assert rd.handle_key("r", pressed=False, focus_widget=rd.canvas) is True
    assert rd.showing_raw is False

    # Open this page in Review jumps to exact page_index
    rd.open_in_review()
    assert app.current_tab() == "review" and app.review_tab.page_index == 1


def test_reader_tab_spread_scroll_eviction_and_library_open(app, raws: Path, tmp_path: Path):
    from PIL import Image

    from scanlation.web.reader import LAYOUTS

    # Create a 6-page chapter for spread and lazy vertical-scroll eviction checks
    big_raws = tmp_path / "big_raws"
    big_raws.mkdir()
    for i in range(1, 7):
        Image.new("RGB", (400, 600), (20 * i, 40 * i, 200)).save(big_raws / f"p{i:03d}.png")

    cfg = fake_config("work")
    run_chapter(cfg, "Scroll Series", "1", str(big_raws))
    app.fake_var.set(True)
    app.show_tab("library")
    app.reload()
    wait_library(app)

    # Library Read opens the Reader tab
    app.library_tab.select_card("Scroll Series", "1")
    app.library_tab._open_read()
    assert app.current_tab() == "reader"

    rd = app.reader_tab
    assert len(rd.pages) == 6

    # Two-page spread: cover [0] alone, then [1, 2] with RTL placing page 1 on the right
    rd.set_layout(LAYOUTS[1])
    assert len(rd._displayed_slots) == 1
    rd.go_to(1)
    assert len(rd._displayed_slots) == 2
    coords = {slot.page_index: rd.canvas.coords(slot.item_id)[0] for slot in rd._displayed_slots}
    assert coords[1] > coords[2]  # RTL: page 1 is to the right of page 2

    # Hold R keeps both shown_photo and raw_photo alive and restores shown_photo on release
    shown_ids = [str(slot.shown_photo) for slot in rd._displayed_slots]
    assert rd.set_raw_peek(True) is True
    assert all(
        rd.canvas.itemcget(slot.item_id, "image") == str(slot.raw_photo)
        for slot in rd._displayed_slots
    )
    assert rd.set_raw_peek(False) is True
    assert [rd.canvas.itemcget(slot.item_id, "image") for slot in rd._displayed_slots] == shown_ids

    # Vertical scroll renders only visible window and evicts off-screen pages
    rd.set_layout(LAYOUTS[2])
    app.update()
    initial_rendered = set(rd._scroll_items)
    assert 0 in initial_rendered and len(initial_rendered) < 6
    rd.canvas.yview_moveto(1.0)
    app.update()
    bottom_rendered = set(rd._scroll_items)
    assert 5 in bottom_rendered and 0 not in bottom_rendered


def test_reader_tab_vertical_scroll_controls_popdown_focus_and_wheel_routing(
    app, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import types

    from PIL import Image

    from scanlation.gui.reader_tab import safe_focus_get
    from scanlation.web.reader import LAYOUTS

    # Short pages in vertical scroll: viewport is taller than the last page, so yview_moveto clamps
    short_raws = tmp_path / "short_raws"
    short_raws.mkdir()
    for i in range(1, 6):
        Image.new("RGB", (800, 350), (30 * i, 60, 180)).save(short_raws / f"p{i:03d}.png")

    cfg = fake_config("work")
    run_chapter(cfg, "VScroll Series", "1", str(short_raws))
    app.fake_var.set(True)
    app.open_chapter("VScroll Series", "1", tab="reader")
    rd = app.reader_tab
    rd.set_layout(LAYOUTS[2])
    app.update()

    # go_to(last_page) preserves page_index == 4 and updates Prev/Next even after idle yscroll
    rd.go_to(4)
    app.update()
    assert rd.page_index == 4
    assert str(rd.prev_btn.cget("state")) == "normal"
    assert str(rd.next_btn.cget("state")) == "disabled"

    # User scroll back to top updates page_index and Prev/Next controls
    rd.canvas.yview_moveto(0.0)
    rd._pin_page_index = False
    rd._update_scroll_visible(update_page_index=True)
    assert rd.page_index == 0
    assert str(rd.prev_btn.cget("state")) == "disabled"
    assert str(rd.next_btn.cget("state")) == "normal"

    # User scroll down via _update_scroll_visible(update_page_index=True) enables Prev
    rd.canvas.yview_moveto(1.0)
    rd._update_scroll_visible(update_page_index=True)
    assert rd.page_index > 0
    assert str(rd.prev_btn.cget("state")) == "normal"

    # _on_app_key safely ignores keys when focus_get() raises KeyError (Combobox popdown)
    with monkeypatch.context() as patched:
        patched.setattr(app, "focus_get", lambda: (_ for _ in ()).throw(KeyError("popdown")))
        assert safe_focus_get(app) is None
        before = rd.page_index
        ev = types.SimpleNamespace(keysym="Left")
        assert rd._on_app_key(ev, pressed=True) is None  # type: ignore[arg-type]
        assert rd.page_index == before

    # Window-level wheel scrolls canvas even when focus is elsewhere (pointer over canvas)
    rd.canvas.yview_moveto(0.0)
    app.update()
    rd.prev_btn.focus_set()
    with monkeypatch.context() as patched:
        patched.setattr(rd, "winfo_containing", lambda _x, _y: rd.canvas)
        wheel_ev = types.SimpleNamespace(
            widget=rd.prev_btn,
            delta=-120,
            num=0,
            state=0,
            x_root=rd.canvas.winfo_rootx() + 20,
            y_root=rd.canvas.winfo_rooty() + 20,
        )
        assert rd._on_app_wheel(wheel_ev) == "break"  # type: ignore[arg-type]
    assert rd.canvas.yview()[0] > 0.0


def test_run_tab_decoupled_from_header_and_unified_series_queue(app, tmp_path: Path, raws: Path):
    from PIL import Image

    run = app.run_tab
    app.fake_var.set(True)
    # Run Demo Series via demo button, then browse it in header: Run's target stays independent
    run.run_demo()
    wait_idle(app)
    run.new_target()
    assert run.target_series_var.get() == "" and run.target_chapter_var.get() == "1"
    app.open_chapter("Demo Series", "1", tab="review")
    assert run.target_series_var.get() == ""  # header browsing never overwrites Run target
    # Review apply still uses the reviewed chapter's own saved config even when Run target is empty
    rev = app.review_tab
    rev.editor.delete("1.0", "end")
    rev.editor.insert("1.0", "Edited while Run target is blank")
    app.update()
    rev.submit()
    wait_idle(app)
    assert app.status_var.get() == "Re-typeset 1 page(s)."

    # Pick a 2-chapter series folder -> populates checklist, toggle off ch 2, run only ch 1
    series_dir = tmp_path / "QueueTest"
    for ch in ("1", "2"):
        p = series_dir / ch / "001.png"
        p.parent.mkdir(parents=True)
        Image.new("RGB", (200, 300), "white").save(p)
    run.input_var.set(str(series_dir))
    run.inspect_current_input()
    assert run.plan is not None and run.plan.kind == "series_folder"
    assert run.target_series_var.get() == "QueueTest"
    assert len(run.plan.chapters) == 2
    run.toggle_queue_item(1)  # exclude chapter 2
    assert run.plan.chapters[1].included is False
    run.sfx_var.set(True)
    run.temp_var.set("0.3")
    run.thinking_var.set("off")
    opts = run.build_run_options()
    assert opts.temperature == 0.3 and opts.thinking is False and opts.sfx == "subtitle"

    run.start_run()
    wait_idle(app)
    assert services.chapter_names(fake_config("work").work_dir, "QueueTest") == ["1"]
    ws1 = Workspace(fake_config("work").work_dir, "QueueTest", "1")
    assert ws1.load_run_settings().get("sfx") == "subtitle"
    assert ws1.load_run_settings().get("temperature") == "0.3"


def test_run_tab_comic_language_pair_and_cross_restart_continue(app, raws: Path, monkeypatch):
    run = app.run_tab
    run.new_target()
    # Comic mode has two language pairs (en->ms and ms->en)
    run.mode_var.set("comic")
    run._mode_changed()
    assert set(run.lang_pair_box.cget("values")) == {"en -> ms", "ms -> en"}
    run.lang_pair_var.set("ms -> en")
    assert run.selected_language_pair() == ("ms", "en")

    # Cross-restart Continue: load_target checks disk pending_stage directly
    from scanlation.agents import cleaner

    app.fake_var.set(True)
    run.mode_var.set("manga")
    run.target_series_var.set("Restart Resume")
    run.target_chapter_var.set("4")
    run.input_var.set(str(raws))
    with monkeypatch.context() as patched:

        def fail(*_a, **_k):
            raise RuntimeError("crash")

        patched.setattr(cleaner, "run", fail)
        run.start_run()
        wait_idle(app)
    run.new_target()
    assert str(run.continue_button.cget("state")) == "disabled"
    app.load_into_run("Restart Resume", "4")
    assert str(run.continue_button.cget("state")) == "normal"


def test_run_tab_manual_target_not_clobbered_and_options_validation(app, tmp_path: Path):
    from PIL import Image

    run = app.run_tab
    run.new_target()
    run.target_series_var.set("Manual Name")
    run.target_chapter_var.set("9")

    ch_dir = tmp_path / "AutoSeries" / "ch03"
    ch_dir.mkdir(parents=True)
    Image.new("RGB", (200, 300), "white").save(ch_dir / "001.png")
    run.input_var.set(str(ch_dir))
    run.inspect_current_input()
    assert run.target_series_var.get() == "Manual Name"
    assert run.target_chapter_var.get() == "9"

    run.temp_var.set("not-a-float")
    with pytest.raises(ValueError, match="Temperature"):
        run.build_run_options()
    run.temp_var.set("")
    run.qc_rounds_var.set("-1")
    with pytest.raises(ValueError, match="QC"):
        run.build_run_options()
    run.qc_rounds_var.set("")
    run.context_len_var.set("0")
    with pytest.raises(ValueError, match="context"):
        run.build_run_options()


def test_run_tab_new_target_after_series_folder_re_inspects_on_start(app, tmp_path: Path):
    from PIL import Image

    run = app.run_tab
    app.fake_var.set(True)
    series_dir = tmp_path / "SeriesRoot"
    for ch in ("1", "2"):
        p = series_dir / ch / "001.png"
        p.parent.mkdir(parents=True)
        Image.new("RGB", (200, 300), "white").save(p)

    run.input_var.set(str(series_dir))
    run.inspect_current_input()
    assert run.plan is not None and run.plan.kind == "series_folder"

    run.new_target()
    run.target_series_var.set("ReinspectQueue")
    run.start_run()
    wait_idle(app)
    assert services.chapter_names(fake_config("work").work_dir, "ReinspectQueue") == ["1", "2"]


def test_run_tab_load_target_restores_queue_review_policy(app, tmp_path: Path):
    from PIL import Image

    run = app.run_tab
    app.fake_var.set(True)
    series_dir = tmp_path / "PolicyQueue"
    p = series_dir / "1" / "001.png"
    p.parent.mkdir(parents=True)
    Image.new("RGB", (200, 300), "white").save(p)

    run.input_var.set(str(series_dir))
    run.inspect_current_input()
    run.review_var.set("Never pause")
    run.start_run()
    wait_idle(app)

    ws1 = Workspace(fake_config("work").work_dir, "PolicyQueue", "1")
    assert ws1.load_run_settings().get("review") == "never"

    run.new_target()
    assert run.review_var.get() == "As in the config file"
    run.load_target("PolicyQueue", "1")
    assert run.review_var.get() == "Never pause"


def test_review_tab_never_imports_gradio_box_baker():
    source = (
        Path(__file__).resolve().parent.parent / "src" / "scanlation" / "gui" / "review_tab.py"
    ).read_text("utf-8")
    assert "web.review" not in source and "web import review" not in source
    assert "import gradio" not in source


def test_canvas_to_bbox_coordinate_math_and_min_box_filter():
    from scanlation.gui.widgets import canvas_to_bbox

    # Scale 0.5, origin (20, 10): canvas (40,30)->(140,130) maps to image (40,40)->(240,240)
    box = canvas_to_bbox(40, 30, 140, 130, origin=(20, 10), scale=0.5, width=300, height=400)
    assert box is not None and (box.x1, box.y1, box.x2, box.y2) == (40, 40, 240, 240)
    # Reverse drag and out-of-bounds clamp
    clamped = canvas_to_bbox(200, 250, 0, 0, origin=(20, 10), scale=0.5, width=300, height=400)
    assert clamped is not None and (clamped.x1, clamped.y1, clamped.x2, clamped.y2) == (
        0,
        0,
        300,
        400,
    )
    # Slip smaller than 8px returns None
    assert canvas_to_bbox(40, 30, 43, 33, origin=(20, 10), scale=1.0, width=300, height=400) is None


def test_review_tab_light_editor_risky_lines_jk_guard_and_history(app, raws: Path):
    from scanlation.schema import BBox

    cfg = fake_config("work")
    run_chapter(cfg, "Edit Series", "1", str(raws))
    app.fake_var.set(True)
    app.open_chapter("Edit Series", "1", tab="review")
    rev = app.review_tab

    # Compare -> Draw a box switches back to typeset; Draw -> Compare switches tool back to pick
    rev.kind_var.set("compare")
    rev._show_page()
    rev.tool_var.set("draw")
    rev._tool_changed()
    assert rev.kind_var.get() == "typeset" and rev.image._tool == "draw"
    rev.kind_var.set("compare")
    rev._view_changed()
    assert rev.tool_var.get() == "pick" and rev.image._tool == "pick"

    # Light editor: set_kind and set_lettering update script, line history, and edit log
    rev.editor_kind_var.set("thought")
    rev.apply_kind()
    assert rev._block() is not None and rev._block().kind == "thought"
    rev.font_size_var.set("20")
    rev.apply_lettering()
    assert rev._block().font_size == 20
    assert len(rev.edit_log_tree.get_children()) >= 2
    assert len(rev.history_tree.get_children()) >= 2

    # Draw box (add_box) and Delete box run via JobRunner
    rev.new_kind_var.set("dialogue")
    rev.on_box_drawn(BBox(x1=10, y1=10, x2=120, y2=90))
    wait_idle(app)
    added_id = rev.block_id
    assert added_id is not None and rev._page().block(added_id) is not None
    rev.confirm_delete_var.set(True)
    rev.delete_selected_box()
    wait_idle(app)
    assert rev._page().block(added_id) is None

    # Risky lines navigation & J/K shortcuts ignore typing inside editor/source_entry
    assert rev.handle_key("j", focus_widget=rev.editor) is False
    assert rev.handle_key("k", focus_widget=rev.source_entry) is False
    assert rev.handle_key("j", focus_widget=rev.font_size_entry) is False
    assert rev.handle_key("k", focus_widget=rev.breaks_text) is False

    # Add a ticket so risky_lines has at least one item and verify J/K step across lines
    ws = Workspace(cfg.work_dir, "Edit Series", "1")
    p2 = ws.load("p002")
    from scanlation.schema import Ticket

    p2.tickets.append(
        Ticket(
            id="t99",
            page_id="p002",
            block_id=p2.ordered()[0].id,
            round=1,
            severity="major",
            category="accuracy",
            source="llm",
            message="Check phrasing",
        )
    )
    ws.save(p2)
    app.reload()
    assert len(rev.risky_tree.get_children()) >= 1
    assert rev.handle_key("j", focus_widget=rev.lines) is True
    assert rev._page() is not None and rev._page().page_id == "p002"

    # Active-chapter guard locks Review edits & Light editor; other-chapter busy locks GPU actions
    try:
        app.jobs.name = "Running"
        app.jobs.set_active("Edit Series", "1")
        app.jobs._notify()
        assert str(rev.editor.cget("state")) == "disabled"
        assert str(rev.apply_button.cget("state")) == "disabled"
        assert str(rev.discard_button.cget("state")) == "disabled"
        assert str(rev.set_kind_button.cget("state")) == "disabled"
        assert str(rev.set_lettering_button.cget("state")) == "disabled"
        assert str(rev.delete_box_button.cget("state")) == "disabled"
        assert str(rev.draw_tool_button.cget("state")) == "disabled"
        assert str(rev.retranslate_button.cget("state")) == "disabled"

        # When another chapter of the SAME series is running, synchronous Light editor is disabled
        app.jobs.set_active("Edit Series", "2")
        app.jobs._notify()
        assert str(rev.set_kind_button.cget("state")) == "disabled"
        assert str(rev.set_lettering_button.cget("state")) == "disabled"
        assert str(rev.editor_kind_box.cget("state")) == "disabled"
        assert str(rev.font_size_entry.cget("state")) == "disabled"
        assert str(rev.breaks_text.cget("state")) == "disabled"

        # When another series is running, GPU actions remain disabled while editor/kind stay usable
        app.jobs.set_active("Other Series", "2")
        app.jobs._notify()
        assert str(rev.editor.cget("state")) == "normal"
        assert str(rev.set_kind_button.cget("state")) == "normal"
        assert str(rev.set_lettering_button.cget("state")) == "normal"
        assert str(rev.retranslate_button.cget("state")) == "disabled"
        assert str(rev.delete_box_button.cget("state")) == "disabled"
        assert str(rev.draw_tool_button.cget("state")) == "disabled"
        assert str(rev.apply_button.cget("state")) == "disabled"
    finally:
        app.jobs.name = ""
        app.jobs.set_active("", "")
        app.jobs._notify()


def test_memory_tab_csv_character_crud_active_guard_and_eval_postedit(
    app, raws: Path, tmp_path: Path
):
    cfg = fake_config("work")
    run_chapter(cfg, "Mem Series", "1", str(raws))
    app.fake_var.set(True)
    app.open_chapter("Mem Series", "1", tab="memory")
    mem = app.memory_tab

    # CSV export & import
    csv_out = tmp_path / "out.csv"
    mem.export_csv(str(csv_out))
    assert csv_out.exists()
    seed = tmp_path / "seed.csv"
    seed.write_text("term,translation,type\nテスト,TestTerm,term\n", encoding="utf-8")
    mem.import_csv(str(seed))
    assert any(e.term == "テスト" for e in mem.memory.glossary)

    # Character edit and delete
    assert mem.memory.characters
    first_char = mem.memory.characters[0].name
    mem.characters.selection_set("0")
    mem.edit_selected_character(notes="Updated note")
    assert any(c.name == first_char and c.notes == "Updated note" for c in mem.memory.characters)
    before_count = len(mem.memory.characters)
    mem.characters.selection_set("0")
    assert mem.delete_selected_character() is True
    assert len(mem.memory.characters) == before_count - 1

    # active_series write guard disables lock/import/character edit on Mem Series, not Other Series
    try:
        app.jobs.name = "Running"
        app.jobs.set_active("Mem Series", "2")
        app.jobs._notify()
        assert str(mem.lock_button.cget("state")) == "disabled"
        assert str(mem.import_csv_button.cget("state")) == "disabled"
        assert str(mem.edit_char_button.cget("state")) == "disabled"
        assert str(mem.delete_char_button.cget("state")) == "disabled"
        assert str(mem.export_csv_button.cget("state")) == "normal"

        app.jobs.set_active("Different Series", "1")
        app.jobs._notify()
        assert str(mem.lock_button.cget("state")) == "normal"
        assert str(mem.import_csv_button.cget("state")) == "normal"
        assert str(mem.edit_char_button.cget("state")) == "normal"
        assert str(mem.delete_char_button.cget("state")) == "normal"
    finally:
        app.jobs.name = ""
        app.jobs.set_active("", "")
        app.jobs._notify()

    # EvalTab shows post-editing stats when present in chapter_report.json
    ws = Workspace(cfg.work_dir, "Mem Series", "1")
    rep = json.loads(ws.report_path.read_text("utf-8"))
    rep["post_editing"] = {
        "lines_touched": 3,
        "lines_changed": 2,
        "char_edit_rate": 0.125,
        "source_corrections": 1,
        "review_wait_minutes": 4.5,
        "active_minutes": 1.2,
    }
    ws.report_path.write_text(json.dumps(rep), "utf-8")
    app.open_chapter("Mem Series", "1", tab="eval")
    assert "3" in app.eval_tab.postedit_var.get() and "12.5%" in app.eval_tab.postedit_var.get()
    assert app.eval_tab.postedit_vars["lines_touched"].get() == "3"
    assert app.eval_tab.postedit_vars["char_edit_rate"].get() == "12.5%"


def test_image_view_rubber_band_draw_and_review_tab_app_key_guards(
    app, raws: Path, monkeypatch: pytest.MonkeyPatch
):
    import types

    from PIL import Image

    from scanlation.gui.widgets import ImageView

    drawn = []
    view = ImageView(app, on_draw=drawn.append)
    view.pack()
    view.canvas.configure(width=200, height=200)
    img = Image.new("RGB", (400, 400), "white")
    view.show(img)
    view.zoom_to(2.0)  # 800x800 on a 200x200 canvas -> scrollbars active
    settle(app)
    view.canvas.xview_moveto(0.25)  # scrolled 200px right
    view.canvas.yview_moveto(0.25)  # scrolled 200px down
    view.set_tool("draw")
    assert view.canvas.cget("cursor") == "crosshair"

    view._press(types.SimpleNamespace(x=20, y=20))  # type: ignore[arg-type]
    assert view._rubber_id is not None
    view._drag(types.SimpleNamespace(x=100, y=120))  # type: ignore[arg-type]
    view._release(types.SimpleNamespace(x=100, y=120))  # type: ignore[arg-type]
    assert len(drawn) == 1
    assert drawn[0].w > 0 and drawn[0].h > 0
    # Canvas coords shifted by canvasx/canvasy scroll offset and divided by scale=2.0
    assert drawn[0].x1 > 0 and drawn[0].y1 > 0
    view.destroy()

    # Window-level _on_app_key respects current_tab() and popdown focus KeyError
    cfg = fake_config("work")
    run_chapter(cfg, "Key Series", "1", str(raws))
    app.fake_var.set(True)
    app.open_chapter("Key Series", "1", tab="memory")
    rev = app.review_tab
    ev = types.SimpleNamespace(keysym="j")
    assert rev._on_app_key(ev) is None  # type: ignore[arg-type] - ignored on non-review tab

    app.show_tab("review")
    with monkeypatch.context() as patched:
        patched.setattr(app, "focus_get", lambda: (_ for _ in ()).throw(KeyError("popdown")))
        assert rev._on_app_key(ev) is None  # type: ignore[arg-type] - ignored on popdown focus


def test_review_tab_stale_async_callbacks_ignore_switched_chapter(
    app, raws: Path, monkeypatch: pytest.MonkeyPatch
):
    from scanlation.schema import BBox

    cfg = fake_config("work")
    run_chapter(cfg, "Switch Series", "1", str(raws))
    run_chapter(cfg, "Switch Series", "2", str(raws))
    app.fake_var.set(True)
    app.open_chapter("Switch Series", "1", tab="review")
    rev = app.review_tab

    captured: list[tuple[object, object]] = []

    def fake_start(name, work, done, failed, *, series="", chapter=""):
        captured.append((work, done))
        return True

    reloads = 0

    def count_reload() -> None:
        nonlocal reloads
        reloads += 1

    with monkeypatch.context() as patched:
        patched.setattr(app.jobs, "start", fake_start)
        patched.setattr(app, "reload", count_reload)

        rev.new_kind_var.set("dialogue")
        rev.on_box_drawn(BBox(x1=10, y1=10, x2=120, y2=90))
        rev.confirm_delete_var.set(True)
        rev.delete_selected_box()
        rev._retranslate()
        rev.edits[("p001", "b1")] = "Ch1 edit"
        rev.submit()

    assert len(captured) == 4

    # User switches to Chapter 2 before any of the 4 callbacks finish
    from scanlation.gui import app as app_mod

    with monkeypatch.context() as patched:
        patched.setattr(app_mod.messagebox, "askyesno", lambda *_a, **_k: True)
        app.open_chapter("Switch Series", "2", tab="review")
    ch2_block = rev.block_id
    rev.tool_var.set("draw")
    rev.confirm_delete_var.set(True)
    rev.edits[("p001", "b1")] = "Ch2 edit"
    reloads = 0

    with monkeypatch.context() as patched:
        patched.setattr(app, "reload", count_reload)
        # Run all 4 captured done() callbacks for Chapter 1 while Chapter 2 is shown
        new_block = rev._block()
        assert new_block is not None
        captured[0][1](new_block)  # type: ignore[operator]
        captured[1][1](None)  # type: ignore[operator]
        captured[2][1]("Translated ch1 line")  # type: ignore[operator]
        captured[3][1](services.ReviewOutcome(closed=False, edits=1, touched=["p001"], result=None))  # type: ignore[operator]

    assert reloads == 0
    assert rev.block_id == ch2_block
    assert rev.tool_var.get() == "draw"
    assert rev.confirm_delete_var.get() is True
    assert rev.edits == {("p001", "b1"): "Ch2 edit"}


def test_memory_tab_refresh_error_clears_stale_state_and_locks_writes(
    app, raws: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = fake_config("work")
    run_chapter(cfg, "Err Series", "1", str(raws))
    app.fake_var.set(True)
    app.open_chapter("Err Series", "1", tab="memory")
    mem = app.memory_tab
    assert mem.memory.exists and len(mem.glossary.get_children()) > 0
    assert len(mem.characters.get_children()) > 0

    with monkeypatch.context() as patched:
        patched.setattr(
            services,
            "load_memory",
            lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("database is locked")),
        )
        app.open_chapter("Other Locked Series", "1", tab="memory")

    assert "Could not read the series memory" in mem.summary_var.get()
    assert not mem.memory.exists
    assert len(mem.glossary.get_children()) == 0
    assert len(mem.characters.get_children()) == 0
    assert str(mem.lock_button.cget("state")) == "disabled"
    assert str(mem.import_csv_button.cget("state")) == "disabled"
    assert str(mem.edit_char_button.cget("state")) == "disabled"
    assert str(mem.delete_char_button.cget("state")) == "disabled"
    assert str(mem.export_csv_button.cget("state")) == "disabled"


def test_run_tab_continue_uses_chapter_config_independent_of_dropdowns(
    app, raws: Path, monkeypatch: pytest.MonkeyPatch
):
    from scanlation.agents import cleaner
    from scanlation.gui import run_tab as run_tab_mod
    from scanlation.run_options import RunOptions

    run = app.run_tab
    app.fake_var.set(True)
    run.new_target()
    run.target_series_var.set("Saved Continue")
    run.target_chapter_var.set("3")
    run.input_var.set(str(raws))
    run.preset_var.set("no_memory")
    run.review_var.set("Never pause")
    run.sfx_var.set(True)
    run.temp_var.set("0.25")
    run.qc_rounds_var.set("1")
    with monkeypatch.context() as patched:

        def fail_cleaner(*_a, **_k):
            raise RuntimeError("boom")

        patched.setattr(cleaner, "run", fail_cleaner)
        run.start_run()
        wait_idle(app)

    # Mark the chapter as scripted (as web/runs or scripted runs do) and reset UI dropdowns
    ws = Workspace(fake_config("work").work_dir, "Saved Continue", "3")
    ws.save_run_settings(models=services.SCRIPTED)
    run.new_target()
    app.fake_var.set(False)
    run.preset_var.set("full")
    run.review_var.set("As in the config file")
    run.sfx_var.set(False)
    run.temp_var.set("")
    run.qc_rounds_var.set("")
    run.target_series_var.set("Saved Continue")
    run.target_chapter_var.set("3")

    seen: list[Config] = []

    def fake_run_chapter(cfg: Config, series: str, chapter: str, *_a, **_k):
        seen.append(cfg)
        return run_chapter(cfg, series, chapter, "", continue_after_crash=True)

    with monkeypatch.context() as patched:
        patched.setattr(run_tab_mod, "run_chapter", fake_run_chapter)
        run.continue_run()
        wait_idle(app)

    assert len(seen) == 1
    used = seen[0]
    assert used.models["default"].provider == "fake"
    assert all(m.provider == "fake" for m in used.models.values())
    assert used.pipeline.use_memory is False
    assert used.pipeline.human_review == "never"
    assert used.sfx.mode == "subtitle"
    assert used.pipeline.temperature == 0.25
    assert used.pipeline.max_qc_rounds == 1
    assert isinstance(RunOptions(), RunOptions)


def test_run_tab_inspect_clears_stale_auto_series_and_resets_image_chapter(app, tmp_path: Path):
    import zipfile

    from PIL import Image

    def img(p: Path) -> Path:
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (200, 300), "white").save(p)
        return p

    alpha_ch = tmp_path / "AlphaManga" / "Ch.05"
    img(alpha_ch / "001.png")
    generic_ch = tmp_path / "Downloads" / "1"
    img(generic_ch / "001.png")
    marker_cbz = tmp_path / "c001.cbz"
    with zipfile.ZipFile(marker_cbz, "w") as zf:
        zf.write(img(tmp_path / "_p.png"), "001.png")
    loose_img = img(tmp_path / "Images" / "page1.png")

    run = app.run_tab
    run.new_target()

    run.input_var.set(str(alpha_ch))
    run.inspect_current_input()
    assert run.target_series_var.get() == "AlphaManga"
    assert run.target_chapter_var.get() == "5"

    # Switching to generic Downloads/1 clears stale auto-filled series and updates chapter
    run.input_var.set(str(generic_ch))
    run.inspect_current_input()
    assert run.target_series_var.get() == ""
    assert run.target_chapter_var.get() == "1"

    # Re-fill from AlphaManga/Ch.05, then switch to marker-only c001.cbz
    run.input_var.set(str(alpha_ch))
    run.inspect_current_input()
    assert run.target_series_var.get() == "AlphaManga"
    assert run.target_chapter_var.get() == "5"

    run.input_var.set(str(marker_cbz))
    run.inspect_current_input()
    assert run.target_series_var.get() == ""
    assert run.target_chapter_var.get() == "1"

    # Re-fill from AlphaManga/Ch.05, then switch to loose image files
    run.input_var.set(str(alpha_ch))
    run.inspect_current_input()
    assert run.target_series_var.get() == "AlphaManga"
    assert run.target_chapter_var.get() == "5"

    run.files = [str(loose_img)]
    run.input_var.set("")
    run.inspect_current_input()
    assert run.target_series_var.get() == ""
    assert run.target_chapter_var.get() == "1"


def test_library_tab_export_double_click_guard_disables_buttons_until_done(
    app, raws: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = fake_config("work")
    run_chapter(cfg, "Export Guard", "1", str(raws))
    app.fake_var.set(True)
    app.reload()
    wait_idle(app)
    lib = app.library_tab
    while lib.loading:
        app.update()
        time.sleep(0.01)
    lib.select_card("Export Guard", "1")

    side_calls: list[tuple[object, object, object]] = []
    with monkeypatch.context() as patched:
        patched.setattr(app.jobs, "side", lambda w, d, f: side_calls.append((w, d, f)))
        lib.export_selected("cbz")
        lib.export_selected("cbz")

    assert len(side_calls) == 1
    assert str(lib.export_cbz_btn.cget("state")) == "disabled"
    assert str(lib.export_draft_btn.cget("state")) == "disabled"
    assert str(lib.export_folder_btn.cget("state")) == "disabled"

    # Failure clears guard and re-enables export buttons
    side_calls[0][2](RuntimeError("disk full"))  # type: ignore[operator]
    assert str(lib.export_cbz_btn.cget("state")) == "normal"

    # Second export succeeds and re-enables buttons on done()
    with monkeypatch.context() as patched:
        patched.setattr(app.jobs, "side", lambda w, d, f: side_calls.append((w, d, f)))
        lib.export_selected("draft")
    assert len(side_calls) == 2
    assert str(lib.export_draft_btn.cget("state")) == "disabled"
    side_calls[1][1]("Draft written: out.cbz (2 pages)")  # type: ignore[operator]
    assert str(lib.export_cbz_btn.cget("state")) == "normal"


def test_job_runner_is_active_and_web_library_normalize_slug(app, raws: Path):
    from scanlation.web import library as web_library

    try:
        app.jobs.name = "Running"
        app.jobs.set_active("My Series", "1")
        assert app.jobs.is_active("My_Series", "1") is True
        assert app.jobs.is_active("My_Series") is True
        assert app.jobs.is_active("Other Series", "1") is False

        app.jobs.set_active("", "")
        assert app.jobs.is_active("untitled", "untitled") is False
    finally:
        app.jobs.name = ""
        app.jobs.set_active("", "")

    cfg = fake_config("work")
    run_chapter(cfg, "My_Series", "1", str(raws))
    card = web_library.chapter_card(
        cfg,
        "My_Series",
        "1",
        active_override={("My Series", "1"): "running"},
    )
    assert card.status == "running"


def test_run_tab_queue_status_refreshes_on_target_series_and_rerun_toggle(app, tmp_path: Path):
    from PIL import Image

    series_dir = tmp_path / "SeriesRoot"
    for ch in ("1", "2"):
        p = series_dir / ch / "001.png"
        p.parent.mkdir(parents=True)
        Image.new("RGB", (200, 300), "white").save(p)

    ws1 = Workspace(fake_config("work").work_dir, "DoneSeries", "1")
    ws1.root.mkdir(parents=True)
    ws1.report_path.write_text(json.dumps({"pages": 1}), encoding="utf-8")

    run = app.run_tab
    run.new_target()
    run.input_var.set(str(series_dir))
    run.inspect_current_input()
    assert run.plan is not None and run.plan.kind == "series_folder"
    assert [c.status for c in run.plan.chapters] == ["new", "new"]
    assert [c.included for c in run.plan.chapters] == [True, True]

    # Change target series to DoneSeries and flush debounce
    run.target_series_var.set("DoneSeries")
    if run._target_after_id is not None:
        run.after_cancel(run._target_after_id)
        run._debounced_target_refresh()
    assert [c.status for c in run.plan.chapters] == ["done", "new"]
    assert [c.included for c in run.plan.chapters] == [False, True]
    row0 = run.queue_tree.item("0", "values")
    assert row0[0] == "[ ]" and row0[4] == "done"

    # Toggle rerun_queue_var ON -> closed chapters auto-checked
    run.rerun_queue_var.set(True)
    assert [c.included for c in run.plan.chapters] == [True, True]
    assert run.queue_tree.item("0", "values")[0] == "[✓]"

    # Toggle rerun_queue_var OFF -> closed chapters unchecked again
    run.rerun_queue_var.set(False)
    assert [c.included for c in run.plan.chapters] == [False, True]
    assert run.queue_tree.item("0", "values")[0] == "[ ]"

    # Change target series to FreshSeries -> statuses reset to new / included
    run.target_series_var.set("FreshSeries")
    if run._target_after_id is not None:
        run.after_cancel(run._target_after_id)
        run._debounced_target_refresh()
    assert [c.status for c in run.plan.chapters] == ["new", "new"]
    assert [c.included for c in run.plan.chapters] == [True, True]


def test_memory_tab_character_dialog_stays_open_on_save_error(
    app, raws: Path, monkeypatch: pytest.MonkeyPatch
):
    import tkinter as tk
    from tkinter import ttk

    cfg = fake_config("work")
    run_chapter(cfg, "Dialog Series", "1", str(raws))
    app.fake_var.set(True)
    app.open_chapter("Dialog Series", "1", tab="memory")
    mem = app.memory_tab
    assert mem.memory.characters
    mem.characters.selection_set("0")
    mem.open_character_dialog()

    dialogs = [w for w in mem.winfo_children() if isinstance(w, tk.Toplevel)]
    assert len(dialogs) == 1
    dialog = dialogs[0]

    def walk(widget: tk.Misc) -> list[tk.Misc]:
        out = [widget]
        for child in widget.winfo_children():
            out.extend(walk(child))
        return out

    widgets = walk(dialog)
    entries = [w for w in widgets if isinstance(w, ttk.Entry)]
    save_btn = next(
        w for w in widgets if isinstance(w, ttk.Button) and str(w.cget("text")) == "Save"
    )
    entries[0].delete(0, "end")
    entries[0].insert(0, "Updated Hero")

    # Save failure (e.g., locked DB) must keep dialog open with inline error visible
    with monkeypatch.context() as patched:
        patched.setattr(
            services,
            "edit_character",
            lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("database is locked")),
        )
        save_btn.invoke()
        settle(app)
        assert dialog.winfo_exists()
        error_labels = [
            str(w.cget("text"))
            for w in widgets
            if isinstance(w, ttk.Label) and "database is locked" in str(w.cget("text"))
        ]
        assert error_labels

    # Retrying once DB succeeds saves the user's edits and closes the modal
    save_btn.invoke()
    settle(app)
    assert not dialog.winfo_exists()
    assert any(c.name == "Updated Hero" for c in mem.memory.characters)


def test_review_tab_light_editor_fits_within_minsize(app, raws: Path):
    cfg = fake_config("work")
    run_chapter(cfg, "Layout Series", "1", str(raws))
    app.fake_var.set(True)
    app.geometry("1080x720")
    app.open_chapter("Layout Series", "1", tab="review")
    rev = app.review_tab
    if not rev.light_open_var.get():
        rev._toggle_light()
    settle(app)

    assert int(rev.set_kind_button.grid_info()["row"]) == 0
    assert int(rev.set_lettering_button.grid_info()["row"]) == 1
    # Pixel widths depend on the platform's default Tk fonts and DPI (Xvfb on Linux CI
    # measures wider), so only check the fit on Windows, where the app is primarily used.
    if sys.platform == "win32":
        assert rev.light_body.winfo_reqwidth() <= rev.light_body.winfo_width()
