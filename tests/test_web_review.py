"""The browser Review tab and the light editor (phase 6), as plain functions: no browser,
no GPU. The scripted OCR reads from the demo pages' truth files, so a deleted bubble can
be drawn again and read back."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scanlation.agents import typesetter
from scanlation.config import fake_config
from scanlation.edit_log import read_log
from scanlation.eval.postedit import post_editing
from scanlation.gui import services
from scanlation.schema import BBox, TextBlock
from scanlation.web import editor, review, runs
from scanlation.web.jobs import JobManager
from scanlation.workspace import Workspace

from .conftest import SERIES, make_deps


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> runs.AppSettings:
    monkeypatch.chdir(tmp_path)
    return runs.AppSettings(config_path="", fake=True)


@pytest.fixture
def manager():
    jobs = JobManager()
    yield jobs
    jobs.close()


def run(manager: JobManager, settings: runs.AppSettings, raws: Path, **kw) -> services.ChapterView:
    job = runs.start_run(manager, settings, SERIES, "1", source=str(raws), **kw)
    manager.wait(job.id, 120)
    return services.load_chapter(settings.config(), SERIES, "1")


# ---- Review -------------------------------------------------------------------------------


def test_review_banner_lines_and_edits(settings, manager: JobManager, raws: Path):
    view = run(manager, settings, raws, review="Always pause before closing")
    page = view.pages[0]
    first, second = page.ordered()[:2]
    edits: review.Edits = {}
    shown = review.banner(view, edits)
    assert shown.title == "Waiting for your review" and shown.can_apply
    assert shown.apply_label == "Approve and close chapter"
    edits = review.set_edit(view.pages, edits, page.page_id, first.id, "Hello there.")
    edits = review.set_edit(view.pages, edits, page.page_id, second.id, second.translation)
    assert edits == {f"{page.page_id}/{first.id}": "Hello there."}  # unchanged text: no edit
    assert review.banner(view, edits).apply_label == "Apply 1 edit(s) and close chapter"
    rows = review.line_rows(page, edits)
    assert rows[0][:2] == ["1", first.id] and rows[0][3] == "Hello there."
    assert rows[0][5] == "edited"
    assert review.edits_by_page(edits) == {page.page_id: {first.id: "Hello there."}}
    edits = review.set_edit(view.pages, edits, page.page_id, first.id, first.translation)
    assert edits == {}
    busy = review.banner(view, {}, busy="Run chapter 1")
    assert not busy.can_apply


def test_review_page_views_and_clicking_a_box(settings, manager: JobManager, raws: Path):
    view = run(manager, settings, raws)
    page = view.pages[0]
    block = page.ordered()[0]
    picture = review.draw_page(view, page, "typeset", selected=block.id, panels=True)
    assert picture is not None and picture.size == (page.width, page.height)
    for kind in ("raw", "clean", "mask"):
        assert review.draw_page(view, page, kind) is not None
    compare = review.draw_page(view, page, "compare")
    assert compare is not None and compare.width == 2 * page.width + review.COMPARE_GAP
    box = block.bubble or block.bbox
    cx, cy = box.center
    assert review.block_at(page, *review.page_point(page, "typeset", cx, cy)) == block.id
    right = page.width + review.COMPARE_GAP + cx  # the same box on the typeset half
    assert review.block_at(page, *review.page_point(page, "compare", right, cy)) == block.id
    assert review.block_at(page, 0, 0) is None
    # the picked line is drawn in its own colour
    pixel = picture.getpixel((box.x1, (box.y1 + box.y2) // 2))
    assert pixel == review.COLORS["selected"]


def test_review_tickets_risky_lines_and_details(settings, manager: JobManager, raws: Path):
    view = run(manager, settings, raws, review="Always pause before closing")
    rows = review.ticket_rows(view.pages)
    statuses = [row[5] for row in rows]
    assert statuses == sorted(statuses, key=["open", "escalated", "addressed", "resolved"].index)
    summary, risky = review.risky_rows(view)
    assert summary.startswith(("No risky", f"{len(risky)} risky"))
    page = view.pages[0]
    if risky:
        found = review.step_risky(view, page.page_id, None, 1)
        assert found is not None and found[0] == risky[0][0]
    detail = review.line_detail(view, page, page.ordered()[0].id, {})
    assert detail is not None and detail.source and detail.kind == "dialogue"
    assert "Lettering:" in detail.about and detail.breaks == ""
    assert review.line_detail(view, page, "nope", {}) is None


def test_retranslate_runs_as_a_job_and_is_logged(settings, manager: JobManager, raws: Path):
    view = run(manager, settings, raws, review="Always pause before closing")
    page = view.pages[0]
    block = page.ordered()[0]
    text = review.retranslate(manager, settings, SERIES, "1", page.page_id, block.id, "ユキ")
    assert isinstance(text, str)
    view = services.load_chapter(settings.config(), SERIES, "1")
    assert view.pages[0].block(block.id).source_text == "ユキ"  # type: ignore[union-attr]
    rows = review.edit_log_rows(view)
    assert rows[-1][2] == "source text" and rows[-1][4] == "ユキ"
    assert manager.jobs()[0].title.startswith("Re-translate")


def test_retranslate_is_refused_while_the_gpu_is_busy(settings, manager: JobManager, raws: Path):
    import threading

    run(manager, settings, raws)
    gate = threading.Event()
    manager.submit("Long run", lambda ctx: gate.wait(5), finish=None, tracked=False)
    with pytest.raises(ValueError, match="GPU is busy"):
        review.retranslate(manager, settings, SERIES, "1", "p001", "b01", "x")
    gate.set()


# ---- the light editor ------------------------------------------------------------------------


def test_delete_a_box_then_draw_it_again(cfg, raws: Path, router):
    """Deleting a box puts the art back; drawing a box round the same bubble reads,
    translates, cleans and typesets it again, in the same place in reading order."""
    from scanlation.graph import run_chapter

    run_chapter(cfg, SERIES, "1", str(raws))
    deps = make_deps(cfg, router)
    try:
        page = deps.ws.load("p001")
        first = page.ordered()[0]
        bubble = first.bubble or first.bbox
        source = first.source_text
        editor.delete_box(deps, "p001", first.id)
        page = deps.ws.load("p001")
        assert page.block(first.id) is None
        assert [b.order for b in page.ordered()] == list(range(len(page.blocks)))
        raw = np.asarray(Image.open(deps.ws.root / page.images["raw"]).convert("RGB"))
        clean = np.asarray(Image.open(deps.ws.root / page.images["clean"]).convert("RGB"))
        region = (slice(first.bbox.y1, first.bbox.y2), slice(first.bbox.x1, first.bbox.x2))
        assert (raw[region] == clean[region]).all()  # the cleaner left this text alone

        added = editor.add_box(deps, "p001", bubble, "dialogue")
        page = deps.ws.load("p001")
        assert added.source_text == source  # read from the page again
        assert added.translation and added.read_log[0] == "person: drew the box"
        assert page.ordered()[0].id == added.id  # first in reading order, as before
        typeset = page.block(added.id)
        assert typeset is not None and typeset.render is not None
        clean = np.asarray(Image.open(deps.ws.root / page.images["clean"]).convert("RGB"))
        assert not (raw[region] == clean[region]).all()  # cleaned again
        log = [e for e in read_log(deps.ws) if e.get("where") == "editor"]
        assert [e["field"] for e in log] == ["box", "box"]
        assert log[0]["new"] == "" and log[1]["old"] == ""
        assert post_editing(deps.ws)["lines_touched"] == 0  # box changes are not edits
    finally:
        deps.close()


def test_a_box_too_small_is_refused(cfg, raws: Path, router):
    from scanlation.graph import run_chapter

    run_chapter(cfg, SERIES, "1", str(raws))
    deps = make_deps(cfg, router)
    try:
        with pytest.raises(ValueError, match="too small"):
            editor.add_box(deps, "p001", BBox(x1=10, y1=10, x2=12, y2=40))
        with pytest.raises(ValueError, match="Unknown kind"):
            editor.add_box(deps, "p001", BBox(x1=10, y1=10, x2=80, y2=80), "shout")
    finally:
        deps.close()


def test_change_kind_and_lettering(cfg, raws: Path, router):
    from scanlation.graph import run_chapter

    run_chapter(cfg, SERIES, "1", str(raws))
    deps = make_deps(cfg, router)
    try:
        block = deps.ws.load("p001").ordered()[0]
        assert editor.set_kind(deps, "p001", block.id, "thought")
        assert not editor.set_kind(deps, "p001", block.id, "thought")
        words = block.translation.split()
        assert len(words) >= 2, "the scripted translation should have two words or more"
        breaks = " ".join(words[:1]) + "\n" + " ".join(words[1:])
        changed = editor.set_lettering(deps, "p001", block.id, 14, breaks)
        assert changed.font_size == 14 and changed.manual_lines == [words[0], " ".join(words[1:])]
        render = deps.ws.load("p001").block(block.id).render  # type: ignore[union-attr]
        assert render is not None and render.size == 14
        assert len(render.lines) == 2
        with pytest.raises(ValueError, match="keep the translation's words"):
            editor.set_lettering(deps, "p001", block.id, None, "Something\nelse entirely")
        with pytest.raises(ValueError, match="between 6"):
            editor.set_lettering(deps, "p001", block.id, 3, "")
        back = editor.set_lettering(deps, "p001", block.id, None, "")
        assert back.font_size is None and back.manual_lines == []
        fields = [e["field"] for e in read_log(deps.ws) if e.get("where") == "editor"]
        assert fields == ["kind", "lettering", "lettering"]
        rows = services.edit_log_rows(deps.ws)
        assert rows[0][2] == "kind" and rows[0][5] == "in the editor"
    finally:
        deps.close()


def test_manual_breaks_stop_once_the_translation_changes():
    cfg = fake_config().typeset
    block = TextBlock(
        id="b01", bbox=BBox(x1=0, y1=0, x2=100, y2=100), translation="Hold on a second"
    )
    block.manual_lines = ["Hold on", "a second"]
    text = typesetter.prepare_text(block.translation, block, cfg)
    assert typesetter.manual_lines(block, text, cfg) == [
        typesetter.prepare_text("Hold on", block, cfg),
        typesetter.prepare_text("a second", block, cfg),
    ]
    block.translation = "Wait a second"
    text = typesetter.prepare_text(block.translation, block, cfg)
    assert typesetter.manual_lines(block, text, cfg) is None
    block.font_size = 30
    assert typesetter.sizes_for(block, 12, 40) == (30, 30)


def test_editor_jobs_from_the_page(settings, manager: JobManager, raws: Path):
    view = run(manager, settings, raws)
    page = view.pages[0]
    block = page.ordered()[-1]
    box = block.bubble or block.bbox
    job = editor.queue_delete_box(manager, settings, SERIES, "1", page.page_id, block.id)
    assert manager.wait(job.id, 120).state == "done" and "art is back" in job.message
    job = editor.queue_add_box(manager, settings, SERIES, "1", page.page_id, box)
    assert manager.wait(job.id, 120).state == "done" and job.message.startswith("Added b")
    added = services.load_chapter(settings.config(), SERIES, "1").pages[0].ordered()[-1]
    message = editor.change_kind(
        manager, settings, SERIES, "1", page.page_id, added.id, "narration"
    )
    assert "now narration" in message
    message = editor.change_lettering(
        manager, settings, SERIES, "1", page.page_id, added.id, 16, ""
    )
    assert message.startswith(f"{added.id}: size 16")
    ws = Workspace(settings.config().work_dir, SERIES, "1")
    assert (ws.root / "jobs.jsonl").exists()
