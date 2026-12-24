"""The Gradio app (phase 6): access from other devices, the reader, the smaller tabs, and
the app itself built and served on this computer. No GPU; one test starts a real server on
127.0.0.1 to check that the login guards the pages."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
from PIL import Image

from scanlation.gui import services
from scanlation.web import access, library, panels, reader, runs
from scanlation.web.jobs import JobManager

from .conftest import SERIES


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> runs.AppSettings:
    monkeypatch.chdir(tmp_path)
    return runs.AppSettings(config_path="", fake=True)


@pytest.fixture
def manager():
    jobs = JobManager()
    yield jobs
    jobs.close()


@pytest.fixture
def chapter(settings, manager: JobManager, raws: Path) -> services.ChapterView:
    job = runs.start_run(manager, settings, SERIES, "1", source=str(raws))
    manager.wait(job.id, 120)
    return services.load_chapter(settings.config(), SERIES, "1")


# ---- access from the laptop --------------------------------------------------------------


def test_logins_are_stored_as_hashes(tmp_path: Path):
    store = tmp_path / "logins.json"
    access.add_login("syafiq", "a long password", store)
    text = store.read_text(encoding="utf-8")
    assert "a long password" not in text and "syafiq" in text
    assert access.check_login("syafiq", "a long password", store)
    assert not access.check_login("syafiq", "a wrong password", store)
    assert not access.check_login("nobody", "a long password", store)
    with pytest.raises(ValueError, match="at least 8"):
        access.add_login("rater", "short", store)
    access.add_login("syafiq", "another password", store)  # a new password replaces the old
    assert not access.check_login("syafiq", "a long password", store)
    assert access.remove_login("syafiq", store) and not access.load_logins(store)
    assert not access.remove_login("syafiq", store)


def test_the_network_needs_a_login_and_never_a_public_link(tmp_path: Path):
    store = tmp_path / "logins.json"
    local = access.launch_options(False, path=store)
    assert local == {"server_name": "127.0.0.1", "share": False}
    with pytest.raises(access.AccessError, match="--add-login"):
        access.launch_options(True, path=store)
    access.add_login("rater1", "rater password", store)
    lan = access.launch_options(True, port=7870, path=store)
    assert lan["server_name"] == "0.0.0.0" and lan["share"] is False
    assert lan["server_port"] == 7870
    assert lan["auth"]("rater1", "rater password") and not lan["auth"]("rater1", "nope")


def test_cli_refuses_lan_without_a_login(tmp_path: Path, monkeypatch, capsys):
    from scanlation.cli import main

    monkeypatch.setattr(access, "LOGINS_PATH", tmp_path / "none.json")
    assert main(["ui", "--lan"]) == 1
    assert "needs a login" in capsys.readouterr().out


def test_the_server_guards_pages_behind_the_login(chapter, manager, tmp_path: Path):
    """A real server on 127.0.0.1 with the login on: the page files and the app's API
    answer only after logging in."""
    import httpx

    from scanlation.ui import build_app

    store = tmp_path / "logins.json"
    access.add_login("syafiq", "a long password", store)
    options = access.launch_options(True, path=store)
    options["server_name"] = "127.0.0.1"  # the test stays on this computer
    app = build_app(manager=manager)
    page = services.image_path(chapter.ws, chapter.pages[0], "typeset")
    assert page is not None
    work = str(Path(chapter.cfg.work_dir).resolve())
    _, url, _ = app.launch(prevent_thread_lock=True, allowed_paths=[work], **options)
    try:
        file_url = url.rstrip("/") + reader.file_url(str(page))
        with httpx.Client() as client:
            assert client.get(file_url).status_code in (401, 403)
            bad = client.post(
                url.rstrip("/") + "/login", data={"username": "syafiq", "password": "x"}
            )
            assert bad.status_code >= 400
            good = client.post(
                url.rstrip("/") + "/login",
                data={"username": "syafiq", "password": "a long password"},
            )
            assert good.status_code == 200
            served = client.get(file_url)
            assert served.status_code == 200 and served.content[:4] == b"\x89PNG"
    finally:
        app.close()


# ---- the reader ---------------------------------------------------------------------------


def test_spreads_keep_the_cover_alone():
    assert reader.spread_of(0, 7) == [0]
    assert reader.spread_of(1, 7) == reader.spread_of(2, 7) == [1, 2]
    assert reader.spread_of(6, 7) == [5, 6]
    assert reader.spread_of(6, 6) == [5]
    assert reader.shown_indices(3, 7, "Vertical scroll") == list(range(7))


def test_turning_pages_in_each_direction():
    one, spread = reader.LAYOUTS[0], reader.LAYOUTS[1]
    assert reader.turn(0, 5, one, True) == 1 and reader.turn(0, 5, one, False) == 0
    assert reader.turn(4, 5, one, True) == 4
    assert reader.turn(0, 7, spread, True) == 1 and reader.turn(1, 7, spread, True) == 3
    assert reader.turn(3, 7, spread, False) == 2  # back to the 1-2 spread
    # ← is the next page in a right-to-left book, → in a left-to-right one
    assert reader.key_turn(2, 5, one, "ArrowLeft", rtl=True) == 3
    assert reader.key_turn(2, 5, one, "ArrowRight", rtl=True) == 1
    assert reader.key_turn(2, 5, one, "ArrowRight", rtl=False) == 3


def test_reader_page_html(chapter: services.ChapterView):
    pages = reader.reader_pages(chapter)
    assert [p.page_id for p in pages] == ["p001", "p002"]
    assert "typeset" in pages[0].shown and "raw" in pages[0].raw
    assert reader.right_to_left(chapter)  # manga
    assert reader.default_layout(chapter) == "One page"
    html = reader.reader_html(pages, [0, 1], "Two-page spread", rtl=True)
    assert html.index("data-page='1'") < html.index("data-page='0'")  # the right page first
    assert html.count("class='raw'") == 2  # shown while R is held
    assert reader.reader_html([], [], "One page", True).startswith("<div class='reader-empty'")
    url = reader.file_url(pages[0].shown)
    assert url.startswith("/gradio_api/file=") and "?v=" in url and " " not in url
    assert reader.position_text(1, 2, "Two-page spread") == "Page 2 of 2"
    assert reader.thumbnails(pages)[1][1] == "2"


def test_tall_strips_read_by_scrolling(chapter: services.ChapterView):
    for page in chapter.pages:
        page.width, page.height = 800, 4000
    assert reader.default_layout(chapter) == "Vertical scroll"
    chapter.pages[0].mode = "manhwa"
    chapter.pages[0].height = 1000
    assert reader.default_layout(chapter) == "Vertical scroll"


# ---- the smaller tabs ----------------------------------------------------------------------


def test_series_memory_tab_and_glossary_csv(chapter, settings, tmp_path: Path):
    cfg = settings.config()
    headline, glossary, characters, summaries = panels.memory_tables(cfg, SERIES)
    assert "term(s)" in headline and summaries and summaries[0][0] == "1"
    assert panels.memory_tables(cfg, "")[0] == "Pick a series."
    assert "Locked" in panels.lock(cfg, SERIES, "星ノ宮学園", "Hoshinomiya Academy")
    assert "Enter both" in panels.lock(cfg, SERIES, "", "x")
    message, path = panels.export_glossary(cfg, SERIES, str(tmp_path))
    assert message.startswith("Exported") and path and Path(path).exists()
    seed = tmp_path / "seed.csv"
    with seed.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows([["term", "translation", "type"], ["ルド", "Rudo", "name"]])
    assert "1 locked" in panels.import_glossary(cfg, "New Series", str(seed))
    assert panels.memory_tables(cfg, "New Series")[1][0][:2] == ["ルド", "Rudo"]
    assert panels.import_glossary(cfg, SERIES, None) == "Choose a CSV file first."


def test_evaluation_tab(chapter, tmp_path: Path):
    headline, stats, rows, notes = panels.report_tables(chapter)
    assert headline.startswith(f"{SERIES}, chapter 1, closed")
    assert dict(stats)["Pages"] == "2" and rows
    message, path = panels.export_lines(chapter, str(tmp_path))
    assert message.startswith("Exported") and Path(path or "").exists()
    hyp, ref = tmp_path / "hyp.txt", tmp_path / "ref.txt"
    hyp.write_text("Hello there.\nGood night.\n", encoding="utf-8")
    ref.write_text("Hello there.\nGood evening.\n", encoding="utf-8")
    assert panels.score(str(hyp), str(ref)).startswith("chrF++ ")
    assert panels.score(None, str(ref)) == "Choose both files first."
    assert panels.ab_text(str(tmp_path / "none.csv")).startswith("Could not read")


def test_mode_suggestion_from_page_shapes(tmp_path: Path):
    folder = tmp_path / "strips"
    folder.mkdir()
    for n in range(4):
        Image.new("RGB", (400, 3000), "white").save(folder / f"{n:02d}.png")
    profiles = services.mode_profiles("")
    text = panels.mode_suggestion(str(folder), "manga", profiles)
    assert "Manhwa" in text and "tall strips" in text
    assert panels.mode_suggestion(str(folder), "manhwa", profiles) == ""
    assert panels.mode_suggestion("", "manga", profiles) == ""
    assert any("Manga" in label for label, _ in panels.mode_choices(profiles))


def test_setup_tab(settings):
    rows = panels.config_table(settings.config(), "", True)
    assert rows and rows[0][0] == "Config file"
    text, checks = panels.check_rows(settings.config())
    assert checks and text


# ---- the app ------------------------------------------------------------------------------


def test_the_app_builds_with_every_tab(settings, manager):
    from scanlation.ui import TAB_IDS, build_app

    app = build_app(manager=manager, settings=settings)
    assert app.manager is manager and app.settings is settings  # type: ignore[attr-defined]
    labels = {getattr(block, "label", None) for block in app.blocks.values()}
    for label in ("Library", "Run", "Review", "Reader", "Series memory", "Evaluation"):
        assert label in labels
    assert len(TAB_IDS) == 8


def test_memory_and_evaluation_tabs_load_when_opened_d47(settings, manager):
    """D47 (4 Dec, by eye on the 3080): the Series memory tab stayed empty for the series
    picked when the app opened, since only a change of the picker filled it."""
    import gradio as gr

    from scanlation.ui import build_app

    app = build_app(manager=manager, settings=settings)
    tabs = {b.label: b for b in app.blocks.values() if isinstance(b, gr.Tab)}
    selected = {
        target[0] for fn in app.fns.values() for target in fn.targets if target[1] == "select"
    }
    for label in ("Series memory", "Evaluation"):
        assert tabs[label]._id in selected, label
    # and opening the app lists the chapters of the series it starts on
    chapter = next(b for b in app.blocks.values() if getattr(b, "label", None) == "Chapter")
    loaded = [fn for fn in app.fns.values() if any(t[1] == "load" for t in fn.targets)]
    assert any(chapter._id in [o._id for o in fn.outputs] for fn in loaded)


def test_library_export_marks_the_chapter(chapter, settings, manager):
    cfg = settings.config()
    assert library.chapter_card(cfg, SERIES, "1", manager).status == "done"
    library.export_cbz(cfg, SERIES, "1")
    assert library.chapter_card(cfg, SERIES, "1", manager).status_text == "Exported"


# ---- Task 4: decoupled Run target, unified input & cross-restart Continue ----------------


def test_gradio_run_tab_decoupled_from_existing_demo_series(chapter, settings, manager):
    from scanlation.ui import build_app

    app = build_app(manager=manager, settings=settings)
    blocks = list(app.blocks.values())
    top_series = next(b for b in blocks if getattr(b, "label", None) == "Series")
    run_series = next(b for b in blocks if "Target series" in (getattr(b, "label", None) or ""))
    run_chapter = next(b for b in blocks if getattr(b, "label", None) == "Target chapter")
    assert getattr(top_series, "value", "missing") is None
    assert getattr(run_series, "value", None) == ""
    assert getattr(run_chapter, "value", None) == "1"


def test_preview_input_auto_fills_without_clobbering_manual_series(tmp_path: Path, settings):
    s1 = tmp_path / "AlphaManga"
    s2 = tmp_path / "BetaManga"
    for d in (s1 / "1", s2 / "1"):
        d.mkdir(parents=True)
        Image.new("RGB", (200, 300), "white").save(d / "001.png")
    profiles = services.mode_profiles("")

    # Blank series -> auto-filled with AlphaManga
    prev1, next_s1, auto1 = runs.preview_input(
        settings.config(),
        str(s1),
        None,
        current_series="",
        auto_series="",
        mode="manga",
        profiles=profiles,
    )
    assert next_s1 == "AlphaManga" and auto1 == "AlphaManga" and prev1.is_multi is False

    # Previously auto-filled -> switching folder updates to BetaManga
    _, next_s2, auto2 = runs.preview_input(
        settings.config(),
        str(s2),
        None,
        current_series=next_s1,
        auto_series=auto1,
        mode="manga",
        profiles=profiles,
    )
    assert next_s2 == "BetaManga" and auto2 == "BetaManga"

    # Manually typed name -> switching folder preserves user's name
    _, next_s3, auto3 = runs.preview_input(
        settings.config(),
        str(s1),
        None,
        current_series="My Custom Name",
        auto_series=auto2,
        mode="manga",
        profiles=profiles,
    )
    assert next_s3 == "My Custom Name" and auto3 == ""


def test_dispatch_run_handles_single_new_series_and_multi_chapter_folder(
    chapter, settings, manager, tmp_path: Path, raws: Path
):
    # Existing Demo/Test series in work/ does not block starting a new series
    job1 = runs.dispatch_run(manager, settings, "Brand New Series", "1", source=str(raws))
    assert manager.wait(job1.id, 60)
    assert manager.get(job1.id).state == "done"

    # Whole series folder queues all chapters automatically
    folder = tmp_path / "BatchSeries"
    for ch in ("1", "2"):
        p = folder / ch / "001.png"
        p.parent.mkdir(parents=True)
        Image.new("RGB", (200, 300), "white").save(p)
    job2 = runs.dispatch_run(
        manager, settings, "BatchSeries", "1", source=str(folder), sfx=True, rerun=False
    )
    assert job2.kind == "queue"
    assert manager.wait(job2.id, 60)
    assert manager.get(job2.id).state == "done"


def test_can_continue_target_detects_stopped_chapter_on_disk(
    settings, manager, raws: Path, monkeypatch
):
    from scanlation.agents import cleaner

    monkeypatch.setattr(cleaner, "run", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    job = runs.start_run(manager, settings, "Resume Series", "1", source=str(raws))
    manager.wait(job.id, 60)
    assert runs.can_continue_target(settings, "Resume Series", "1") is True
    assert runs.can_continue_target(settings, "Never Ran", "1") is False


def test_preview_input_multi_chapter_and_uploads(tmp_path: Path, settings):
    import zipfile

    folder = tmp_path / "MultiManga"
    for ch in ("1", "2"):
        p = folder / ch / "001.png"
        p.parent.mkdir(parents=True)
        Image.new("RGB", (200, 300), "white").save(p)
    profiles = services.mode_profiles("")

    prev, next_s, auto_s = runs.preview_input(
        settings.config(),
        str(folder),
        None,
        current_series="",
        auto_series="",
        mode="manga",
        profiles=profiles,
    )
    assert prev.kind == "series_folder" and prev.is_multi is True
    assert len(prev.rows) == 2 and all(len(row) == 4 for row in prev.rows)
    assert next_s == "MultiManga" and auto_s == "MultiManga"

    cbz = tmp_path / "Gamma c003.cbz"
    img_path = tmp_path / "page1.png"
    Image.new("RGB", (200, 300), "white").save(img_path)
    with zipfile.ZipFile(cbz, "w") as zf:
        zf.write(img_path, "001.png")
    prev_cbz, next_cbz, auto_cbz = runs.preview_input(
        settings.config(),
        "",
        [str(cbz)],
        current_series="",
        auto_series="",
        mode="manga",
        profiles=profiles,
    )
    assert prev_cbz.kind == "single_archive" and prev_cbz.is_multi is False
    assert next_cbz == "Gamma" and auto_cbz == "Gamma"

    prev_mix, next_mix, auto_mix = runs.preview_input(
        settings.config(),
        "",
        [str(cbz), str(img_path)],
        current_series="KeepMe",
        auto_series="",
        mode="manga",
        profiles=profiles,
    )
    assert prev_mix.kind == "empty" and "not both" in prev_mix.summary
    assert next_mix == "KeepMe" and auto_mix == ""


def test_gradio_cross_restart_continue_and_library_buttons(
    settings, manager, raws: Path, monkeypatch
):
    from scanlation.agents import cleaner
    from scanlation.ui import build_app

    monkeypatch.setattr(cleaner, "run", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    stopped = runs.start_run(manager, settings, "Restart Series", "1", source=str(raws))
    manager.wait(stopped.id, 60)

    # Fresh JobManager simulates an app restart with no in-memory job history.
    fresh = JobManager()
    try:
        app = build_app(manager=fresh, settings=settings)
        labels = {getattr(b, "label", None) for b in app.blocks.values()}
        button_values = {
            v for b in app.blocks.values() if isinstance((v := getattr(b, "value", None)), str)
        }
        assert "Continue" in button_values
        assert "Export image folder" in button_values
        assert "+ New series" in button_values
        assert "Queue a folder of chapters" not in labels

        # Verify show_library refreshes run_existing and keeps series=None when opening.
        loaded = [fn for fn in app.fns.values() if any(t[1] == "load" for t in fn.targets)]
        show_lib_fn = next(fn for fn in loaded if len(fn.outputs) == 6)
        assert show_lib_fn.fn is not None
        out = show_lib_fn.fn(None, None)
        assert len(out) == len(show_lib_fn.outputs)
        assert out[3]["value"] is None
        assert "Restart Series" in out[5]["choices"]

        # Verify Library Continue enables Run's Continue button for the stopped chapter.
        continue_ids = {
            b._id for b in app.blocks.values() if getattr(b, "value", None) == "Continue"
        }
        assert len(continue_ids) == 2
        cont_fn = next(
            fn
            for fn in app.fns.values()
            if any(t[0] in continue_ids and t[1] == "click" for t in fn.targets)
            and len(fn.outputs) == 8
        )
        assert cont_fn.fn is not None
        cont_out = cont_fn.fn("Restart Series", "1")
        assert len(cont_out) == 8
        assert cont_out[0] == "Restart Series"
        assert cont_out[1]["value"] == "1" and cont_out[1]["interactive"] is True
        assert cont_out[3] == ""
        assert cont_out[5]["interactive"] is True

        # Verify timer poll keeps Continue enabled with empty JobManager (cross-restart).
        tick_fns = [fn for fn in app.fns.values() if any(t[1] == "tick" for t in fn.targets)]
        poll_fn = next(fn for fn in tick_fns if len(fn.outputs) == 8)
        assert poll_fn.fn is not None
        poll_out = poll_fn.fn(None, "", "Restart Series", "1")
        assert len(poll_out) == 8
        assert poll_out[6]["interactive"] is True
    finally:
        fresh.close()


def test_target_can_continue_cache_not_poisoned_on_exception(
    settings, manager, raws: Path, monkeypatch
):
    from scanlation.agents import cleaner
    from scanlation.ui import build_app

    monkeypatch.setattr(cleaner, "run", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    j1 = runs.start_run(manager, settings, "Good Stopped", "1", source=str(raws))
    manager.wait(j1.id, 60)
    j2 = runs.start_run(manager, settings, "Flaky Stopped", "1", source=str(raws))
    manager.wait(j2.id, 60)

    fresh = JobManager()
    try:
        app = build_app(manager=fresh, settings=settings)
        poll_fn = next(
            fn
            for fn in app.fns.values()
            if any(t[1] == "tick" for t in fn.targets) and len(fn.outputs) == 8
        )
        assert poll_fn.fn is not None

        # First target populates cache with True.
        out_good = poll_fn.fn(None, "", "Good Stopped", "1")
        assert out_good[6]["interactive"] is True

        # Second target raises: must return False (not stale True) and not poison cache.
        orig = runs.can_continue_target
        calls = {"flaky": 0}

        def flaky(app_settings, series, chapter):
            if series == "Flaky Stopped":
                calls["flaky"] += 1
                if calls["flaky"] == 1:
                    raise RuntimeError("transient sqlite error")
            return orig(app_settings, series, chapter)

        monkeypatch.setattr(runs, "can_continue_target", flaky)
        out_err = poll_fn.fn(None, "", "Flaky Stopped", "1")
        assert out_err[6]["interactive"] is False
        assert calls["flaky"] == 1

        # Next poll must retry (not return a poisoned cached value) and succeed.
        out_retry = poll_fn.fn(None, "", "Flaky Stopped", "1")
        assert out_retry[6]["interactive"] is True
        assert calls["flaky"] == 2
    finally:
        fresh.close()


def test_update_input_preview_and_run_form_chapter_autofill_and_series_folder_advice(
    settings, manager, tmp_path: Path
):
    from scanlation.ui import build_app

    tall_series = tmp_path / "TallWebtoon"
    for ch in ("1", "2"):
        d = tall_series / ch
        d.mkdir(parents=True)
        for i in range(4):
            Image.new("RGB", (400, 3000), "white").save(d / f"{i:02d}.png")

    single_ch = tmp_path / "MyManga" / "Ch.02"
    single_ch.mkdir(parents=True)
    Image.new("RGB", (200, 300), "white").save(single_ch / "001.png")

    app = build_app(manager=manager, settings=settings)
    preview_fn = next(
        fn for fn in app.fns.values() if len(fn.inputs) == 9 and len(fn.outputs) == 12
    )
    run_form_fn = next(
        fn for fn in app.fns.values() if len(fn.inputs) == 8 and len(fn.outputs) == 5
    )
    assert preview_fn.fn is not None and run_form_fn.fn is not None

    # Series folder with tall strips: sets run_chapter to non-interactive "(from folder)"
    # and keeps tall-strip Manhwa advice across both update_input_preview and run_form.
    p_out = preview_fn.fn(str(tall_series), None, "", "", "1", "1", "manga", "", "full")
    assert len(p_out) == 12
    assert p_out[0] == "TallWebtoon"
    assert p_out[2]["value"] == "(from folder)" and p_out[2]["interactive"] is False
    assert "Manhwa" in p_out[10] and "tall strips" in p_out[10]

    rf_out = run_form_fn.fn(
        "TallWebtoon", "(from folder)", str(tall_series), None, "manga", "", "full", None
    )
    assert len(rf_out) == 5
    assert "Manhwa" in rf_out[2] and "tall strips" in rf_out[2]

    # Single chapter folder after series_folder: re-enables and auto-fills "2".
    s_out = preview_fn.fn(str(single_ch), None, "", "", "(from folder)", "1", "manga", "", "full")
    assert s_out[2]["value"] == "2" and s_out[2]["interactive"] is True
    assert s_out[3] == "2"

    # Manually typed chapter ("7") is NOT clobbered when switching single chapter folders.
    m_out = preview_fn.fn(str(single_ch), None, "MyManga", "MyManga", "7", "2", "manga", "", "full")
    assert "value" not in m_out[2] and m_out[2]["interactive"] is True
    assert m_out[3] == ""

    # Clearing input when chapter was "(from folder)" restores "1" and interactive=True.
    c_out = preview_fn.fn("", None, "", "", "(from folder)", "1", "manga", "", "full")
    assert c_out[2]["value"] == "1" and c_out[2]["interactive"] is True
    assert c_out[3] == "1"


def test_dispatch_run_single_chapter_series_folder_uses_queue_folder(
    settings, manager, tmp_path: Path
):
    folder = tmp_path / "OneChapterSeries"
    ch_dir = folder / "1"
    ch_dir.mkdir(parents=True)
    Image.new("RGB", (200, 300), "white").save(ch_dir / "001.png")

    job = runs.dispatch_run(
        manager, settings, "OneChapterSeries", "(from folder)", source=str(folder)
    )
    assert job.kind == "queue"
    assert manager.wait(job.id, 60)
    assert manager.get(job.id).state == "done"


def test_gradio_mode_choices_mark_planned_and_lang_pair_selector(settings, tmp_path: Path):
    from scanlation.memory import SeriesMemory
    from scanlation.workspace import Workspace

    profiles = services.mode_profiles("")
    choices = dict((name, label) for label, name in panels.mode_choices(profiles))
    assert "(planned)" not in choices["manga"]
    assert "(planned)" in choices["comic"]
    assert "(planned)" in choices["general"]

    cfg = settings.config()
    # Manga is single-direction -> hidden
    assert panels.lang_pair_state(cfg, profiles, "manga") == ([], "", False, True)
    # Comic supports both en -> ms and ms -> en -> visible and editable for a new series
    pairs, val, vis, inter = panels.lang_pair_state(cfg, profiles, "comic", "NewComic")
    assert pairs == ["en -> ms", "ms -> en"]
    assert val == "en -> ms" and vis is True and inter is True
    assert panels.parse_lang_pair("ms -> en") == ("ms", "en")
    assert panels.parse_lang_pair("") == (None, None)

    # Bound series locks the dropdown to its stored language pair
    ws = Workspace(cfg.work_dir, "MalayComic", "1")
    mem = SeriesMemory(ws.memory_db)
    try:
        mem.ensure_series("MalayComic", "ms", "en", mode="comic")
    finally:
        mem.close()
    _, locked_val, locked_vis, locked_inter = panels.lang_pair_state(
        cfg, profiles, "comic", "MalayComic", "en -> ms"
    )
    assert locked_val == "ms -> en" and locked_vis is True and locked_inter is False

    # AppSettings.config forwards source_lang / target_lang
    resolved = settings.config(mode="comic", source_lang="ms", target_lang="en", for_run=False)
    assert resolved.pipeline.source_lang == "ms" and resolved.pipeline.target_lang == "en"
