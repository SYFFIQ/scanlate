from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from scanlation.cbz import export_folder
from scanlation.config import fake_config
from scanlation.graph import run_chapter
from scanlation.gui import services
from scanlation.web import library
from scanlation.workspace import Workspace


def test_closed_chapter_card_skips_checkpoints_and_scripts(
    tmp_path: Path, raws: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = fake_config(str(tmp_path / "work"))
    run_chapter(cfg, "Fast Series", "1", str(raws))

    def forbid(*args, **kwargs):
        raise AssertionError("Must not be called on a closed chapter")

    monkeypatch.setattr(services, "pending_stage", forbid)
    monkeypatch.setattr(services, "load_pages", forbid)

    card = library.chapter_card(cfg, "Fast Series", "1", None)
    assert card.status == "done"
    assert card.pages == 2
    assert card.cover.endswith("p001.png") and Path(card.cover).exists()


def test_closed_chapter_fallbacks_when_report_pages_or_p001_missing(
    tmp_path: Path, raws: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = fake_config(str(tmp_path / "work"))
    run_chapter(cfg, "Fallback Series", "1", str(raws))
    ws = Workspace(cfg.work_dir, "Fallback Series", "1")
    report = json.loads(ws.report_path.read_text("utf-8"))
    report.pop("pages", None)
    ws.report_path.write_text(json.dumps(report), "utf-8")
    (ws.root / "typeset" / "p001.png").unlink()

    monkeypatch.setattr(
        services, "load_pages", lambda *a, **k: (_ for _ in ()).throw(AssertionError())
    )
    monkeypatch.setattr(
        services, "pending_stage", lambda *a, **k: (_ for _ in ()).throw(AssertionError())
    )

    card = library.chapter_card(cfg, "Fallback Series", "1", None)
    assert card.status == "done"
    assert card.pages == 2  # counted via scripts/*.json filenames without JSON parsing
    assert card.cover.endswith("p002.png")  # next sorted PNG in typeset/


def test_active_override_skips_checkpoints_and_stale_export_reverts_to_done(
    tmp_path: Path, raws: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = fake_config(str(tmp_path / "work"))
    run_chapter(cfg, "Active Series", "1", str(raws))
    ws = Workspace(cfg.work_dir, "Active Series", "1")
    export_folder(cfg, "Active Series", "1")
    assert library.chapter_card(cfg, "Active Series", "1", None).status == "exported"

    # Simulate rerun writing a newer chapter_report.json -> old export is stale
    future = time.time() + 5
    os.utime(ws.report_path, (future, future))
    assert library.chapter_card(cfg, "Active Series", "1", None).status == "done"

    # Active override (used by Tkinter JobRunner) marks running without touching checkpoints.sqlite
    ws.report_path.unlink()
    monkeypatch.setattr(
        services, "pending_stage", lambda *a, **k: (_ for _ in ()).throw(AssertionError())
    )
    card = library.chapter_card(
        cfg, "Active Series", "1", None, active_override={("Active Series", "1"): "running"}
    )
    assert card.status == "running"


def test_export_folder_msg_formats_success_and_error(tmp_path: Path, raws: Path):
    cfg = fake_config(str(tmp_path / "work"))
    run_chapter(cfg, "Msg Series", "1", str(raws))
    msg = library.export_folder_msg(cfg, "Msg Series", "1")
    assert msg.startswith("Written:") and "3 pages" in msg  # 2 pages + credits
    assert library.chapter_card(cfg, "Msg Series", "1", None).status == "exported"

    ws = Workspace(cfg.work_dir, "Msg Series", "1")
    ws.report_path.unlink()
    draft_out = tmp_path / "draft_out"
    draft_msg = library.export_folder_msg(
        cfg, "Msg Series", "1", draft=True, out_dir=str(draft_out)
    )
    assert draft_msg.startswith("Draft written:") and "3 pages" in draft_msg
    assert str(draft_out) in draft_msg

    err = library.export_folder_msg(cfg, "Missing Series", "99")
    assert err.startswith("Not exported:")


def test_library_threads_active_override_and_skips_scripts(
    tmp_path: Path, raws: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = fake_config(str(tmp_path / "work"))
    run_chapter(cfg, "Queue Series", "1", str(raws))
    ws = Workspace(cfg.work_dir, "Queue Series", "1")
    ws.report_path.unlink()

    monkeypatch.setattr(
        services, "load_pages", lambda *a, **k: (_ for _ in ()).throw(AssertionError())
    )
    monkeypatch.setattr(
        services, "pending_stage", lambda *a, **k: (_ for _ in ()).throw(AssertionError())
    )

    shelves = library.library(cfg, None, active_override={("Queue Series", "1"): "queued"})
    [card] = shelves["Queue Series"]
    assert card.status == "queued"
    assert card.pages == 2
    assert card.cover.endswith("p001.png")
