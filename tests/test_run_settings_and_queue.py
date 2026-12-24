from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from scanlation.chapters import ChapterSource
from scanlation.config import fake_config, resolve_models
from scanlation.gui import services
from scanlation.memory import SeriesMemory
from scanlation.run_options import RunOptions
from scanlation.web import runs
from scanlation.web.jobs import JobManager
from scanlation.workspace import Workspace


def test_save_run_settings_preserves_advanced_options_and_sfx(tmp_path: Path):
    cfg = fake_config(str(tmp_path / "work"))
    ws = Workspace(cfg.work_dir, "Opts Series", "1")
    ws.root.mkdir(parents=True)
    opts = RunOptions(temperature=0.35, thinking=False, max_qc_rounds=3, context_length=16384)
    services.save_run_settings(
        ws, "full", "Never pause", translator="", mode="manga", sfx="subtitle", options=opts
    )
    saved = ws.load_run_settings()
    assert saved["temperature"] == "0.35"
    assert saved["thinking"] == "off"
    assert saved["max_qc_rounds"] == "3"
    assert saved["context_length"] == "16384"
    assert saved["sfx"] == "subtitle"
    assert saved["review"] == "Never pause"

    restored = services.with_saved_options(cfg, "Opts Series", "1")
    assert restored.pipeline.temperature == 0.35
    assert restored.pipeline.thinking is False
    assert restored.pipeline.max_qc_rounds == 3
    assert restored.pipeline.context_length == 16384
    assert restored.sfx.mode == "subtitle"

    # Calling without options clears stale CLI/advanced options as before
    services.save_run_settings(ws, "full", "Never pause")
    saved2 = ws.load_run_settings()
    assert "temperature" not in saved2 and "sfx" not in saved2


def test_resolve_config_forwards_language_pair_and_options(tmp_path: Path):
    cfg = services.resolve_config(
        "",
        True,
        mode="comic",
        source_lang="ms",
        target_lang="en",
        options=RunOptions(temperature=0.25, sfx="subtitle"),
        for_run=False,
    )
    assert (cfg.pipeline.source_lang, cfg.pipeline.target_lang) == ("ms", "en")
    assert cfg.pipeline.temperature == 0.25
    assert cfg.sfx.mode == "subtitle"


def test_chapter_config_restores_saved_settings_and_scripted_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    ws = Workspace("work", "Saved Series", "1")
    ws.root.mkdir(parents=True)
    opts = RunOptions(temperature=0.45, thinking=False, max_qc_rounds=4, context_length=16384)
    services.save_run_settings(
        ws,
        "no_proofreader",
        "Never pause",
        mode="manga",
        sfx="subtitle",
        options=opts,
    )
    ws.save_run_settings(models=runs.SCRIPTED)

    cfg = services.chapter_config("", False, "Saved Series", "1")
    assert cfg.pipeline.use_proofreader is False
    assert cfg.pipeline.human_review == "never"
    assert cfg.pipeline.temperature == 0.45
    assert cfg.pipeline.thinking is False
    assert cfg.pipeline.max_qc_rounds == 4
    assert cfg.pipeline.context_length == 16384
    assert cfg.sfx.mode == "subtitle"
    assert resolve_models(cfg).model_for("translator").provider == "fake"

    # web/runs.py:chapter_config delegates to services.chapter_config
    called: list[tuple[str, bool, str, str]] = []
    real_chapter_config = services.chapter_config

    def spy(config_path: str, fake: bool, series: str, chapter: str):
        called.append((config_path, fake, series, chapter))
        return real_chapter_config(config_path, fake, series, chapter)

    monkeypatch.setattr(services, "chapter_config", spy)
    delegated = runs.chapter_config(runs.AppSettings("", fake=False), "Saved Series", "1")
    assert called == [("", False, "Saved Series", "1")]
    assert delegated.sfx.mode == "subtitle"
    assert delegated.pipeline.temperature == 0.45


def test_character_edit_rename_and_delete_services(tmp_path: Path):
    cfg = fake_config(str(tmp_path / "work"))
    with pytest.raises(ValueError, match="no memory"):
        services.edit_character(cfg, "Missing Series", "Rudo", notes="test")
    with pytest.raises(ValueError, match="no memory"):
        services.delete_character(cfg, "Missing Series", "Rudo")

    db = services.memory_db(cfg, "Cast Series")
    mem = SeriesMemory(db)
    mem.ensure_series("Cast Series", "ja", "en", "manga")
    mem.upsert_character("Rudo", "ルド", "rough", "main")
    mem.close()

    msg = services.edit_character(
        cfg, "Cast Series", "Rudo", new_name="Rudo Surebrec", speech_style="blunt"
    )
    assert "changed" in msg.lower()
    loaded = services.load_memory(cfg, "Cast Series")
    assert [c.name for c in loaded.characters] == ["Rudo Surebrec"]
    assert loaded.characters[0].speech_style == "blunt"

    assert services.delete_character(cfg, "Cast Series", "Rudo Surebrec") is True
    assert services.delete_character(cfg, "Cast Series", "Nobody") is False
    assert services.load_memory(cfg, "Cast Series").characters == []


def test_queue_folder_supports_rerun_and_sfx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    series_dir = tmp_path / "QSeries"
    for ch in ("1", "2"):
        p = series_dir / ch / "001.png"
        p.parent.mkdir(parents=True)
        Image.new("RGB", (200, 300), "white").save(p)
    settings = runs.AppSettings("", fake=True)
    mgr = JobManager()
    try:
        j1 = runs.queue_folder(mgr, settings, "QSeries", str(series_dir), sfx=True)
        assert mgr.wait(j1.id, 60)
        ws1 = Workspace(settings.config().work_dir, "QSeries", "1")
        assert ws1.load_run_settings().get("sfx") == "subtitle"

        # Without rerun, both chapters are kept; with rerun=True, both run again
        j2 = runs.queue_folder(mgr, settings, "QSeries", str(series_dir), rerun=False)
        assert mgr.wait(j2.id, 60)
        done2 = mgr.get(j2.id)
        assert done2 is not None and "kept" in done2.message

        j3 = runs.queue_folder(mgr, settings, "QSeries", str(series_dir), rerun=True, sfx=False)
        assert mgr.wait(j3.id, 60)
        done3 = mgr.get(j3.id)
        assert done3 is not None and "closed" in done3.message
        assert "sfx" not in ws1.load_run_settings()
    finally:
        mgr.close()


def test_queue_folder_accepts_explicit_chapters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    ch_dir = tmp_path / "Custom" / "3"
    ch_dir.mkdir(parents=True)
    Image.new("RGB", (200, 300), "white").save(ch_dir / "001.png")
    settings = runs.AppSettings("", fake=True)
    mgr = JobManager()
    try:
        chapters = [ChapterSource(path=ch_dir, chapter="3")]
        job = runs.queue_folder(mgr, settings, "Custom", "", chapters=chapters)
        assert mgr.wait(job.id, 60)
        done = mgr.get(job.id)
        assert done is not None and "1 closed" in done.message
    finally:
        mgr.close()
