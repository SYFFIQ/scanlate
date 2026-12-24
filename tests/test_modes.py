"""Phase 1, the mode layer: profiles and their registry, the config layers (pipeline.yaml ->
mode -> series settings -> run choices), series bound to a mode, planned modes refused, the
mode in the page script and run settings, and `scanlate resume` using the run's preset
(D12). No GPU, no models."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from scanlation.agents.page_reader import is_rtl
from scanlation.cli import main
from scanlation.config import Config, VisionConfig, fake_config, load_config
from scanlation.deps import build_deps
from scanlation.graph import RunResult, run_chapter
from scanlation.memory import SeriesMemory, SeriesModeError
from scanlation.modes import (
    RETIRED_STYLE_GUIDES,
    ModeError,
    apply_mode,
    get_mode,
    load_modes,
    resolve_run_config,
)
from scanlation.workspace import Workspace

from .conftest import SERIES

REPO = Path(__file__).resolve().parent.parent
MODES = REPO / "config" / "modes"


# ---- profiles and the registry ---------------------------------------------------------------


def test_registry_lists_ready_modes_first_and_the_rest_planned():
    profiles = load_modes(MODES)
    assert list(profiles)[:2] == ["manga", "manhwa"]
    assert {name: p.status for name, p in profiles.items()} == {
        "manga": "ready",
        "manhwa": "ready",
        "comic": "planned",
        "general": "planned",
    }
    assert all(p.todo for p in profiles.values() if not p.ready)  # each says what is missing


def test_manga_profile_reproduces_todays_run():
    """Applying the manga mode to the shipped config changes nothing a run does."""
    base = load_config(REPO / "config" / "pipeline.yaml")
    manga = apply_mode(base, get_mode("manga", MODES))
    before, after = base.model_dump(), manga.model_dump()
    assert after.pop("mode") == "manga" and before.pop("mode") == "manga"
    assert after["vision"].pop("reading_direction") == "rtl"
    assert before["vision"].pop("reading_direction") == "auto"
    assert after == before
    assert is_rtl(manga.vision, "ja") and is_rtl(base.vision, "ja")
    assert manga.typeset.uppercase and manga.typeset.fonts == {}  # bundled Comic Neue
    assert manga.vision.free_text == "skip"


def test_manga_style_guide_is_the_28_nov_decision():
    guide = get_mode("manga", MODES).style_guide
    assert "keep" in guide["honorifics"]
    assert guide["name_order"].startswith("given name first")
    assert guide["target_language"] == "English only"


def test_reading_direction_follows_the_mode():
    assert not is_rtl(VisionConfig(reading_direction="ltr"), "ja")
    assert is_rtl(VisionConfig(reading_direction="rtl"), "ko")
    assert not is_rtl(VisionConfig(), "ko") and is_rtl(VisionConfig(), "zh")  # auto


# ---- the config layers --------------------------------------------------------------------------


def test_layers_apply_in_order(cfg: Config):
    resolved = resolve_run_config(cfg, series=SERIES, preset="no_memory", modes_folder=MODES)
    assert resolved.mode == "manga" and resolved.pipeline.source_lang == "ja"
    assert not resolved.pipeline.use_memory  # the run choice
    # series settings sit between the mode and the run choices
    memory = SeriesMemory(Workspace(cfg.work_dir, SERIES, "_").memory_db)
    memory.ensure_series(SERIES, "ja", "en", "manga")
    memory.set_series_settings({"typeset": {"uppercase": False}, "pipeline": {"use_memory": True}})
    memory.close()
    again = resolve_run_config(cfg, series=SERIES, preset="no_memory", modes_folder=MODES)
    assert again.typeset.uppercase is False  # the series overrides the mode
    assert again.pipeline.use_memory is False  # the preset overrides the series


def test_a_mode_keeps_perfect_ocr_from_the_config_d48(cfg: Config):
    """D48: `vision.ocr: sidecar` in the config (the reference text as perfect OCR, for
    OpenMantra) was replaced by the manga mode's manga_ocr, so the runs read the page."""
    base = cfg.model_copy(deep=True)
    base.vision.ocr = "sidecar"
    assert apply_mode(base, get_mode("manga", MODES)).vision.ocr == "sidecar"
    assert resolve_run_config(base, mode="manga", modes_folder=MODES).vision.ocr == "sidecar"
    # any other engine is still the mode's to choose
    base.vision.ocr = "vlm"
    assert apply_mode(base, get_mode("manga", MODES)).vision.ocr == "manga_ocr"


def test_a_fake_run_keeps_its_scripted_engines(cfg: Config):
    resolved = resolve_run_config(cfg, fake=True, modes_folder=MODES)
    assert (resolved.vision.ocr, resolved.vision.detector) == ("sidecar", "contour")


def test_planned_and_unknown_modes_are_refused(cfg: Config):
    with pytest.raises(ModeError, match="Comic mode is planned"):
        resolve_run_config(cfg, mode="comic", modes_folder=MODES)
    with pytest.raises(ModeError, match="Unknown mode 'webtoon'"):
        resolve_run_config(cfg, mode="webtoon", modes_folder=MODES)
    # manhwa is ready; browsing a planned mode's series is allowed with check_ready=False
    manhwa = resolve_run_config(cfg, mode="manhwa", modes_folder=MODES)
    assert manhwa.pipeline.source_lang == "ko" and not is_rtl(manhwa.vision, "ko")
    shown = resolve_run_config(cfg, mode="comic", modes_folder=MODES, check_ready=False)
    assert shown.pipeline.source_lang == "en" and not is_rtl(shown.vision, "en")


# ---- a series is bound to its mode ---------------------------------------------------------------


def test_series_is_bound_to_the_mode_of_its_first_run(cfg: Config, raws: Path):
    run_chapter(cfg, SERIES, "1", str(raws))
    ws = Workspace(cfg.work_dir, SERIES, "1")
    memory = SeriesMemory(ws.memory_db)
    try:
        assert memory.series_mode() == "manga"
        assert memory.style_guide()["name_order"].startswith("given name first")
    finally:
        memory.close()
    assert ws.load("p001").mode == "manga"
    other = cfg.model_copy(update={"mode": "manhwa"})
    with pytest.raises(SeriesModeError, match="is a manga series"):
        build_deps(other, SERIES, "2")
    with pytest.raises(ModeError, match="is a manga series"):
        resolve_run_config(cfg, mode="comic", series=SERIES, modes_folder=MODES)
    # with no mode given, the series' own mode is used
    assert resolve_run_config(cfg, series=SERIES, modes_folder=MODES).mode == "manga"


def test_no_mode_style_guide_gives_example_names_d39():
    # Run 9: the manga guide's "Akane-senpai, Yuki-chan" and "Yuki Tanaka" became speakers
    # ("Yuki" on 12 of Rudo's lines) and got into the chapter summary.
    for profile in load_modes(MODES).values():
        text = " ".join(str(v) for v in profile.style_guide.values())
        assert "Yuki" not in text and "Akane" not in text and "Tanaka" not in text, profile.name


def test_a_series_on_the_retired_manga_guide_moves_to_the_new_one_d39(cfg: Config):
    deps = build_deps(cfg, SERIES, "1")
    deps.memory.set_style_guide(RETIRED_STYLE_GUIDES["manga"][0])
    deps.close()
    deps = build_deps(cfg, SERIES, "2")
    try:
        assert deps.memory.style_guide() == get_mode("manga", MODES).style_guide
        assert "Yuki" not in str(deps.memory.style_guide())
    finally:
        deps.close()


def test_translator_gives_a_speaker_only_when_shown_d39():
    from scanlation import prompts

    assert "otherwise null" in prompts.TRANSLATOR_SYSTEM
    assert "never a guess" in prompts.TRANSLATOR_SYSTEM


def test_a_series_style_guide_is_never_replaced(cfg: Config):
    deps = build_deps(cfg, SERIES, "1")
    deps.memory.set_style_guide({"honorifics": "drop them"})
    deps.close()
    deps = build_deps(cfg, SERIES, "2")
    try:
        assert deps.memory.style_guide() == {"honorifics": "drop them"}
    finally:
        deps.close()


def test_a_database_from_before_the_mode_layer_is_migrated(tmp_path: Path):
    db = tmp_path / "memory.sqlite"
    with sqlite3.connect(db) as conn:  # the series table as Test 3 left it
        conn.execute(
            "CREATE TABLE series (id INTEGER PRIMARY KEY CHECK (id = 1), name TEXT NOT NULL, "
            "source_lang TEXT NOT NULL, target_lang TEXT NOT NULL, "
            "style_guide TEXT NOT NULL DEFAULT '{}')"
        )
        conn.execute("INSERT INTO series VALUES (1, 'Gachia', 'ja', 'en', '{}')")
    memory = SeriesMemory(db)
    try:
        assert memory.series_mode() is None and memory.series_settings() == {}
        memory.ensure_series("Gachia", "ja", "en", "manga")  # adopted on the next run
        assert memory.series_mode() == "manga"
    finally:
        memory.close()


# ---- CLI: --mode, scanlate modes, and resume with the run's settings (D12) -----------------------


def test_cli_refuses_a_planned_mode(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    args = ["run", "--fake", "--work-dir", str(tmp_path), "--series", "S", "--chapter", "1"]
    assert main([*args, "--input", str(tmp_path), "--mode", "comic"]) == 1
    assert "Comic mode is planned" in capsys.readouterr().out


def test_cli_lists_the_modes(capsys: pytest.CaptureFixture[str]):
    assert main(["modes"]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0].startswith("manga") and "planned" in out and "to do:" in out


def test_run_saves_its_settings_and_resume_uses_them(
    cfg: Config, raws: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    work = cfg.work_dir
    args = ["--fake", "--work-dir", work, "--series", SERIES, "--chapter", "1"]
    assert main(["run", *args, "--input", str(raws), "--preset", "no_proofreader"]) == 0
    saved = Workspace(work, SERIES, "1").load_run_settings()
    # source: the input folder's name, which names the exported CBZ (phase 5)
    assert saved == {
        "preset": "no_proofreader",
        "translator": "",
        "mode": "manga",
        "source": "raws",
    }

    seen: list[Config] = []

    def fake_resume(cfg, series, chapter, decision=None, **_):
        seen.append(cfg)
        return RunResult("t", {}, None, {"pages": 2})

    monkeypatch.setattr("scanlation.graph.resume_chapter", fake_resume)
    assert main(["resume", *args]) == 0
    assert seen[-1].pipeline.use_proofreader is False  # the ablation is closed as an ablation
    assert "Resuming with the run's settings: preset no_proofreader" in capsys.readouterr().out
    assert main(["resume", *args, "--preset", "full"]) == 0  # the command line still wins
    assert seen[-1].pipeline.use_proofreader is True


def test_app_config_uses_the_series_mode(cfg: Config, raws: Path, monkeypatch: pytest.MonkeyPatch):
    from scanlation.gui import services

    monkeypatch.setattr(
        services, "get_config", lambda path, fake, preset=None: fake_config(cfg.work_dir)
    )
    run_chapter(cfg, SERIES, "1", str(raws))
    assert services.series_mode(cfg, SERIES) == "manga" and services.series_mode(cfg, "New") is None
    with pytest.raises(ModeError):
        services.resolve_config("", True, mode="comic", series=SERIES, for_run=True)
    resolved = services.resolve_config("", True, series=SERIES, translator=None)
    assert resolved.mode == "manga"
    assert [p.name for p in services.mode_profiles("")][0] == "manga"
    assert "scripted stand-in" in services.qc_line(resolved)
