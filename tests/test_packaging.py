from __future__ import annotations

from pathlib import Path

from scanlation.config import bundled_config_text, load_config
from scanlation.modes import load_modes, modes_dir


def test_load_config_falls_back_to_bundled_defaults_from_any_cwd(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert bundled_config_text() is not None
    cfg = load_config(None)
    assert cfg.mode == "manga"
    assert [t.name for t in cfg.translators] == ["qwen3.5-9b", "gemma4-12b", "gemma4-26b"]


def test_load_modes_finds_bundled_profiles_from_any_cwd(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert modes_dir().is_dir()
    profiles = load_modes()
    assert {"manga", "manhwa", "comic", "general"}.issubset(profiles.keys())
    assert profiles["manga"].ready is True
    assert profiles["manhwa"].ready is True


def test_pyproject_and_agpl_license_metadata():
    root = Path(__file__).resolve().parent.parent
    license_text = (root / "LICENSE").read_text(encoding="utf-8")
    assert "GNU AFFERO GENERAL PUBLIC LICENSE" in license_text
    assert "Version 3" in license_text

    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    assert 'scanlate-gui = "scanlation.gui.app:launch"' in pyproject
    assert 'scanlate = "scanlation.cli:main"' in pyproject
    assert 'license = "AGPL-3.0-or-later"' in pyproject
