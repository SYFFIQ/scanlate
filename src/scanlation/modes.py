"""Modes: what kind of pages a run translates (Manga now; Manhwa, Comic, General image later).

A mode is a profile in `config/modes/<mode>.yaml`: its languages, reading direction, the
settings it changes (OCR engine, lettering case, ...), the default style guide a new series
starts from, and whether it is ready or still planned. Every mode runs the same agents and
the same LangGraph stages; only settings and adapters differ.

A run's config is built in layers, later wins:

    pipeline.yaml  ->  config/modes/<mode>.yaml  ->  series settings (memory DB)  ->  run choices
                                                                                     (preset,
                                                                                      translator,
                                                                                      review,
                                                                                      run options)

A series is bound to the mode of its first run (stored in its memory database); a run in
another mode is refused, so a manga series never gets manhwa settings halfway through. A
planned mode refuses to start.
"""

from __future__ import annotations

import copy
from importlib import resources as importlib_resources
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from .config import Config, apply_preset
from .run_options import RunOptions, apply_run_options

_BUNDLED_MODES = Path(__file__).resolve().parent / "defaults" / "modes"
_REPO_MODES = Path(__file__).resolve().parent.parent.parent / "config" / "modes"
PACKAGE_MODES = _BUNDLED_MODES if _BUNDLED_MODES.is_dir() else _REPO_MODES
DEFAULT_MODE = "manga"
# Engine settings a mode may set but a --fake run keeps (scripted models, no GPU).
FAKE_KEEPS = {"detector", "ocr", "inpainter", "panel_detector", "detector_fallback", "speakers"}


class ModeError(ValueError):
    """A mode that does not exist, is not ready, or does not match the series."""


class Languages(BaseModel):
    source: str = "ja"
    target: str = "en"


class ModeProfile(BaseModel):
    name: str
    label: str = ""
    status: Literal["ready", "planned"] = "planned"
    description: str = ""
    languages: Languages = Field(default_factory=Languages)
    # Additional supported language directions (e.g. Comic mode: en -> ms and ms -> en).
    language_pairs: list[Languages] = Field(default_factory=list)
    reading_direction: Literal["rtl", "ltr"] = "rtl"
    # Overrides for pipeline.yaml, by section: {vision: {ocr: paddle}, typeset: {...}}
    settings: dict[str, Any] = Field(default_factory=dict)
    # The style guide a new series of this mode starts with (shown to the translator).
    style_guide: dict[str, Any] = Field(default_factory=dict)
    # What is still missing before a planned mode can be marked ready.
    todo: list[str] = Field(default_factory=list)

    @property
    def ready(self) -> bool:
        return self.status == "ready"

    def display(self) -> str:
        return self.label or self.name.capitalize()

    def allowed_pairs(self) -> list[Languages]:
        return list(self.language_pairs) if self.language_pairs else [self.languages]

    def pick_languages(self, source: str | None = None, target: str | None = None) -> Languages:
        """Choose a supported language pair for this mode, or raise ModeError."""
        if not source and not target:
            return self.languages
        for pair in self.allowed_pairs():
            if (not source or pair.source == source) and (not target or pair.target == target):
                return pair
        choices = ", ".join(f"{p.source}->{p.target}" for p in self.allowed_pairs())
        want = f"{source or '*'}->{target or '*'}"
        raise ModeError(
            f"{self.display()} mode does not support language pair '{want}'. Supported: {choices}."
        )


def modes_dir(config_path: str | Path | None = None) -> Path:
    """config/modes next to the config file, else in the working folder, else the repo's."""
    if config_path:
        candidate = Path(config_path).resolve().parent / "modes"
        if candidate.is_dir():
            return candidate
    local = Path("config/modes")
    return local if local.is_dir() else PACKAGE_MODES


def load_modes(folder: str | Path | None = None) -> dict[str, ModeProfile]:
    """Every profile in the folder, ready modes first, by name."""
    path = Path(folder) if folder else modes_dir()
    profiles: dict[str, ModeProfile] = {}
    if path.is_dir():
        for file in sorted(path.glob("*.yaml")):
            data = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
            data.setdefault("name", file.stem)
            profile = ModeProfile.model_validate(data)
            profiles[profile.name] = profile
    elif folder is None:
        try:
            bundled = importlib_resources.files("scanlation").joinpath("defaults").joinpath("modes")
            for entry in sorted(bundled.iterdir(), key=lambda item: item.name):
                if entry.is_file() and entry.name.endswith(".yaml"):
                    data = yaml.safe_load(entry.read_text(encoding="utf-8")) or {}
                    data.setdefault("name", Path(entry.name).stem)
                    profile = ModeProfile.model_validate(data)
                    profiles[profile.name] = profile
        except (FileNotFoundError, ModuleNotFoundError, OSError):
            pass
    if DEFAULT_MODE not in profiles:  # the build always knows manga, even with no folder
        profiles[DEFAULT_MODE] = ModeProfile(name=DEFAULT_MODE, label="Manga", status="ready")
    return dict(sorted(profiles.items(), key=lambda kv: (not kv[1].ready, kv[0] != DEFAULT_MODE)))


def get_mode(name: str, folder: str | Path | None = None) -> ModeProfile:
    profiles = load_modes(folder)
    if name not in profiles:
        raise ModeError(f"Unknown mode '{name}'. Modes: {', '.join(profiles)}")
    return profiles[name]


def deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def apply_mode(
    cfg: Config,
    profile: ModeProfile,
    fake: bool = False,
    *,
    source_lang: str | None = None,
    target_lang: str | None = None,
) -> Config:
    """The config with the mode's languages, reading direction and settings on top."""
    pair = profile.pick_languages(source_lang, target_lang)
    settings = copy.deepcopy(profile.settings)
    if fake and isinstance(settings.get("vision"), dict):
        settings["vision"] = {k: v for k, v in settings["vision"].items() if k not in FAKE_KEEPS}
    if cfg.vision.ocr == "sidecar" and isinstance(settings.get("vision"), dict):
        # D48: perfect OCR (the reference text) is no engine a mode chooses between; the
        # manga mode's manga_ocr used to replace it, so every perfect-OCR run read the page.
        settings["vision"].pop("ocr", None)
    data = deep_merge(cfg.model_dump(), settings)
    data["mode"] = profile.name
    data["pipeline"]["source_lang"] = pair.source
    data["pipeline"]["target_lang"] = pair.target
    data["vision"]["reading_direction"] = profile.reading_direction
    return Config.model_validate(data)


def series_binding(cfg: Config, series: str) -> tuple[str | None, dict[str, Any]]:
    """(the mode the series is bound to, its settings), from its memory database, without
    creating one."""
    from .memory import SeriesMemory
    from .workspace import Workspace

    db = Workspace(cfg.work_dir, series, "_").memory_db
    if not db.exists():
        return None, {}
    memory = SeriesMemory(db)
    try:
        return memory.series_mode(), memory.series_settings()
    finally:
        memory.close()


def _series_languages(cfg: Config, series: str) -> tuple[str, str] | None:
    from .memory import SeriesMemory
    from .workspace import Workspace

    db = Workspace(cfg.work_dir, series, "_").memory_db
    if not db.exists():
        return None
    memory = SeriesMemory(db)
    try:
        return memory.series_languages()
    finally:
        memory.close()


def resolve_run_config(
    base: Config,
    *,
    mode: str | None = None,
    series: str | None = None,
    preset: str | None = None,
    translator: str | None = None,
    human_review: str | None = None,
    source_lang: str | None = None,
    target_lang: str | None = None,
    options: RunOptions | None = None,
    fake: bool = False,
    modes_folder: str | Path | None = None,
    check_ready: bool = True,
) -> Config:
    """pipeline.yaml (base) -> mode -> series settings -> run choices. Raises ModeError for
    an unknown or planned mode, or one that does not match the series. check_ready=False
    lets the app show a series of a planned mode (the Korean demo) without running it.
    `options`: the run options (run_options.py); its review policy wins over human_review."""
    bound, series_settings = series_binding(base, series) if series else (None, {})
    bound_langs = _series_languages(base, series) if series else None
    name = mode or bound or base.mode or DEFAULT_MODE
    if bound and name != bound:
        raise ModeError(
            f"Series '{series}' is a {bound} series: it cannot be run in {name} mode. "
            "Start a new series for the other mode."
        )
    profile = get_mode(name, modes_folder)
    if check_ready and not profile.ready:
        todo = f" Still to do: {'; '.join(profile.todo)}." if profile.todo else ""
        raise ModeError(f"{profile.display()} mode is planned, not ready yet.{todo}")
    if bound_langs:
        stored_src, stored_tgt = bound_langs
        if (source_lang and source_lang != stored_src) or (
            target_lang and target_lang != stored_tgt
        ):
            raise ModeError(
                f"Series '{series}' is {stored_src}->{stored_tgt}: it cannot switch to "
                f"{source_lang or stored_src}->{target_lang or stored_tgt}. "
                "Start a new series for the other direction."
            )
        if not source_lang and not target_lang:
            # Keep the direction the series started in if this mode supports it.
            valid = any(
                p.source == stored_src and p.target == stored_tgt for p in profile.allowed_pairs()
            )
            if valid:
                source_lang, target_lang = stored_src, stored_tgt
    cfg = apply_mode(base, profile, fake=fake, source_lang=source_lang, target_lang=target_lang)
    if series_settings:
        cfg = Config.model_validate(deep_merge(cfg.model_dump(), series_settings))
    if translator:
        cfg.translator_choice(translator)  # raises KeyError with the choices
        cfg.pipeline.translator = translator
    if preset:
        cfg = apply_preset(cfg, preset)
    if human_review and cfg.pipeline.use_qc:
        cfg.pipeline.human_review = human_review  # type: ignore[assignment]
    return apply_run_options(cfg, options)


def default_style_guide(mode: str) -> dict[str, Any]:
    try:
        return dict(get_mode(mode).style_guide)
    except ModeError:
        return {}


# Default style guides a mode used to give new series, exactly as stored then. A series whose
# guide is still one of these (never edited) is moved to the mode's current default.
# D39: the first manga guide's example names became speakers and characters in run 9.
RETIRED_STYLE_GUIDES: dict[str, list[dict[str, Any]]] = {
    "manga": [
        {
            "honorifics": "keep Japanese honorifics as written (Akane-senpai, Yuki-chan)",
            "name_order": "given name first (Yuki Tanaka)",
            "target_language": "English only",
        }
    ],
    # 4 Dec: the Korean honorific policy moved here from the prompt note, in full.
    "manhwa": [
        {
            "honorifics": "keep Korean honorifics and kinship terms romanised "
            "(hyung, oppa, sunbae, -ssi)",
            "name_order": "given name first",
            "target_language": "English only",
        }
    ],
}


def is_retired_style_guide(mode: str, guide: dict[str, Any]) -> bool:
    return guide in RETIRED_STYLE_GUIDES.get(mode, [])
