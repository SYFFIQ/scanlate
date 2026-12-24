"""Configuration: one YAML file names every model and every switch.

Local vs API, and every ablation in the evaluation plan (no memory, no image,
no proofreader, no QC, same-model QC), is a config change, not a code change.
"""

from __future__ import annotations

import re
import sys
from importlib import resources as importlib_resources
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator

from .schema import Severity

# "judge" is optional: only `scanlate judge` uses it, and it should be a third model family.
# "bmt" is optional too: only the B-MT baseline (`--preset bmt`) uses it.
ROLES = ("translator", "proofreader", "qc", "director", "ocr", "judge", "bmt")


class ModelSpec(BaseModel):
    provider: Literal["openai_compat", "fake"] = "openai_compat"
    # The kind of server (backends.py): how it is health-checked and how a model is
    # unloaded. Empty: guessed from base_url (Ollama's port 11434, llama-server's 8080).
    backend: Literal["ollama", "llamacpp", "openai"] | None = None
    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen3.5:9b"
    # Model family for the cross-family QC rule (qwen, gemma, ...). Empty: read from the
    # model name.
    family: str = ""
    label: str = ""  # name shown in the app, e.g. "Gemma 4 26B-A4B (llama.cpp)"
    # Merged into every request body, e.g. llama.cpp's
    # {chat_template_kwargs: {enable_thinking: false}} for Gemma 4.
    extra_body: dict[str, Any] = Field(default_factory=dict)
    api_key_env: str | None = None  # name of an env var; local Ollama needs none
    temperature: float = 0.2
    max_tokens: int = 2048
    # Ollama maps "none" to think=false. Small Qwen3.5 models think by default,
    # which wastes the context window on translation calls.
    reasoning_effort: str | None = "none"
    vision: bool = False
    json_schema: bool = True  # send response_format json_schema (Ollama supports it)
    seed: int | None = 0
    timeout_s: float = 600.0
    max_image_side: int = 1280
    # Free VRAM when the pipeline switches to another model, on any backend that can
    # (the name is older than the llama.cpp backend).
    ollama_unload: bool = True

    def family_name(self) -> str:
        return self.family.lower() or family_from_name(self.model)

    def display(self) -> str:
        return self.label or self.model


KNOWN_FAMILIES = (
    "qwen",
    "gemma",
    "gemini",
    "llama",
    "mistral",
    "phi",
    "deepseek",
    "gpt",
    "claude",
    "glm",
)


def family_from_name(model: str) -> str:
    """'qwen3.5:9b' -> 'qwen', 'ggml-org/gemma-4-26b-a4b-it-GGUF:Q4_K_M' -> 'gemma'."""
    name = model.lower().rsplit("/", 1)[-1]
    for family in KNOWN_FAMILIES:
        if name.startswith(family):
            return family
    match = re.match(r"[a-z]+", name)
    return match.group(0) if match else name


class TranslatorChoice(BaseModel):
    """One entry of `translators:` in pipeline.yaml: a translator the app and
    `--translator` can pick. Its model also proofreads and closes the chapter (the same
    model with a different prompt); QC runs on another family (`resolve_models`)."""

    name: str
    model: ModelSpec
    qc: ModelSpec | None = None  # default: a model of another family (see resolve_models)
    # How it trades speed for quality on the 3080: a label for the menus, not a preset
    # (`--preset` already means an ablation).
    speed: Literal["fast", "balanced", "best"] | None = None

    def display(self) -> str:
        label = self.model.label or self.name
        return f"{self.speed.capitalize()}: {label}" if self.speed else label


class VisionConfig(BaseModel):
    detector: Literal["rtdetr", "contour", "vlm", "paddle"] = "rtdetr"
    detector_repo: str = "ogkalu/comic-text-and-bubble-detector"
    det_threshold: float = 0.35
    # manga_ocr (Japanese) | paddle (PaddleOCR: Korean, Chinese, ...) | vlm | sidecar (tests)
    ocr: Literal["manga_ocr", "paddle", "vlm", "sidecar"] = "manga_ocr"
    paddle_lang: str | None = None  # PaddleOCR lang code; default follows source_lang
    inpainter: Literal["lama", "opencv", "diffusion"] = "lama"
    # TorchScript AnimeMangaInpainting LaMa (see README for the download link).
    lama_path: str = "models/anime-manga-big-lama.pt"
    # inpainter: diffusion (redraws text over detailed art; needs the `redraw` extra)
    diffusion_repo: str = "stable-diffusion-v1-5/stable-diffusion-inpainting"
    diffusion_steps: int = 25
    diffusion_prompt: str = (
        "black and white manga illustration, clean line art, screentone, consistent with the "
        "surrounding art"
    )
    diffusion_negative: str = "text, letters, words, speech bubble, watermark, signature, colour"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    flat_std_threshold: float = 12.0  # bubble counts as flat if its border ring is this uniform
    free_text: Literal["skip", "translate"] = "skip"  # text outside bubbles (SFX, signs)
    # Long thin text strips along the page edge (magazine margin text) are never typeset.
    skip_margin_text: bool = True
    # Text in a bubble whose glyphs are this big (share of page width) is a sound effect
    # drawn in the art, not dialogue; it is handled like free text. 0 turns the check off.
    # Test 3 (ink-weighted glyph size): dialogue up to 0.052 (shouted, bold), the two
    # SFX 0.091 (カン) and 0.157 (カチッ).
    sfx_glyph_ratio: float = 0.07
    # panels: find panels (XY-cut on gutters), read panel by panel; rows: whole-page rows
    reading_order: Literal["panels", "rows"] = "panels"
    # rtl (manga) | ltr (manhwa, comics) | auto: from the source language. Set by the mode.
    reading_direction: Literal["auto", "rtl", "ltr"] = "auto"
    # ---- manga reader chain (see reader/__init__.py). All off by default: Magi v2 and the
    # OCR fallback are built but not yet checked on the 3080.
    # Flag reads that look wrong (empty, no source script, one character repeated, length
    # far from the region size). Flags only; what happens next is ocr_fallback's job.
    ocr_checks: bool = True
    # none: a bubble with no read goes to a person (D3); vlm: the vision LLM (models.ocr)
    # reads every flagged crop again after the vision models unload.
    ocr_fallback: Literal["none", "vlm"] = "none"
    # A second detector, run on a page where the first found no text, or a bubble with no
    # text in it.
    detector_fallback: Literal["none", "magi", "vlm"] = "none"
    panel_detector: Literal["xycut", "magi"] = "xycut"  # used when reading_order: panels
    speakers: Literal["none", "magi"] = "none"  # speaker links from Magi v2
    # Runs in the tools venv's Python (`tools_python`): its code needs transformers 4 (D7).
    magi_repo: str = "ragavsachdeva/magiv2"  # licence: personal, research, non-commercial
    # Folder of character images named after the character (Rudo.png): Magi names speakers
    # from it. Empty: speakers are page-local labels ("#1", "#2").
    magi_character_bank: str = ""
    split_tall_pages: bool = True
    split_target_height: int = 1600
    # D53: stitch equal-width webtoon slices into a strip and cut only at blank gutters,
    # never through a bubble split across slice edges (enabled in Manhwa mode).
    stitch_strips: bool = False
    gutter_min_height: int = 12
    gutter_std_threshold: float = 3.5
    # raw prep upscaling of small raws: none | lanczos (no model) | esrgan (spandrel .pth)
    upscale: Literal["none", "lanczos", "esrgan"] = "none"
    upscale_min_width: int = 1000  # pages narrower than this are enlarged to it
    upscale_max_factor: float = 4.0
    upscaler_path: str = "models/RealESRGAN_x4plus_anime_6B.pth"


class TypesetConfig(BaseModel):
    fonts: dict[str, str] = Field(default_factory=dict)  # kind -> .ttf/.otf path; "default" key
    min_size_ratio: float = 0.013  # of page width
    max_size_ratio: float = 0.032
    min_size_px: int = 10
    inner_ratio: float = 0.78  # usable part of a bubble's bounding box
    line_spacing: float = 1.1
    uppercase: bool = True  # comic lettering convention for dialogue
    # Captions (narration) in capitals too: Western comics letter them so (Comic mode).
    uppercase_narration: bool = False
    # mask: fit lines inside the bubble's traced interior; ellipse: inside an ellipse in its box
    bubble_shape: Literal["mask", "ellipse"] = "mask"
    shape_margin_ratio: float = 0.06  # gap kept between text and the outline, of bubble size
    stroke_free_text: bool = True
    # General image mode: sample source ink colour, honour alignment and rotation.
    match_style: bool = False


class SfxConfig(BaseModel):
    """SFX subtitles (phase 7): a small English label beside each sound effect left in the
    art. Nothing is erased. Off by default and in every evaluation run (decided 2 Dec)."""

    # off | subtitle. YAML 1.1 reads a bare `off` as false, so false means off too.
    mode: Literal["off", "subtitle"] = "off"
    size_ratio: float = 0.016  # label font size, of page width
    min_size_px: int = 10
    # Read each SFX crop with the vision LLM (the translator's model) when the sound-word
    # table has no entry for the OCR's read. False: the table only.
    use_model: bool = True
    # Added to the built-in table (agents/sfx.py), or replacing its entries: kana -> word.
    sound_words: dict[str, str] = Field(default_factory=dict)

    @field_validator("mode", mode="before")
    @classmethod
    def _bare_off(cls, value: Any) -> Any:
        return "off" if value is False else value


class MemoryConfig(BaseModel):
    similar_lines: int = 4
    summaries: int = 3
    budget_tokens: int = 2500
    auto_lock_min_seen: int = 2
    auto_lock: bool = True
    # D35: the chapter close sends the director the chapter script in parts of about this
    # many tokens (estimated), so a long chapter fits the model's context (Ollama 16k here;
    # run 7b's 188 pages were about 21,400 tokens in one prompt).
    close_part_tokens: int = 6000


class PipelineSettings(BaseModel):
    source_lang: str = "ja"
    target_lang: str = "en"
    max_qc_rounds: int = 2
    fix_severity: Severity = "major"  # tickets below this are recorded, not fixed
    # How often LLM QC may send one line back. After that its findings on the line are
    # kept as minor notes unless critical, so two models cannot argue a line forever.
    qc_line_revisions: int = 1
    human_review: Literal["on_tickets", "always", "never"] = "on_tickets"
    # ablation switches
    use_memory: bool = True
    use_image: bool = True
    use_proofreader: bool = True
    use_qc: bool = True
    use_llm_qc: bool = True
    # The `translators:` entry to use (CLI --translator, the app's dropdown). Empty: the
    # roles under `models:` as written.
    translator: str = ""
    # Ablation: QC on the translator's own model (self-review), against the cross-family
    # rule (D9). Set by the same_family_qc preset.
    same_family_qc: bool = False
    # D10: the page image the translator and QC see has each line's id drawn on it.
    numbered_image: bool = True
    # D11: LLM QC also sees the typeset page, so it can check what a reader will see.
    qc_typeset_image: bool = True
    # The B-MT baseline (the bmt preset): the role `bmt` model (TranslateGemma 12B)
    # translates each line on its own with the prompt it was trained on (bmt.py), instead
    # of the translator's one call per page with the image and memory.
    sentence_mt: bool = False
    # Run options (run_options.py), set per run and saved in run_settings.json. None keeps
    # each model's own setting under `models:` and `translators:`.
    # The translator's model in every role it plays (translator, proofreader, director);
    # QC keeps its own.
    temperature: float | None = None
    thinking: bool | None = None  # every LLM role (see thinking_update)
    # The least context window (tokens) each LLM must be loaded with; 0: not checked. The
    # server sets it when it loads a model, so the router checks it (router._check_context).
    context_length: int = 0


class B0Config(BaseModel):
    """B0 baseline: manga-image-translator (zyddnys), run from its own clone and venv."""

    repo: str = ""  # folder of the manga-image-translator clone
    python: str = "python"  # the interpreter of its environment (it needs Python 3.12+)
    translator: str = "sugoi"  # offline Japanese -> English; m2m100 / nllb for Korean
    target_lang: str | None = None  # its language code (ENG); default follows target_lang
    use_gpu: bool = True
    # Its serial mode never writes the --save-text file, so it is run in batch mode.
    batch_size: int = 2
    # Merged into its JSON config: detector, ocr, inpainter, render, ... (its own keys).
    settings: dict[str, Any] = Field(default_factory=dict)
    timeout_s: float = 4 * 3600


class ExportConfig(BaseModel):
    """`scanlate cbz`: how finished chapters are packed (cbz.py). Name fields: {series},
    {chapter} (zero-padded: 001, 010.5), {chapter_raw}, {volume}, {source} (the raw CBZ or
    folder name), {lang} (EN) and {title}. A name whose fields are not all known uses the
    fallback."""

    name_template: str = "{source} [{lang}]"
    fallback_template: str = "{series} - Ch.{chapter} [{lang}]"
    volume_template: str = "{series} - Vol.{volume} [{lang}]"
    image_format: Literal["png", "jpeg", "webp"] = "png"
    quality: int = 90  # JPEG and WebP
    credits_page: bool = True
    # The translator's notes for the reader (TextBlock.tl_note) on pages after the chapter,
    # before the credits page. No notes: no page.
    tl_notes_page: bool = True
    out_dir: str = ""  # default: work/<series>/export


class NeuralConfig(BaseModel):
    """Learned MT metrics for `scanlate neural` (evaluation only, never used in a run)."""

    # xCOMET: unbabel-comet in the tools venv's Python (`tools_python`, D7), run as a
    # subprocess. Gated on Hugging Face: accept the licence on the model page and
    # `huggingface-cli login` (in the tools venv) first.
    xcomet_model: str = "Unbabel/XCOMET-XL"  # 3.5B; XXL (10.7B) does not fit in 10 GB
    xcomet_batch_size: int = 8
    xcomet_half: bool = True  # fp16 weights: XL is about 14 GB in fp32, 7 GB in fp16
    # MetricX-24: Google's predict.py from a clone of google-research/metricx (no pip
    # package), run as a subprocess. Lower is better, 0 to 25.
    metricx_repo: str = ""
    metricx_python: str = ""  # default: the tools venv's Python (`tools_python`)
    metricx_model: str = "google/metricx-24-hybrid-xl-v2p6-bfloat16"
    metricx_tokenizer: str = "google/mt5-xl"
    metricx_batch_size: int = 1
    metricx_max_input_length: int = 1536  # the value the MetricX-24 README asks for
    gpus: int = 1  # 0 runs on the CPU (slow, for checking the setup)
    timeout_s: float = 4 * 3600


class Config(BaseModel):
    work_dir: str = "work"
    # The mode profile this run follows (modes.py, config/modes/<mode>.yaml).
    mode: str = "manga"
    models: dict[str, ModelSpec] = Field(default_factory=dict)
    translators: list[TranslatorChoice] = Field(default_factory=list)
    vision: VisionConfig = Field(default_factory=VisionConfig)
    typeset: TypesetConfig = Field(default_factory=TypesetConfig)
    sfx: SfxConfig = Field(default_factory=SfxConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    pipeline: PipelineSettings = Field(default_factory=PipelineSettings)
    b0: B0Config = Field(default_factory=B0Config)
    neural: NeuralConfig = Field(default_factory=NeuralConfig)
    # Python of the tools venv (requirements-tools.txt), where Magi v2, xCOMET and MetricX
    # run as separate processes: they need transformers 4, the main venv has 5 (D7, D16).
    # Empty: .venv-tools in the folder `scanlate` runs from, else this Python.
    tools_python: str = ""
    # Python of the Korean/PaddleOCR overlay venv (.venv-ko; scripts/install.ps1 -Korean).
    # Empty: .venv-ko in the folder `scanlate` runs from, else this Python.
    paddle_python: str = ""
    export: ExportConfig = Field(default_factory=ExportConfig)

    def model_for(self, role: str) -> ModelSpec:
        if role in self.models:
            return self.models[role]
        if "default" in self.models:
            return self.models["default"]
        raise KeyError(f"No model configured for role '{role}' and no 'default' model")

    def translator_choice(self, name: str) -> TranslatorChoice:
        for choice in self.translators:
            if choice.name == name:
                return choice
        known = ", ".join(c.name for c in self.translators) or "none in the config"
        raise KeyError(f"Unknown translator '{name}'. Choose from: {known}")


PRESETS: dict[str, dict[str, bool]] = {
    # B1 in the evaluation plan: one multimodal LLM call per page, nothing else.
    "b1": {
        "use_memory": False,
        "use_proofreader": False,
        "use_qc": False,
    },
    "no_memory": {"use_memory": False},
    "no_image": {"use_image": False},
    "no_proofreader": {"use_proofreader": False},
    "no_qc": {"use_qc": False},
    # QC on the translator's own model: the self-review ablation (D9).
    "same_family_qc": {"same_family_qc": True},
    # B-MT: a dedicated MT model, one line at a time; no image, memory, proofreader or QC.
    "bmt": {
        "sentence_mt": True,
        "use_memory": False,
        "use_image": False,
        "use_proofreader": False,
        "use_qc": False,
    },
    "full": {},
}


def apply_preset(cfg: Config, preset: str) -> Config:
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from: {', '.join(PRESETS)}")
    out = cfg.model_copy(deep=True)
    for key, value in PRESETS[preset].items():
        setattr(out.pipeline, key, value)
    if preset == "b1":
        out.pipeline.human_review = "never"
    return out


def resolve_models(cfg: Config) -> Config:
    """The models a run really uses, after the translator choice and the cross-family QC
    rule (D9). Safe to call more than once.

    - `pipeline.translator` names a `translators:` entry: its model becomes the translator,
      proofreader and director (text only for the last two), and its `qc` (if given) QC.
    - QC must be another model family than the translator, so the checker does not share
      the writer's blind spots: Qwen translator -> Gemma QC, Gemma translator -> Qwen QC.
      When the configured QC is the same family, the first model of another family among
      the translator choices takes its place.
    - `pipeline.same_family_qc` (the ablation) puts QC on the translator's own model.
    - The run options `pipeline.temperature` and `pipeline.thinking` go on top
      (run_options.py)."""
    return _model_options(_choose_models(cfg))


# Roles that run on the translator's model, and every LLM role of a run.
TEMPERATURE_ROLES = ("translator", "proofreader", "director")
THINKING_ROLES = ("translator", "proofreader", "director", "qc")
THINKING_EFFORT = "medium"  # Ollama: any effort but "none" turns a model's thinking on
# D54: thinking tokens count toward max_tokens; 2048 gets spent before JSON starts.
THINKING_MIN_MAX_TOKENS = 8192


def thinking_update(spec: ModelSpec, on: bool) -> dict[str, Any]:
    """The ModelSpec fields that turn thinking on or off on this model's server. A model
    that sets `chat_template_kwargs.enable_thinking` (Gemma 4 on llama.cpp) gets that flag
    and keeps its reasoning_effort (None: llama.cpp may reject an effort its template does
    not know); any other gets reasoning_effort, which Ollama maps to think."""
    update: dict[str, Any] = {}
    if on and spec.max_tokens < THINKING_MIN_MAX_TOKENS:
        update["max_tokens"] = THINKING_MIN_MAX_TOKENS
    kwargs = spec.extra_body.get("chat_template_kwargs")
    if isinstance(kwargs, dict) and "enable_thinking" in kwargs:
        update["extra_body"] = {
            **spec.extra_body,
            "chat_template_kwargs": {**kwargs, "enable_thinking": on},
        }
        if spec.reasoning_effort is None:
            return update
    update["reasoning_effort"] = THINKING_EFFORT if on else "none"
    return update


def _model_options(cfg: Config) -> Config:
    temperature, thinking = cfg.pipeline.temperature, cfg.pipeline.thinking
    if temperature is None and thinking is None:
        return cfg
    for role in THINKING_ROLES:
        try:
            spec = cfg.model_for(role)
        except KeyError:
            continue
        if spec.provider == "fake":
            continue
        update: dict[str, Any] = {}
        if temperature is not None and role in TEMPERATURE_ROLES:
            update["temperature"] = temperature
        if thinking is not None:
            update.update(thinking_update(spec, thinking))
        cfg.models[role] = spec.model_copy(update=update)
    return cfg


def _choose_models(cfg: Config) -> Config:
    out = cfg.model_copy(deep=True)
    if out.pipeline.translator:
        choice = out.translator_choice(out.pipeline.translator)
        spec = choice.model
        out.models["translator"] = spec.model_copy()
        out.models["proofreader"] = spec.model_copy(update={"vision": False})
        out.models["director"] = spec.model_copy(update={"vision": False})
        if choice.qc is not None:
            out.models["qc"] = choice.qc.model_copy()
    try:
        translator = out.model_for("translator")
    except KeyError:
        return out
    if translator.provider == "fake":
        return out
    if out.pipeline.same_family_qc:
        out.models["qc"] = translator.model_copy(
            update={"vision": True, "temperature": 0.0, "label": translator.display()}
        )
        return out
    qc = out.models.get("qc")
    family = translator.family_name()
    if qc is not None and qc.family_name() == family:
        others = [c.qc or c.model for c in out.translators]
        other = next((m for m in others if m.family_name() != family), None)
        if other is not None:
            out.models["qc"] = other.model_copy(update={"vision": True, "temperature": 0.0})
    return out


def qc_family_problem(cfg: Config) -> str | None:
    """Why the resolved config breaks the cross-family QC rule, or None."""
    resolved = resolve_models(cfg)
    if resolved.pipeline.same_family_qc or not resolved.pipeline.use_llm_qc:
        return None
    try:
        translator, qc = resolved.model_for("translator"), resolved.model_for("qc")
    except KeyError:
        return None
    if translator.provider == "fake" or qc.family_name() != translator.family_name():
        return None
    return (
        f"QC ({qc.model}) is the same model family as the translator ({translator.model}): "
        "add a model of another family to models.qc or to translators"
    )


TOOLS_VENV = ".venv-tools"
PADDLE_VENV = ".venv-ko"


def tools_python(cfg: Config, root: Path | None = None) -> str:
    """The Python that runs Magi v2, xCOMET and MetricX (D7, D16): `tools_python` in the
    config, else the tools venv in `root` (the current folder), else this Python."""
    if cfg.tools_python:
        return cfg.tools_python
    venv = (root or Path.cwd()) / TOOLS_VENV
    for candidate in (venv / "Scripts" / "python.exe", venv / "bin" / "python"):
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def paddle_python(cfg: Config, root: Path | None = None) -> str:
    """The Python that runs PaddleOCR (Manhwa, Comic, General image): `paddle_python` in
    the config, else `.venv-ko` in `root` (the current folder), else this Python."""
    if cfg.paddle_python:
        return cfg.paddle_python
    venv = (root or Path.cwd()) / PADDLE_VENV
    for candidate in (venv / "Scripts" / "python.exe", venv / "bin" / "python"):
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def bundled_config_text() -> str | None:
    """Return the package-bundled default `pipeline.yaml` text, if present."""
    try:
        resource = (
            importlib_resources.files("scanlation").joinpath("defaults").joinpath("pipeline.yaml")
        )
        if resource.is_file():
            return resource.read_text(encoding="utf-8")
    except (FileNotFoundError, ModuleNotFoundError, OSError):
        return None
    return None


def load_config(path: str | Path | None = None) -> Config:
    """Load YAML config. With no path, looks for `config/pipeline.yaml` in the current
    working directory, then the package-bundled default, else `default_config()`."""
    if path is None:
        candidate = Path("config/pipeline.yaml")
        if candidate.is_file():
            path = candidate
        else:
            bundled = bundled_config_text()
            if bundled is not None:
                data = yaml.safe_load(bundled) or {}
                return Config.model_validate(data)
            return default_config()
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return Config.model_validate(data)


def default_config() -> Config:
    """Configuration A from the architecture doc: fully local, Qwen translator, Gemma QC."""
    qwen = ModelSpec(model="qwen3.5:9b", vision=True)
    return Config(
        models={
            "translator": qwen,
            "proofreader": qwen.model_copy(update={"vision": False}),
            "director": qwen.model_copy(update={"vision": False}),
            "ocr": qwen,
            # Different model family from the translator on purpose (self-bias).
            "qc": ModelSpec(model="gemma4:e4b", vision=True, temperature=0.0),
        },
        translators=[
            TranslatorChoice(
                name="qwen3.5-9b",
                speed="fast",
                model=qwen.model_copy(update={"label": "Qwen3.5-9B (Ollama)", "family": "qwen"}),
            ),
            TranslatorChoice(
                name="gemma4-12b",
                speed="balanced",
                model=ModelSpec(
                    backend="ollama",
                    model="gemma4:12b-it-qat",
                    label="Gemma 4 12B (Ollama)",
                    family="gemma",
                    vision=True,
                ),
            ),
            TranslatorChoice(
                name="gemma4-26b",
                speed="best",
                model=ModelSpec(
                    backend="llamacpp",
                    base_url="http://localhost:8080/v1",
                    model="gemma-4-26b-a4b",
                    label="Gemma 4 26B-A4B (llama.cpp)",
                    family="gemma",
                    vision=True,
                    reasoning_effort=None,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                ),
            ),
        ],
    )


def fake_config(work_dir: str = "work") -> Config:
    """No GPU, no network: classical detector, sidecar OCR, OpenCV inpainting, fake LLMs."""
    fake = ModelSpec(provider="fake", model="fake", vision=True)
    return Config(
        work_dir=work_dir,
        models={"default": fake},
        vision=VisionConfig(detector="contour", ocr="sidecar", inpainter="opencv"),
    )
