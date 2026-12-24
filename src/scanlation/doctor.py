"""Setup checks before a real (non-fake) run: packages, model files, fonts, model servers.

`scanlate doctor` prints them; the desktop app shows them on its Setup tab.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .config import Config, paddle_python, qc_family_problem, resolve_models, tools_python

CONTEXT_NOTE = (
    "Ollama's default context is 4096 tokens. Set OLLAMA_CONTEXT_LENGTH=16384 "
    "(see README) or long pages get cut off."
)
FONT_NOTE = "no fonts configured: using the bundled Comic Neue Bold (see fonts/README.md)"


@dataclass
class Check:
    section: str  # "Python packages" | "Model files" | "Model servers"
    level: Literal["ok", "fail", "note"]
    text: str
    detail: dict[str, Any] | None = None  # e.g. the smoke test's full LLM exchange


SECTIONS = ("Python packages", "Model files", "Model servers", "Translators")

# What Magi v2's code imports, in the tools venv (requirements-tools.txt).
TOOLS_IMPORTS = (
    "import transformers, timm, einops, pulp, shapely, scipy, networkx, matplotlib; "
    "print(transformers.__version__)"
)
PADDLE_IMPORTS = (
    "import paddleocr, paddle; "
    "print(getattr(paddle, '__version__', '?'), getattr(paddleocr, '__version__', '?'))"
)


def uses_magi(cfg: Config) -> bool:
    v = cfg.vision
    panels = v.reading_order == "panels" and v.panel_detector == "magi"
    return panels or v.speakers == "magi" or v.detector_fallback == "magi"


def uses_paddle(cfg: Config) -> bool:
    return cfg.vision.ocr == "paddle" or cfg.vision.detector == "paddle"


def _same_python(python: str) -> bool:
    try:
        return Path(python).resolve() == Path(sys.executable).resolve()
    except OSError:
        return python == sys.executable


def check_paddle_python(python: str) -> tuple[bool, str]:
    """PaddleOCR runs in the `.venv-ko` overlay venv (scripts/install.ps1 -Korean)."""
    fix = "set up .venv-ko (scripts/install.ps1 -Korean)"
    env = {
        **os.environ,
        "DISABLE_MODEL_SOURCE_CHECK": "True",
        "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK": "True",
    }
    try:
        done = subprocess.run(
            [python, "-c", PADDLE_IMPORTS], capture_output=True, text=True, timeout=180, env=env
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"PaddleOCR venv: {python} does not run ({exc}); {fix}"
    if done.returncode != 0:
        last = (done.stderr.strip().splitlines() or ["no output"])[-1]
        return False, f"PaddleOCR venv: {python}: {last}; {fix}"
    versions = (done.stdout.strip().splitlines() or ["?"])[-1]
    return True, f"PaddleOCR venv: {python} (paddle/paddleocr {versions})"


def check_tools_python(python: str) -> tuple[bool, str]:
    """Magi v2 runs in the tools venv (D7, D16): its Python must have transformers 4 and
    the packages Magi's code imports."""
    fix = "set it up from requirements-tools.txt (scripts/install.ps1 -Tools)"
    try:
        done = subprocess.run(
            [python, "-c", TOOLS_IMPORTS], capture_output=True, text=True, timeout=300
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"tools venv: {python} does not run ({exc}); {fix}"
    if done.returncode != 0:
        last = (done.stderr.strip().splitlines() or ["no output"])[-1]
        return False, f"tools venv: {python}: {last}; {fix}"
    version = (done.stdout.strip().splitlines() or ["0"])[-1]
    if not version.split(".")[0].isdigit() or int(version.split(".")[0]) >= 5:
        return False, f"tools venv: {python} has transformers {version}, Magi v2 needs 4; {fix}"
    return True, f"tools venv for Magi v2: {python} (transformers {version})"


def run_checks(cfg: Config, client: Any = None) -> list[Check]:
    """Everything `scanlate doctor` checks, in display order. `client`: an httpx.Client
    (tests pass one with a mock transport)."""
    import httpx

    from . import backends

    cfg = resolve_models(cfg)
    client = client or httpx.Client()
    checks: list[Check] = []

    def report(section: str, ok: bool, text: str) -> None:
        checks.append(Check(section, "ok" if ok else "fail", text))

    section = "Python packages"
    try:
        import torch

        cuda = torch.cuda.is_available()
        name = torch.cuda.get_device_name(0) if cuda else "CPU only"
        report(section, cuda or cfg.vision.device == "cpu", f"torch {torch.__version__} ({name})")
    except ImportError:
        needs_torch = (
            cfg.vision.detector == "rtdetr"
            or cfg.vision.inpainter in ("lama", "diffusion")
            or cfg.vision.upscale == "esrgan"
        )
        report(
            section,
            not needs_torch,
            "torch not installed (needed for rtdetr, lama, esrgan, diffusion)",
        )
    paddle_via_venv = uses_paddle(cfg) and (
        bool(cfg.paddle_python) or not _same_python(paddle_python(cfg))
    )
    for module, needed in (
        ("transformers", cfg.vision.detector == "rtdetr"),
        ("manga_ocr", cfg.vision.ocr == "manga_ocr"),
        ("paddleocr", uses_paddle(cfg) and not paddle_via_venv),
        ("paddle", uses_paddle(cfg) and not paddle_via_venv),
        ("spandrel", cfg.vision.upscale == "esrgan"),
        ("diffusers", cfg.vision.inpainter == "diffusion"),
    ):
        try:
            __import__(module)
            report(section, True, module)
        except ImportError:
            report(section, not needed, f"{module} not installed")
    if paddle_via_venv:
        report(section, *check_paddle_python(paddle_python(cfg)))
    if uses_magi(cfg):
        report(section, *check_tools_python(tools_python(cfg)))

    if cfg.vision.ocr == "manga_ocr" and cfg.pipeline.source_lang != "ja":
        report(
            section,
            False,
            f"manga_ocr reads Japanese only but source_lang is {cfg.pipeline.source_lang}: "
            "set vision.ocr: paddle",
        )

    section = "Model files"
    if cfg.vision.inpainter == "lama":
        report(
            section, Path(cfg.vision.lama_path).exists(), f"LaMa weights at {cfg.vision.lama_path}"
        )
    if cfg.vision.upscale == "esrgan":
        report(
            section,
            Path(cfg.vision.upscaler_path).exists(),
            f"upscaler weights at {cfg.vision.upscaler_path}",
        )
    if cfg.b0.repo:  # only when the B0 baseline is set up
        from .b0 import check_setup

        b0_problems = check_setup(cfg)
        for problem in b0_problems:
            report(section, False, problem)
        if not b0_problems:
            report(section, True, f"B0 baseline: manga-image-translator at {cfg.b0.repo}")
    for kind, font in cfg.typeset.fonts.items():
        report(section, Path(font).exists(), f"font for {kind}: {font}")
    if not cfg.typeset.fonts:
        checks.append(Check(section, "note", FONT_NOTE))

    section = "Model servers"
    seen: set[tuple[str, str]] = set()
    ollama = False
    for role, spec in cfg.models.items():
        if spec.provider == "fake" or (spec.base_url, spec.model) in seen:
            continue
        seen.add((spec.base_url, spec.model))
        ok, what = backends.check(client, spec)
        report(section, ok, f"{role}: {what}")
        ollama = ollama or backends.backend_name(spec) == "ollama"
    if ollama:
        checks.append(Check(section, "note", CONTEXT_NOTE))

    # One line per translator choice: the one in use must be ready, the others are notes
    # (Gemma 4 26B-A4B needs llama.cpp, which may not be set up yet).
    section = "Translators"
    active = cfg.pipeline.translator
    for choice in cfg.translators:
        spec = choice.model
        if spec.provider == "fake":
            continue
        resolved = resolve_models(cfg.model_copy(update={"pipeline": _with(cfg, choice.name)}))
        qc = resolved.models.get("qc")
        qc_text = f"; QC will use {qc.display()}" if qc is not None else ""
        ok, what = backends.check(client, spec)
        speed = f" ({choice.speed})" if choice.speed else ""
        text = f"{choice.name}{speed}: {what}{qc_text}"
        if choice.name == active:
            report(section, ok, text + " (in use)")
        else:
            checks.append(Check(section, "ok" if ok else "note", text))
    problem = qc_family_problem(cfg)
    if problem:
        report(section, False, problem)
    return checks


def _with(cfg: Config, translator: str):
    return cfg.pipeline.model_copy(update={"translator": translator})


def problems(checks: list[Check]) -> int:
    return sum(1 for c in checks if c.level == "fail")
