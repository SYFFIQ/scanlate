"""B0 baseline: manga-image-translator (zyddnys) on the same pages as the pipeline.

B0 is the off-the-shelf tool the FYP compares against: detection, OCR, a single
translator and rendering, with no memory, no page image for the translator and no QC.
It runs as a subprocess from its own clone and Python environment (it needs Python 3.12
and its own pinned packages), then its output is imported as a normal chapter
(`<chapter>-b0`), so `scanlate judge --vs`, `scanlate mantra`, the blind A/B tab and
`scanlate ablate --presets full,b0` all work on it unchanged.

How it is run, from its `manga_translator/args.py` and `mode/local.py` (main branch):

    python -m manga_translator local -i IN -o OUT --config-file b0_config.json
        --save-text-file F --overwrite [--use-gpu] --batch-size 2 --batch-concurrent
        --ignore-errors

- Translator, target language, detector, OCR and so on are only settable in the JSON
  config; the command line has no --translator or --target-lang.
- `--save-text-file` makes batch mode append `<image stem>_translations.txt` next to
  each INPUT image (its file name is never used: the path comes from a parameter the
  command line does not set). Its serial mode (batch size 1) writes nothing.
  `--batch-concurrent` keeps translation page by page, as in serial mode.
- D52 (4 Dec, clone at `89d7a8e`): the general flags go AFTER `local` and its own
  arguments. Its `__main__` parses the command line, then parses the leftover
  arguments again with the general parser and lets that result win, so general flags
  written before `local` were reset to their defaults: batch size 1, no GPU, no
  --ignore-errors. And never `--save-text`: its core also reads that flag as
  "translate one page, write the translations as JSON and exit", so the first run
  stopped after page 1 ("Don't continue if --save-text is used").
- The text file holds, per region: `text:` (its OCR), `trans:` (its translation) and one
  `coords:` line per text line, the four corners flattened (x1, y1, ..., x4, y4).

The pages are the pipeline's own prepared raws (same upscaling and webtoon splitting,
same page ids), so B0 and the full system are compared page for page.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from PIL import Image

from .config import Config
from .schema import BBox, PageScript, TextBlock
from .workspace import Workspace

# pipeline.target_lang -> manga-image-translator's language code
LANG_CODES = {
    "en": "ENG",
    "ja": "JPN",
    "ko": "KOR",
    "zh": "CHS",
    "zh-tw": "CHT",
    "fr": "FRA",
    "de": "DEU",
    "es": "ESP",
    "it": "ITA",
    "pt": "PTB",
    "ru": "RUS",
    "vi": "VIN",
    "th": "THA",
    "id": "IND",
}
# Its translators that only read Japanese.
JAPANESE_ONLY = {"sugoi", "jparacrawl", "jparacrawl_big"}

TEXT_SUFFIX = "_translations.txt"
# The value --save-text-file needs; the tool writes one file per page instead (D52).
SAVE_TEXT_FILE = "b0_save_text.txt"
SUFFIX = "-b0"

# (command, working folder, log file) -> exit code
Runner = Callable[[list[str], Path, Path], int]


class B0Error(RuntimeError):
    """B0 could not run or produced nothing usable; the message says what to check."""


@dataclass
class Region:
    text: str = ""
    translation: str = ""
    points: list[tuple[float, float]] = field(default_factory=list)

    def bbox(self, width: int, height: int) -> BBox | None:
        if not self.points:
            return None
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        box = BBox(x1=int(min(xs)), y1=int(min(ys)), x2=int(round(max(xs))), y2=int(round(max(ys))))
        box = box.clip(width, height) if width and height else box
        return box if box.area > 0 else None


# ---- reading its text file ---------------------------------------------------------------

_HEADER = re.compile(r"^\[(.+\.(?:png|jpe?g|webp|bmp|gif|tiff?))\]$", re.IGNORECASE)
_REGION = re.compile(r"^-- \d+ --$")
_FIELD = re.compile(r"^(color|text|trans|coords):(.*)$")
_NUMPY = re.compile(r"np\.\w+\(([^()]*)\)")  # numpy 2 prints list items as np.int32(12)
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def parse_coords(value: str) -> list[tuple[float, float]]:
    numbers = [float(n) for n in _NUMBER.findall(_NUMPY.sub(r"\1", value))]
    return list(zip(numbers[0::2], numbers[1::2], strict=False))


def parse_text_file(text: str) -> list[Region]:
    """Regions from one `<stem>_translations.txt`. The file is appended to, so if the page
    was translated more than once only the last `[path]` section is kept."""
    sections: list[list[Region]] = []
    current: Region | None = None
    last_field = ""
    for raw in text.splitlines():
        line = raw.rstrip("\r")
        if _HEADER.match(line.strip()):
            sections.append([])
            current, last_field = None, ""
            continue
        if _REGION.match(line.strip()):
            if not sections:
                sections.append([])
            current, last_field = Region(), ""
            sections[-1].append(current)
            continue
        if current is None:
            continue
        match = _FIELD.match(line)
        if match:
            name, value = match.group(1), match.group(2)
            if name == "text":
                current.text = value.strip()
            elif name == "trans":
                current.translation = value.strip()
            elif name == "coords":
                current.points.extend(parse_coords(value))
            last_field = name
        elif line.strip() and last_field in ("text", "trans"):
            # a line break inside the text or translation
            if last_field == "text":
                current.text += "\n" + line.strip()
            else:
                current.translation += "\n" + line.strip()
    return sections[-1] if sections else []


# ---- running it ---------------------------------------------------------------------------


def target_code(cfg: Config) -> str:
    if cfg.b0.target_lang:
        return cfg.b0.target_lang
    lang = cfg.pipeline.target_lang.lower()
    if lang not in LANG_CODES:
        raise B0Error(
            f"No manga-image-translator code known for target_lang '{lang}'. "
            "Set b0.target_lang (for example ENG) in the config."
        )
    return LANG_CODES[lang]


def mit_config(cfg: Config) -> dict[str, Any]:
    """Its JSON config: b0.settings, with the translator and target language set."""
    data = json.loads(json.dumps(cfg.b0.settings))  # deep copy, JSON types only
    translator = data.get("translator")
    translator = dict(translator) if isinstance(translator, dict) else {}
    translator["translator"] = cfg.b0.translator
    translator["target_lang"] = target_code(cfg)
    data["translator"] = translator
    return data


def build_command(cfg: Config, in_dir: Path, out_dir: Path, config_path: Path) -> list[str]:
    b0 = cfg.b0
    general = ["--use-gpu"] if b0.use_gpu else []
    general += ["--batch-size", str(max(2, b0.batch_size)), "--batch-concurrent", "--ignore-errors"]
    return [
        b0.python,
        "-m",
        "manga_translator",
        "local",
        "-i",
        str(in_dir.resolve()),
        "-o",
        str(out_dir.resolve()),
        "--config-file",
        str(config_path.resolve()),
        "--save-text-file",  # D52: not --save-text, which stops after one page
        str((in_dir / SAVE_TEXT_FILE).resolve()),
        "--overwrite",
        *general,  # D52: after `local`, or its second parse resets them to defaults
    ]


def subprocess_runner(timeout_s: float) -> Runner:
    def run(command: list[str], cwd: Path, log_path: Path) -> int:
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
        with log_path.open("w", encoding="utf-8") as log:
            log.write("$ " + subprocess.list2cmdline(command) + "\n\n")
            log.flush()
            try:
                done = subprocess.run(
                    command,
                    cwd=cwd,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    timeout=timeout_s,
                    check=False,
                )
            except FileNotFoundError as exc:
                raise B0Error(
                    f"Cannot start {command[0]}: set b0.python to the Python of the "
                    "manga-image-translator environment."
                ) from exc
            except subprocess.TimeoutExpired as exc:
                raise B0Error(f"manga-image-translator took longer than {timeout_s} s") from exc
        return done.returncode

    return run


def check_setup(cfg: Config) -> list[str]:
    """What stops B0 from running, as messages (empty when it looks ready)."""
    problems = []
    repo = cfg.b0.repo
    if not repo:
        problems.append(
            "b0.repo is not set: point it at a manga-image-translator clone (config/pipeline.yaml)."
        )
    elif not (Path(repo) / "manga_translator").is_dir():
        problems.append(f"b0.repo: no manga_translator package in {repo}")
    python = cfg.b0.python
    if not (Path(python).exists() or shutil.which(python)):
        problems.append(f"b0.python: cannot find {python}")
    return problems


def warnings(cfg: Config) -> list[str]:
    out = []
    if cfg.b0.translator in JAPANESE_ONLY and cfg.pipeline.source_lang != "ja":
        out.append(
            f"b0.translator {cfg.b0.translator} reads Japanese only but source_lang is "
            f"{cfg.pipeline.source_lang}: use m2m100_hf or nllb for B0."
        )
    return out


# ---- the chapter -------------------------------------------------------------------------


def prepare_pages(cfg: Config, ws: Workspace, input_dir: str | Path) -> list[str]:
    """The pipeline's raw prep (upscale, webtoon split) into `<chapter>-b0/raw`."""
    from .agents import raw_prep
    from .deps import Deps
    from .vision import build_upscaler

    ws.ensure()
    upscaler = build_upscaler(cfg)
    try:
        prep = SimpleNamespace(cfg=cfg, ws=ws, upscaler=upscaler)
        return raw_prep.run(cast(Deps, prep), input_dir)
    finally:
        if upscaler is not None:
            upscaler.close()  # free the GPU before manga-image-translator loads


def import_page(
    cfg: Config, ws: Workspace, series: str, page_id: str, index: int, regions: list[Region]
) -> PageScript:
    raw = ws.image_path("raw", page_id)
    with Image.open(raw) as img:
        width, height = img.size
    images = {"raw": ws.rel(raw)}
    typeset = ws.image_path("typeset", page_id)
    if typeset.exists():
        images["typeset"] = ws.rel(typeset)
    blocks = []
    for region in regions:
        box = region.bbox(width, height)
        if box is None:
            continue
        number = len(blocks) + 1
        blocks.append(
            TextBlock(
                id=f"b{number:02d}",
                order=number,
                bbox=box,
                source_text=region.text,
                draft=region.translation,
                translation=region.translation,
            )
        )
    return PageScript(
        page_id=page_id,
        series=series,
        chapter=ws.chapter,
        index=index,
        source_lang=cfg.pipeline.source_lang,
        target_lang=cfg.pipeline.target_lang,
        width=width,
        height=height,
        images=images,
        blocks=blocks,
        status="done",
    )


def run_b0(
    cfg: Config,
    series: str,
    chapter: str,
    input_dir: str | Path,
    *,
    force: bool = False,
    runner: Runner | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run B0 on a chapter folder as chapter `chapter` (callers add the `-b0` suffix).
    Returns the chapter report; a finished run is kept unless `force`."""
    ws = Workspace(cfg.work_dir, series, chapter)
    if ws.report_path.exists() and not force:
        log(f"b0: kept the finished run in {ws.root}")
        return json.loads(ws.report_path.read_text("utf-8"))
    problems = check_setup(cfg) if runner is None else []
    if problems:
        raise B0Error("\n".join(problems))
    for warning in warnings(cfg):
        log(f"Warning: {warning}")
    if ws.root.exists():
        shutil.rmtree(ws.root)  # a half-finished run: start clean
    page_ids = prepare_pages(cfg, ws, input_dir)

    # Its input is a copy of the pages: --save-text-file writes next to the input images.
    in_dir = ws.root / "b0_input"
    in_dir.mkdir(parents=True, exist_ok=True)
    for page_id in page_ids:
        shutil.copyfile(ws.image_path("raw", page_id), in_dir / f"{page_id}.png")
    config_path = ws.root / "b0_config.json"
    config_path.write_text(json.dumps(mit_config(cfg), indent=2, ensure_ascii=False), "utf-8")
    command = build_command(cfg, in_dir, ws.root / "typeset", config_path)
    log_path = ws.root / "b0.log"
    log(f"b0: running manga-image-translator on {len(page_ids)} pages (log: {log_path})")
    run = runner or subprocess_runner(cfg.b0.timeout_s)
    started = time.perf_counter()
    code = run(command, Path(cfg.b0.repo or "."), log_path)
    seconds = round(time.perf_counter() - started, 1)
    if code != 0:
        raise B0Error(f"manga-image-translator exited with code {code}; see {log_path}")

    missing_images, without_text = [], []
    total = 0
    for index, page_id in enumerate(page_ids):
        text_file = in_dir / f"{page_id}{TEXT_SUFFIX}"
        if text_file.exists():
            regions = parse_text_file(text_file.read_text(encoding="utf-8"))
        else:
            regions = []
            without_text.append(page_id)
        page = import_page(cfg, ws, series, page_id, index, regions)
        if "typeset" not in page.images:
            missing_images.append(page_id)
        total += len(page.blocks)
        ws.save(page)
    if page_ids and len(missing_images) == len(page_ids):
        raise B0Error(f"manga-image-translator wrote no pages to {ws.root / 'typeset'}")
    if page_ids and len(without_text) == len(page_ids):
        raise B0Error(
            f"No {TEXT_SUFFIX} files in {in_dir}: its --save-text output is missing, so "
            f"there is nothing to score. See {log_path}."
        )
    text_dir = ws.root / "b0_text"
    text_dir.mkdir(exist_ok=True)
    for text_file in in_dir.glob(f"*{TEXT_SUFFIX}"):
        shutil.move(str(text_file), text_dir / text_file.name)
    shutil.rmtree(in_dir, ignore_errors=True)

    report = {
        "series": series,
        "chapter": chapter,
        "system": "b0",
        "translator": cfg.b0.translator,
        "target_lang": target_code(cfg),
        "pages": len(page_ids),
        "blocks": total,
        "seconds": seconds,
        "pages_without_text": without_text,
        "pages_without_image": missing_images,
        "command": command,
    }
    ws.report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf-8")
    log(f"b0: {len(page_ids)} pages, {total} lines in {seconds} s")
    return report
