"""Everything the desktop app does that is not drawing: reading the workspace, starting
runs, reading memory. No Tkinter here, so these functions are tested without a display.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ..config import Config, qc_family_problem, resolve_models
from ..demo import write_sample_chapter
from ..deps import build_deps
from ..edit_log import Change, line_history, log_changes, read_log
from ..eval import export_lines
from ..graph import RunResult, StageEvent, apply_edits, next_stage, resume_chapter
from ..memory import Character, GlossaryEntry, SeriesMemory
from ..modes import ModeProfile, load_modes, modes_dir, resolve_run_config, series_binding
from ..run_options import (
    OPTION_KEYS,
    REVIEW_CHOICES,
    RunOptions,
    apply_run_options,
    review_policy,
    save_options,
)
from ..schema import SEVERITY_RANK, PageScript
from ..ui import get_config
from ..workspace import Workspace, natural_key, slug

# node name -> (title, who does it in a scanlation group and what happens)
STAGE_INFO: dict[str, tuple[str, str]] = {
    "raw_prep": ("Raw prep", "Raw provider: number the pages, split webtoon strips"),
    "read_pages": ("Read pages", "Page reader: find bubbles, reading order, OCR"),
    "clean": ("Clean", "Cleaner: remove the original text"),
    "reread": ("Reread flagged OCR", "OCR fallback: the vision LLM reads doubtful bubbles"),
    "sfx": ("SFX labels", "Letterer: an English word beside each sound effect (sfx: subtitle)"),
    "translate": ("Translate", "Translator: one call per page, with series memory"),
    "proofread": ("Proofread", "Proofreader: polish, fit the bubble budget"),
    "typeset": ("Typeset", "Typesetter: fit the text into each bubble"),
    "qc": ("Quality control", "QC: leftover text, overflow, glossary, LLM review"),
    "fix": ("Fix round", "Tickets go back to the agent that can fix them"),
    "human_review": ("Human review", "Waits for you when QC cannot settle a ticket"),
    "close": ("Close chapter", "Project lead: store lines, lock terms, summary"),
}

PRESET_HELP: dict[str, str] = {
    "full": "Full pipeline (B2): every agent and the QC loop.",
    "b1": "Baseline B1: one multimodal call per page. No memory, proofreader or QC.",
    "no_memory": "Ablation: empty series memory.",
    "no_image": "Ablation: the translator gets the text only, not the page image.",
    "no_proofreader": "Ablation: skip the proofreader.",
    "no_qc": "Ablation: skip QC, the fix loop and human review.",
    "bmt": "Baseline B-MT: TranslateGemma 12B, one line at a time. No image, memory or QC.",
    "same_family_qc": "Ablation: QC on the translator's own model (self-review).",
}

REVIEW_MODES: dict[str, str | None] = REVIEW_CHOICES  # label -> human_review
SCRIPTED = "scripted"  # run_settings.json "models": the chapter ran on the scripted models

IMAGE_KINDS = ("raw", "clean", "typeset", "mask")
CONFIG_TRANSLATOR = "As in the config file"
SETTINGS_PATH = Path.home() / ".scanlation" / "gui.json"


# ---- configuration -----------------------------------------------------------------------


def resolve_config(
    config_path: str,
    fake: bool,
    preset: str | None = None,
    human_review: str | None = None,
    *,
    translator: str | None = None,
    mode: str | None = None,
    series: str | None = None,
    source_lang: str | None = None,
    target_lang: str | None = None,
    options: RunOptions | None = None,
    for_run: bool = False,
) -> Config:
    """The config for a run, in layers: the YAML file (or fake models) -> the mode -> the
    series' settings -> the preset, translator, review choice, language pair and run options.
    for_run: refuse a planned mode (browsing a series of one is fine)."""
    path = config_path.strip()
    if path and not fake and not Path(path).is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    return resolve_run_config(
        get_config(path or None, fake),
        mode=mode or None,
        series=(series or "").strip() or None,
        preset=preset,
        translator=translator or None,
        human_review=human_review,
        source_lang=source_lang or None,
        target_lang=target_lang or None,
        options=options,
        fake=fake,
        modes_folder=modes_dir(path or None),
        check_ready=for_run,
    )


def chapter_config(config_path: str, fake: bool, series: str, chapter: str) -> Config:
    """The config a chapter ran with (its saved preset, review choice, translator, mode
    and run options), for Continue, Approve and the editor: an ablation is finished as
    an ablation, and a scripted run stays scripted."""
    work_dir = resolve_config(config_path, fake).work_dir
    saved = Workspace(work_dir, series, chapter).load_run_settings()
    if saved.get("models") == SCRIPTED and not fake:
        fake = True
    cfg = resolve_config(
        config_path,
        fake,
        preset=saved.get("preset"),
        human_review=review_policy(saved.get("review")),
        translator=saved.get("translator"),
        mode=saved.get("mode"),
        series=series,
        for_run=False,
    )
    return with_saved_options(cfg, series, chapter)


def mode_profiles(config_path: str) -> list[ModeProfile]:
    """The modes for the Run tab's mode bar, ready ones first."""
    return list(load_modes(modes_dir(config_path.strip() or None)).values())


def series_mode(cfg: Config, series: str) -> str | None:
    """The mode a series is bound to, or None for a new series."""
    return series_binding(cfg, series)[0] if series.strip() else None


def translator_options(cfg: Config) -> list[tuple[str, str]]:
    """(name, label) of each translator choice, after "as in the config file"."""
    return [("", CONFIG_TRANSLATOR)] + [(c.name, c.display()) for c in cfg.translators]


def qc_line(cfg: Config) -> str:
    """What QC will run on, for the line under the translator dropdown."""
    resolved = resolve_models(cfg)
    try:
        translator, qc = resolved.model_for("translator"), resolved.model_for("qc")
    except KeyError:
        return ""
    if qc.provider == "fake":
        return "QC will use the scripted stand-in (fake models)."
    if resolved.pipeline.same_family_qc:
        return f"QC will use {qc.display()}: the translator's own model (ablation)."
    problem = qc_family_problem(cfg)
    if problem:
        return problem
    return (
        f"Translator {translator.display()}; QC will use {qc.display()} "
        f"({qc.family_name()}, another model family)."
    )


def default_config_path() -> str:
    candidate = Path("config/pipeline.yaml")
    return str(candidate) if candidate.exists() else ""


def config_rows(cfg: Config, config_path: str, fake: bool) -> list[tuple[str, str]]:
    """(setting, value) rows for the Setup tab."""
    rows: list[tuple[str, str]] = [
        ("Config file", config_path or "(built-in defaults)"),
        ("Work folder", str(Path(cfg.work_dir).resolve())),
        ("Models", "fake (scripted, no GPU)" if fake else "real"),
        ("Languages", f"{cfg.pipeline.source_lang} to {cfg.pipeline.target_lang}"),
    ]
    for role, spec in cfg.models.items():
        if spec.provider == "fake":
            rows.append((f"Model: {role}", "scripted stand-in"))
            continue
        extra = ", sees the page image" if spec.vision else ", text only"
        rows.append((f"Model: {role}", f"{spec.model} at {spec.base_url}{extra}"))
    vision = cfg.vision
    rows += [
        ("Detector", vision.detector),
        ("OCR", vision.ocr),
        ("Inpainter", vision.inpainter),
        ("Device", vision.device),
        ("Text outside bubbles", vision.free_text),
        ("Fonts", ", ".join(f"{k}: {v}" for k, v in cfg.typeset.fonts.items()) or "bundled"),
        ("Max QC fix rounds", str(cfg.pipeline.max_qc_rounds)),
        ("Fix tickets from", cfg.pipeline.fix_severity),
        ("Human review", cfg.pipeline.human_review),
        ("Auto-lock terms", f"{cfg.memory.auto_lock} (seen {cfg.memory.auto_lock_min_seen}x)"),
    ]
    switches = cfg.pipeline
    on = [
        name
        for name, value in (
            ("memory", switches.use_memory),
            ("page image", switches.use_image),
            ("proofreader", switches.use_proofreader),
            ("QC", switches.use_qc),
            ("LLM QC", switches.use_llm_qc),
        )
        if value
    ]
    rows.append(("Switched on", ", ".join(on)))
    return rows


# ---- what is on disk ---------------------------------------------------------------------


def series_names(work_dir: str | Path) -> list[str]:
    """Series that have a folder in the work dir, by the name they were first run with."""
    root = Path(work_dir)
    if not root.is_dir():
        return []
    names = []
    for folder in root.iterdir():
        if not folder.is_dir() or folder.name.startswith("_"):
            continue
        names.append(_series_name(folder / "memory.sqlite") or folder.name)
    return sorted(names, key=str.lower)


def _series_name(db: Path) -> str | None:
    if not db.exists():
        return None
    try:
        conn = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            row = conn.execute("SELECT name FROM series WHERE id = 1").fetchone()
        finally:
            conn.close()
    except sqlite3.Error:
        return None
    return row[0] if row else None


def chapter_names(work_dir: str | Path, series: str) -> list[str]:
    """Chapters of a series that have files, by the name they were run with."""
    series_dir = Path(work_dir) / slug(series)
    if not series.strip() or not series_dir.is_dir():
        return []
    found: list[tuple[Path, str]] = []
    for folder in series_dir.iterdir():
        if not (folder / "scripts").is_dir() and not (folder / "raw").is_dir():
            continue
        name = folder.name
        first = next(iter(sorted((folder / "scripts").glob("*.json"))), None)
        if first is not None:
            with contextlib.suppress(OSError, ValueError):
                name = str(json.loads(first.read_text(encoding="utf-8")).get("chapter") or name)
        found.append((folder, name))
    found.sort(key=lambda item: natural_key(item[0]))
    return [name for _, name in found]


def snapshots(work_dir: str | Path, series: str) -> list[Path]:
    folder = Path(work_dir) / slug(series) / "snapshots"
    if not series.strip() or not folder.is_dir():
        return []
    return sorted(folder.glob("after_*.sqlite"), key=natural_key)


def load_pages(ws: Workspace) -> list[PageScript]:
    """Page scripts of a chapter. A script that cannot be read (half written) is skipped."""
    pages = []
    for page_id in ws.page_ids():
        try:
            pages.append(ws.load(page_id))
        except (OSError, ValueError):
            continue
    return pages


def load_report(ws: Workspace) -> dict[str, Any] | None:
    try:
        return json.loads(ws.report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def image_path(ws: Workspace, page: PageScript, kind: str) -> Path | None:
    rel = page.images.get(kind)
    if not rel:
        return None
    path = ws.root / rel
    return path if path.exists() else None


def pending_stage(cfg: Config, series: str, chapter: str) -> str | None:
    """Stage an unfinished run of this chapter would do next ("human_review" = waiting for
    a reviewer). Creates nothing on disk for a chapter that was never run."""
    ws = Workspace(cfg.work_dir, series, chapter)
    if not ws.root.is_dir() or not ws.checkpoint_db.exists():
        return None
    # Only the checkpoint is read here, so open the series in its own mode: the Library lists
    # every series, and a manhwa series must not fail because the app is in manga mode.
    bound = series_mode(cfg, series)
    if bound and bound != cfg.mode:
        cfg = cfg.model_copy(update={"mode": bound})
    deps = build_deps(cfg, series, chapter)
    try:
        return next_stage(deps)
    finally:
        deps.close()


@dataclass
class ChapterView:
    """Everything the tabs show about the selected chapter."""

    cfg: Config
    series: str
    chapter: str
    ws: Workspace
    pages: list[PageScript] = field(default_factory=list)
    report: dict[str, Any] | None = None
    pending: str | None = None

    @property
    def exists(self) -> bool:
        return bool(self.pages)

    @property
    def waiting_for_review(self) -> bool:
        return self.pending == "human_review"


def load_chapter(cfg: Config, series: str, chapter: str, check_pending: bool = True) -> ChapterView:
    """check_pending=False skips the look at the checkpoint database, which a running
    chapter's worker thread is writing to."""
    ws = Workspace(cfg.work_dir, series, chapter)
    view = ChapterView(cfg, series, chapter, ws)
    if series.strip() and chapter.strip() and ws.root.is_dir():
        view.pages = load_pages(ws)
        view.report = load_report(ws)
        if check_pending:
            view.pending = pending_stage(cfg, series, chapter)
    return view


# ---- starting work -----------------------------------------------------------------------


def stage_uploads(cfg: Config, series: str, chapter: str, files: list[str]) -> str:
    """Copy hand-picked page files into one folder the pipeline can read."""
    dest = Path(cfg.work_dir) / "_uploads" / slug(series) / slug(chapter)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for item in sorted((Path(f) for f in files), key=natural_key):
        shutil.copy(item, dest / item.name)
    return str(dest)


def write_demo_raws(cfg: Config) -> Path:
    """Two synthetic manga pages (with OCR ground truth) for the no-GPU demo."""
    return write_sample_chapter(Path(cfg.work_dir) / "_demo_raws")


def save_run_settings(
    ws: Workspace,
    preset: str,
    review: str,
    translator: str | None = None,
    mode: str | None = None,
    sfx: str | None = None,
    options: RunOptions | None = None,
) -> None:
    """Remember how a chapter was started, so Continue and Approve after a restart of the
    app use the same preset, translator, mode and run options (an ablation must also be
    closed as an ablation). Options not given here are removed so an earlier run's are not
    reused. sfx: the SFX subtitles box (phase 7)."""
    ws.save_run_settings(preset=preset, review=review, translator=translator, mode=mode)
    merged = replace(
        options or RunOptions(),
        sfx=(sfx or None) if sfx is not None else (options.sfx if options is not None else None),
    )
    save_options(ws, merged, keys=tuple(k for k in OPTION_KEYS if k != "review"))


def with_saved_options(cfg: Config, series: str, chapter: str) -> Config:
    """The config with the run options the chapter was started with (`scanlate run
    --temperature ...`), for Continue and Approve. The review menu keeps its own choice."""
    saved = Workspace(cfg.work_dir, series, chapter).load_run_settings()
    return apply_run_options(cfg, replace(RunOptions.from_saved(saved), review=None))


def load_run_settings(ws: Workspace) -> dict[str, str]:
    return ws.load_run_settings()


@dataclass
class ReviewOutcome:
    closed: bool  # True: a paused run was approved and the chapter closed
    edits: int
    touched: list[str]
    result: RunResult | None = None

    @property
    def message(self) -> str:
        if self.closed:
            return f"Approved with {self.edits} edit(s). Chapter closed."
        if self.touched:
            return f"Re-typeset {len(self.touched)} page(s)."
        return "No changes."


def submit_review(
    cfg: Config,
    series: str,
    chapter: str,
    edits: dict[str, dict[str, str]],
    on_event: StageEvent | None = None,
) -> ReviewOutcome:
    """Approve a run that waits for review (with the edits), or, if nothing is waiting,
    apply the edits and re-typeset the pages they touch."""
    count = sum(len(v) for v in edits.values())
    waiting = pending_stage(cfg, series, chapter) == "human_review"
    if waiting:
        decision = {"action": "edit" if edits else "approve", "edits": edits}
        cfg = with_saved_options(cfg, series, chapter)
        result = resume_chapter(cfg, series, chapter, decision, on_event=on_event)
        return ReviewOutcome(True, count, [], result)
    if not edits:
        return ReviewOutcome(False, 0, [])
    deps = build_deps(cfg, series, chapter)
    try:
        return ReviewOutcome(False, count, apply_edits(deps, edits))
    finally:
        deps.close()


def retranslate_line(
    cfg: Config, series: str, chapter: str, page_id: str, block_id: str, source: str
) -> str:
    """Store a person's correction of a line's source text, then ask the translator for that
    line again. Returns the new translation (the Review tab holds it as an edit)."""
    from ..agents import translator

    deps = build_deps(cfg, series, chapter)
    try:
        page = deps.ws.load(page_id)
        block = page.block(block_id)
        if block is None:
            raise KeyError(f"No line {block_id} on {page_id}")
        source = source.strip()
        if source != block.source_text:
            change = Change(page_id, block_id, block.source_text, source, "source_text")
            log_changes(deps.ws, [change], "review")  # the edit log keeps the OCR's read
            block.source_text = source
            block.read_flags = [] if source else ["ocr_empty", "needs_human"]
            block.read_log.append("person: corrected")
            block.ocr_engine = "person"
            deps.ws.save(page)
        text = translator.retranslate_line(deps, page, block_id)
        deps.release_llms()
        return text
    finally:
        deps.close()


# ---- the edit log (edit_log.py) -----------------------------------------------------------


EDIT_WHERE = {
    "pause": "at the review pause",
    "after": "after the run",
    "review": "in Review",
    "editor": "in the editor",
}
EDIT_WHAT = {"source_text": "source text", "box": "box", "kind": "kind", "lettering": "lettering"}


def edit_log_rows(ws: Workspace) -> list[tuple[str, str, str, str, str, str]]:
    """(time, line, what, old, new, when) for every change a person made to the chapter,
    oldest first, and one row for each answered review pause."""
    rows = []
    for event in read_log(ws):
        if event.get("event") == "approve":
            count = event.get("edits", 0)
            rows.append((event.get("time", ""), "", "approved", "", f"{count} edit(s)", ""))
            continue
        what = EDIT_WHAT.get(event.get("field", ""), "translation")
        rows.append(
            (
                event.get("time", ""),
                f"{event.get('page_id')}/{event.get('block_id')}",
                what,
                event.get("old", ""),
                event.get("new", ""),
                EDIT_WHERE.get(event.get("where", ""), event.get("where", "")),
            )
        )
    return rows


def edit_history(ws: Workspace, page_id: str, block_id: str) -> list[tuple[str, str, str]]:
    """(time, old, new) of each change to one line, for the editor's line history."""
    return [
        (e.get("time", ""), e.get("old", ""), e.get("new", ""))
        for e in line_history(ws, page_id, block_id)
    ]


def read_status(block: Any) -> str:
    """The Review tab's "Read" column: how far the reader chain went for this line."""
    if block.skip:
        return ""
    if not block.source_text.strip():
        return "unread"
    if block.ocr_engine == "person":
        return "by hand"
    if block.read_flags:
        return "check"
    reads = [e for e in block.read_log if not e.startswith("detected by")]
    if len(reads) > 1:
        return block.ocr_engine or "fallback"
    return ""


# ---- "Risky lines only" (phase 6 review list) ----------------------------------------------

# What a read flag means, for the list (reader/checks.py sets them).
READ_FLAG_TEXT = {
    "ocr_empty": "nothing was read",
    "no_source_script": "no character of the source language",
    "repeated_char": "one character repeated",
    "length_mismatch": "the text does not fit the box's size",
    "needs_human": "a person must type it",
}
RISK_TICKET, RISK_READ, RISK_NOTE = 0, 1, 2  # most urgent first: what the list shows first


@dataclass(frozen=True)
class RiskyLine:
    """A line the "Risky lines only" list shows: why, and where it is in reading order."""

    page_id: str
    block_id: str | None  # None: a ticket about the whole page
    position: tuple[int, int]  # (page index, line order); a page ticket comes first
    level: int  # RISK_TICKET, RISK_READ or RISK_NOTE: the most urgent reason
    reasons: tuple[str, ...]

    @property
    def label(self) -> str:
        return f"{self.page_id}/{self.block_id}" if self.block_id else self.page_id


def risky_lines(pages: list[PageScript], fix_severity: str = "major") -> list[RiskyLine]:
    """The lines a reviewer should look at, in reading order: open tickets at or above
    `fix_severity` (and escalated ones: released with a known problem), OCR flags, and
    minor QC notes. Text left in the art is never listed."""
    bar = SEVERITY_RANK[fix_severity]
    out: list[RiskyLine] = []
    for index, page in enumerate(sorted(pages, key=lambda p: p.index)):
        by_block: dict[str | None, list[tuple[int, str]]] = {}
        typeset = {b.id for b in page.blocks if not b.skip}
        skipped = {b.id for b in page.blocks if b.skip}
        for ticket in page.tickets:
            if ticket.status not in ("open", "escalated"):
                continue
            if ticket.block_id in skipped:
                continue  # a ticket on text left in the art
            blocking = SEVERITY_RANK[ticket.severity] >= bar or ticket.status == "escalated"
            # a ticket on no line, or on an id the page lacks, is about the whole page
            where = ticket.block_id if ticket.block_id in typeset else None
            kind = f"{ticket.severity} {ticket.category}"
            if ticket.status == "escalated":
                kind = f"escalated {ticket.category}"
            reason = f"{kind}: {ticket.message}" if blocking else f"note, {kind}: {ticket.message}"
            by_block.setdefault(where, []).append((RISK_TICKET if blocking else RISK_NOTE, reason))
        for block in page.blocks:
            if block.skip or not block.read_flags:
                continue
            flags = ", ".join(READ_FLAG_TEXT.get(f, f) for f in block.read_flags)
            by_block.setdefault(block.id, []).append((RISK_READ, f"OCR: {flags}"))
        orders = {b.id: b.order for b in page.blocks}
        for block_id, found in by_block.items():
            found.sort(key=lambda item: item[0])
            position = (index, orders.get(block_id, -1) if block_id else -1)
            reasons = tuple(reason for _, reason in found)
            out.append(RiskyLine(page.page_id, block_id, position, found[0][0], reasons))
    return sorted(out, key=lambda line: line.position)


def line_position(pages: list[PageScript], page_id: str, block_id: str | None) -> tuple[int, int]:
    """Where a line is in reading order, in the terms of RiskyLine.position."""
    for index, page in enumerate(sorted(pages, key=lambda p: p.index)):
        if page.page_id == page_id:
            block = page.block(block_id) if block_id else None
            return (index, block.order if block else -1)
    return (-1, -1)


def step_risky(lines: list[RiskyLine], here: tuple[int, int] | None, step: int) -> RiskyLine | None:
    """The next (step 1) or previous (step -1) risky line from the line at `here` (a
    position; None: from the start), wrapping round at either end. The line at `here` need
    not be risky itself: the reviewer may have clicked any line."""
    if not lines:
        return None
    if here is None:
        return lines[0] if step > 0 else lines[-1]
    if step > 0:
        return next((line for line in lines if line.position > here), lines[0])
    return next((line for line in reversed(lines) if line.position < here), lines[-1])


def risky_summary(lines: list[RiskyLine]) -> str:
    """'5 risky lines: 2 with tickets, 2 with OCR flags, 1 with notes only'."""
    if not lines:
        return "No risky lines."
    levels = Counter(line.level for line in lines)
    parts = [
        f"{levels[level]} {what}"
        for level, what in (
            (RISK_TICKET, "with tickets"),
            (RISK_READ, "with OCR flags"),
            (RISK_NOTE, "with notes only"),
        )
        if levels[level]
    ]
    return f"{len(lines)} risky line(s): " + ", ".join(parts)


# ---- live progress -----------------------------------------------------------------------


class CallTail:
    """Reads the LLM calls that were appended to calls.jsonl since the last look."""

    def __init__(self, path: Path):
        self.path = path
        self.offset = path.stat().st_size if path.exists() else 0
        self._partial = b""

    def read(self) -> list[dict[str, Any]]:
        try:
            size = self.path.stat().st_size
        except OSError:
            return []
        if size < self.offset:  # the file was replaced
            self.offset, self._partial = 0, b""
        if size == self.offset:
            return []
        with self.path.open("rb") as fh:
            fh.seek(self.offset)
            data = fh.read()
        self.offset += len(data)
        *lines, self._partial = (self._partial + data).split(b"\n")
        records = []
        for line in lines:
            with contextlib.suppress(ValueError):
                record = json.loads(line.decode("utf-8"))
                if isinstance(record, dict):
                    records.append(record)
        return records


def describe_call(record: dict[str, Any]) -> str:
    parts = [str(record.get("role", "?")), str(record.get("model", "?"))]
    if record.get("tag"):
        parts.append(str(record["tag"]))
    parts.append(f"{float(record.get('latency_s', 0)):.1f} s")
    tokens = int(record.get("prompt_tokens", 0)) + int(record.get("completion_tokens", 0))
    if tokens:
        parts.append(f"{tokens} tokens")
    if not record.get("ok", True):
        parts.append("reply was not valid JSON, asking again")
    return "  ·  ".join(parts)


_PROGRESS_FILES = {
    "raw_prep": ("raw", "*.png", "prepared"),
    "read_pages": ("scripts", "*.json", "read"),
    "clean": ("clean", "*.png", "cleaned"),
    "translate": ("scripts", "*.json", "translated"),
    "proofread": ("scripts", "*.json", "proofread"),
    "typeset": ("typeset", "*.png", "typeset"),
    "qc": ("scripts", "*.json", "checked"),
}


def _fresh(folder: Path, pattern: str, since: float) -> int:
    count = 0
    for path in folder.glob(pattern):
        with contextlib.suppress(OSError):
            count += int(path.stat().st_mtime >= since)
    return count


def stage_progress(ws: Workspace, stage: str, since: float) -> str:
    """Pages a running stage has finished so far, judged by the files it has written since
    `since` (time.time() when the stage started)."""
    spec = _PROGRESS_FILES.get(stage)
    if spec is None:
        return ""
    sub, pattern, verb = spec
    done = _fresh(ws.root / sub, pattern, since)
    total = sum(1 for _ in (ws.root / "raw").glob("*.png"))
    if stage == "raw_prep" or not total:
        return f"{done} page(s) {verb}" if done else ""
    return f"{min(done, total)} / {total} pages {verb}"


# ---- series memory -----------------------------------------------------------------------


@dataclass
class MemoryView:
    glossary: list[GlossaryEntry] = field(default_factory=list)
    characters: list[Character] = field(default_factory=list)
    summaries: list[tuple[str, str]] = field(default_factory=list)
    approved_lines: int = 0
    consistency: tuple[int, int] = (0, 0)
    exists: bool = False


def memory_db(cfg: Config, series: str) -> Path:
    return Workspace(cfg.work_dir, series, "_").memory_db


def load_memory(cfg: Config, series: str) -> MemoryView:
    db = memory_db(cfg, series)
    if not series.strip() or not db.exists():
        return MemoryView()
    memory = SeriesMemory(db)
    try:
        return MemoryView(
            glossary=memory.glossary(),
            characters=memory.characters(),
            summaries=memory.recent_summaries(10_000),
            approved_lines=len(memory.lines()),
            consistency=memory.name_consistency(),
            exists=True,
        )
    finally:
        memory.close()


def _open_memory(cfg: Config, series: str) -> SeriesMemory:
    db = memory_db(cfg, series)
    if not series.strip() or not db.exists():
        raise ValueError("This series has no memory yet. Run a chapter first.")
    return SeriesMemory(db)


def lock_term(cfg: Config, series: str, term: str, translation: str) -> str:
    """Lock (or change) a term. Returns a message that lists approved lines to fix."""
    term, translation = term.strip(), translation.strip()
    if not term or not translation:
        raise ValueError("Enter both the term and its translation.")
    memory = _open_memory(cfg, series)
    try:
        stale = memory.change_locked_term(term, translation)
    finally:
        memory.close()
    message = f"Locked {term} = {translation}."
    if stale:
        where = ", ".join(f"ch {c} {p}/{b}" for c, p, b in stale)
        message += f" Approved lines that still use the old form: {where}"
    return message


def edit_character(
    cfg: Config,
    series: str,
    name: str,
    *,
    new_name: str | None = None,
    source_name: str | None = None,
    speech_style: str | None = None,
    notes: str | None = None,
) -> str:
    """Edit or rename a character in series memory. Returns a status message."""
    memory = _open_memory(cfg, series)
    try:
        outcome = memory.edit_character(
            name,
            new_name=new_name,
            source_name=source_name,
            speech_style=speech_style,
            notes=notes,
        )
    finally:
        memory.close()
    target = (new_name or "").strip() or name.strip()
    if outcome == "missing":
        return f"Character '{name.strip()}' not found."
    if outcome == "merged":
        return f"Character '{name.strip()}' merged into '{target}'."
    return f"Character '{target}' changed."


def delete_character(cfg: Config, series: str, name: str) -> bool:
    """Remove a character from series memory. Returns True if one was deleted."""
    memory = _open_memory(cfg, series)
    try:
        return memory.delete_character(name)
    finally:
        memory.close()


# ---- evaluation and odds and ends ----------------------------------------------------------


def export_chapter(ws: Workspace, out: str | Path) -> int:
    """Write a chapter's lines to JSONL (same format as `scanlate export`)."""
    rows = export_lines(ws)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def format_duration(seconds: float) -> str:
    seconds = int(seconds)
    if seconds >= 3600:
        return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def open_path(path: str | Path) -> None:
    """Open a file or folder in the system's file manager / default app."""
    target = str(Path(path).resolve())
    if sys.platform == "win32":
        os.startfile(target)  # noqa: S606 - opening a path the user chose
    elif sys.platform == "darwin":
        subprocess.Popen(["open", target])
    else:
        subprocess.Popen(["xdg-open", target])


def load_settings() -> dict[str, Any]:
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_settings(settings: dict[str, Any]) -> None:
    with contextlib.suppress(OSError):
        SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS_PATH.write_text(json.dumps(settings, indent=2), encoding="utf-8")
