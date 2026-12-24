"""The library: every series in the work folder, then its chapters, each with its status,
a cover, the translator and the run time. The page's Read, Review and Export buttons act
on the chapter picked here.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..cbz import (
    ExportError,
    ExportResult,
    export_chapters,
    export_folder,
    last_export,
    models_used,
)
from ..config import Config
from ..gui import services
from ..schema import SEVERITY_RANK, PageScript
from ..workspace import Workspace, natural_key, slug
from .jobs import JOBS_LOG, JobManager

# status -> what the library shows
STATUS_TEXT = {
    "running": "Running",
    "queued": "Queued",
    "review": "Needs review",
    "stopped": "Stopped part way",
    "done": "Done",
    "exported": "Exported",
    "new": "Not run yet",
}


@dataclass
class ChapterCard:
    series: str
    chapter: str
    status: str  # a key of STATUS_TEXT
    tickets: int = 0  # blocking tickets open while it waits for review
    pages: int = 0
    cover: str = ""  # first page: typeset if there is one, else the raw
    translator: str = ""
    run_seconds: float = 0.0  # the app's jobs on this chapter (jobs.jsonl)
    pending: str | None = None  # the stage a stopped run carries on from
    finished_at: str = ""
    export_path: str = ""

    @property
    def status_text(self) -> str:
        text = STATUS_TEXT[self.status]
        if self.status == "review":
            text += f" ({self.tickets} ticket{'s' if self.tickets != 1 else ''})"
        if self.status == "stopped" and self.pending:
            text += f", before {services.STAGE_INFO.get(self.pending, (self.pending,))[0]}"
        return text

    @property
    def run_time(self) -> str:
        return services.format_duration(self.run_seconds) if self.run_seconds else "–"


def blocking_tickets(pages: list[PageScript], fix_severity: str = "major") -> int:
    """Open tickets a reviewer must settle: at or above the fix bar, or escalated."""
    bar = SEVERITY_RANK[fix_severity]
    return sum(
        1
        for page in pages
        for t in page.tickets
        if t.status == "escalated" or (t.status == "open" and SEVERITY_RANK[t.severity] >= bar)
    )


def run_seconds(ws: Workspace) -> float:
    total = 0.0
    with contextlib.suppress(OSError):
        for line in (ws.root / JOBS_LOG).read_text(encoding="utf-8").splitlines():
            with contextlib.suppress(ValueError, TypeError, AttributeError):
                total += float(json.loads(line).get("seconds", 0))
    return total


def translator_label(cfg: Config, ws: Workspace) -> str:
    """The translator the chapter ran with: the app's choice if one was saved, else the
    model the call log shows."""
    chosen = ws.load_run_settings().get("translator") or ""
    for option in cfg.translators:
        if option.name == chosen:
            return option.display()
    return models_used(ws).get("translator", "") if ws.calls_log.exists() else chosen


def cover_path(ws: Workspace, pages: list[PageScript]) -> str:
    if not pages:
        raw = sorted((ws.root / "raw").glob("*.png"))
        return str(raw[0]) if raw else ""
    first = min(pages, key=lambda p: p.index)
    for kind in ("typeset", "clean", "raw"):
        path = services.image_path(ws, first, kind)
        if path is not None:
            return str(path)
    return ""


def _fast_cover_path(ws: Workspace) -> str:
    """Return the first available cover PNG without loading PageScript JSONs."""
    first = ws.root / "typeset" / "p001.png"
    if first.exists():
        return str(first)
    for folder in ("typeset", "clean", "raw"):
        pngs = sorted((ws.root / folder).glob("*.png"), key=natural_key)
        if pngs:
            return str(pngs[0])
    return ""


def _fast_page_count(ws: Workspace, report: dict[str, Any] | None) -> int:
    """Return page count from chapter_report.json or scripts/*.json filenames."""
    if report is not None:
        raw_pages = report.get("pages")
        if isinstance(raw_pages, int) and not isinstance(raw_pages, bool) and raw_pages > 0:
            return raw_pages
    return sum(1 for _ in (ws.root / "scripts").glob("*.json"))


def _lookup_active(
    active_map: Mapping[tuple[str, str], str] | None, series: str, chapter: str
) -> str | None:
    if not active_map or not series or not chapter:
        return None
    exact = active_map.get((series, chapter))
    if exact is not None:
        return exact
    target = (slug(series), slug(chapter))
    for (s, c), state in active_map.items():
        if s and c and (slug(s), slug(c)) == target:
            return state
    return None


def chapter_card(
    cfg: Config,
    series: str,
    chapter: str,
    manager: JobManager | None = None,
    *,
    active_override: dict[tuple[str, str], str] | None = None,
) -> ChapterCard:
    ws = Workspace(cfg.work_dir, series, chapter)
    active_map: Mapping[tuple[str, str], str] | None = (
        active_override
        if active_override is not None
        else (manager.active_chapters() if manager else None)
    )
    active = _lookup_active(active_map, series, chapter)
    report = services.load_report(ws)
    finished_at = str(report.get("finished_at", "")) if report else ""
    translator = translator_label(cfg, ws)
    seconds = run_seconds(ws)
    if active is not None:  # the checkpoint is being written: do not open it
        return ChapterCard(
            series=series,
            chapter=chapter,
            status="queued" if active == "queued" else "running",
            pages=_fast_page_count(ws, report),
            cover=_fast_cover_path(ws),
            translator=translator,
            run_seconds=seconds,
            finished_at=finished_at,
        )
    if report is not None:  # closed-chapter fast path: skip checkpoints.sqlite and scripts/*.json
        exported = last_export(ws)
        if exported and not exported.get("draft"):
            status, export_path = "exported", str(exported.get("path", ""))
        else:
            status, export_path = "done", ""
        return ChapterCard(
            series=series,
            chapter=chapter,
            status=status,
            pages=_fast_page_count(ws, report),
            cover=_fast_cover_path(ws),
            translator=translator,
            run_seconds=seconds,
            finished_at=finished_at,
            export_path=export_path,
        )
    pages = services.load_pages(ws)
    card = ChapterCard(
        series,
        chapter,
        "new",
        pages=len(pages),
        cover=cover_path(ws, pages),
        translator=translator,
        run_seconds=seconds,
    )
    pending = services.pending_stage(cfg, series, chapter) if ws.checkpoint_db.exists() else None
    if pending == "human_review":
        card.status, card.tickets = "review", blocking_tickets(pages, cfg.pipeline.fix_severity)
    elif pending is not None:
        card.status, card.pending = "stopped", pending
    return card


def library(
    cfg: Config,
    manager: JobManager | None = None,
    *,
    active_override: dict[tuple[str, str], str] | None = None,
) -> dict[str, list[ChapterCard]]:
    """Series name -> its chapters in chapter order."""
    return {
        series: [
            chapter_card(cfg, series, ch, manager, active_override=active_override)
            for ch in services.chapter_names(cfg.work_dir, series)
        ]
        for series in services.series_names(cfg.work_dir)
    }


LIBRARY_HEADERS = ["Series", "Chapter", "Status", "Pages", "Translator", "Run time", "Closed"]


def library_rows(shelves: dict[str, list[ChapterCard]]) -> list[list[str]]:
    return [
        [c.series, c.chapter, c.status_text, str(c.pages), c.translator, c.run_time, c.finished_at]
        for cards in shelves.values()
        for c in cards
    ]


def covers(shelves: dict[str, list[ChapterCard]], series: str = "") -> list[tuple[str, str]]:
    """(image, caption) for the gallery: one cover per chapter, of one series or all."""
    return [
        (c.cover, f"{c.series} · ch. {c.chapter} · {c.status_text}")
        for name, cards in shelves.items()
        if not series or name == series
        for c in cards
        if c.cover and Path(c.cover).exists()
    ]


def _format_export(result: ExportResult) -> str:
    kind = "Draft written" if result.draft else "Written"
    return f"{kind}: {result.path} ({result.pages} pages)"


def export_cbz(cfg: Config, series: str, chapter: str, draft: bool = False) -> str:
    """Pack the chapter as a CBZ (as `scanlate cbz`). Returns a sentence for the page."""
    try:
        results = export_chapters(cfg, series, [chapter], draft=draft)
    except ExportError as exc:
        return f"Not exported: {exc}"
    return _format_export(results[0])


def export_folder_msg(
    cfg: Config, series: str, chapter: str, *, draft: bool = False, out_dir: str = ""
) -> str:
    """Export the chapter as numbered images in a folder. Returns a sentence for the page."""
    try:
        result = export_folder(cfg, series, chapter, draft=draft, out_dir=out_dir)
    except ExportError as exc:
        return f"Not exported: {exc}"
    return _format_export(result)
