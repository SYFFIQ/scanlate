"""Chapter queue: the chapters of a folder, run one after another in chapter order.

Series memory builds up chapter by chapter (glossary locks, approved lines, summaries), so
the order matters. A chapter that pauses for review does not stop the queue (decided
2 Dec): later chapters run, and the paused ones are listed at the end for review. Their
lines reach series memory only when they are approved, so a later chapter misses them.
`stop_at_pause` stops at the first pause instead.

A chapter that already closed is kept, and one still waiting for review is left waiting,
so running a queue again picks up where it stopped. `rerun` runs closed chapters again.

A plan file (`save_plan`, `load_plan`) holds the chapter list as JSON, so the numbers read
from the names can be fixed, and credit or ad pages left out, before the run:

    {"series": "Gachia", "chapters": [
        {"chapter": "12", "source": "raws/Gachia c012.cbz", "skip": ["credits.png"]}]}
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .chapters import STAGE_DIR, ChapterSource, describe, stage_pages
from .config import Config
from .run_options import RunOptions, save_options
from .workspace import Workspace

Runner = Callable[..., Any]  # graph.run_chapter, or a stand-in in tests


@dataclass
class QueueItem:
    source: ChapterSource
    status: str  # "closed" | "paused" | "kept" | "waiting" | "failed" | "stopped" | "not run"
    report: dict[str, Any] = field(default_factory=dict)
    error: str = ""


def save_plan(path: str | Path, series: str, chapters: list[ChapterSource]) -> Path:
    path = Path(path)
    data = {"series": series, "chapters": [c.to_dict() for c in chapters]}
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_plan(path: str | Path) -> list[ChapterSource]:
    """The chapters of a plan file, in the order written. Each entry needs "source"; its
    "chapter", "volume", "title" and "skip" replace what the name says."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    chapters = []
    for entry in data.get("chapters", []):
        source = Path(entry["source"])
        if not source.is_absolute():
            source = path.parent / source
        chapter = describe(source)
        chapter.chapter = str(entry.get("chapter") or chapter.chapter)
        chapter.volume = str(entry.get("volume") or chapter.volume)
        chapter.title = str(entry.get("title") or chapter.title)
        chapter.skip = list(entry.get("skip") or [])
        chapter.numbered = True
        chapters.append(chapter)
    return chapters


def check_plan(chapters: list[ChapterSource]) -> list[str]:
    """Problems that would make the run wrong: a chapter id used twice, a page to skip
    that the chapter does not have."""
    problems = []
    seen: dict[str, Path] = {}
    for c in chapters:
        if c.chapter in seen:
            problems.append(f"chapter {c.chapter}: both {seen[c.chapter].name} and {c.path.name}")
        seen[c.chapter] = c.path
        missing = [p for p in c.skip if p not in c.pages]
        if missing:
            problems.append(f"chapter {c.chapter}: no page named {', '.join(missing)}")
    return problems


def preview(chapters: list[ChapterSource]) -> str:
    rows = []
    for c in chapters:
        flag = "" if c.numbered else "   <- no number in the name: check it"
        skipped = f", {len(c.skip)} left out" if c.skip else ""
        volume = f"vol {c.volume:<3}" if c.volume else " " * 7
        rows.append(
            f"  {c.chapter:>6}  {volume} {len(c.pages):>3} pages{skipped}  {c.path.name}{flag}"
        )
    return "\n".join(rows)


def _is_waiting(cfg: Config, series: str, chapter: str) -> bool:
    from .deps import build_deps
    from .graph import pending_review

    deps = build_deps(cfg, series, chapter)
    try:
        return pending_review(deps)
    finally:
        deps.close()


def run_queue(
    cfg: Config,
    series: str,
    chapters: list[ChapterSource],
    *,
    preset: str | None = None,
    options: RunOptions | None = None,
    stop_at_pause: bool = False,
    rerun: bool = False,
    log: Callable[[str], None] = print,
    runner: Runner | None = None,
) -> list[QueueItem]:
    """Run each chapter in turn. `cfg` is the run's config (mode, translator and preset
    already applied); `preset` and the run `options` are only recorded with each chapter,
    for `scanlate resume`.
    Stops at a failure, since later chapters would miss that chapter's memory."""
    from .graph import StopRun

    if runner is None:
        from .graph import run_chapter

        runner = run_chapter
    items: list[QueueItem] = []
    stopped = False
    for source in chapters:
        ws = Workspace(cfg.work_dir, series, source.chapter)
        if stopped:
            items.append(QueueItem(source, "not run"))
            continue
        if ws.report_path.exists() and not rerun:
            log(f"Chapter {source.chapter}: closed before, kept")
            report = json.loads(ws.report_path.read_text(encoding="utf-8"))
            items.append(QueueItem(source, "kept", report))
            continue
        if not rerun and ws.checkpoint_db.exists() and _is_waiting(cfg, series, source.chapter):
            log(f"Chapter {source.chapter}: still waiting for review, left as it is")
            items.append(QueueItem(source, "waiting"))
            continue
        log(f"Chapter {source.chapter}: running {source.path.name}")
        started = time.time()
        try:
            ws.root.mkdir(parents=True, exist_ok=True)
            pages = stage_pages(source.path, ws.root / STAGE_DIR, source.skip)
            ws.save_run_settings(
                preset=preset or "full",
                translator=cfg.pipeline.translator or "",
                mode=cfg.mode,
                source=source.name,
                volume=source.volume or None,
            )
            save_options(ws, options or RunOptions())
            result = runner(cfg, series, source.chapter, str(pages))
        except StopRun as stop:  # the app's "Stop after this stage": not a failure
            log(f"Chapter {source.chapter}: stopped before {stop}; later chapters not run")
            items.append(QueueItem(source, "stopped", error=f"stopped before {stop}"))
            stopped = True
            continue
        except Exception as exc:  # report it, keep what finished, stop before later chapters
            log(f"Chapter {source.chapter}: FAILED ({type(exc).__name__}: {exc})")
            items.append(QueueItem(source, "failed", error=f"{type(exc).__name__}: {exc}"))
            stopped = True
            continue
        seconds = round(time.time() - started)
        if result.waiting:
            tickets = len((result.interrupt or {}).get("tickets", []))
            log(f"Chapter {source.chapter}: paused for review ({tickets} ticket(s)), {seconds} s")
            items.append(QueueItem(source, "paused"))
            stopped = stop_at_pause
        else:
            log(f"Chapter {source.chapter}: closed, {seconds} s")
            items.append(QueueItem(source, "closed", result.report or {}))
    write_queue_report(cfg, series, items)
    return items


def write_queue_report(cfg: Config, series: str, items: list[QueueItem]) -> Path:
    path = Workspace(cfg.work_dir, series, "_").series_dir / "queue_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "series": series,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "chapters": [
            {
                "chapter": i.source.chapter,
                "source": str(i.source.path),
                "status": i.status,
                "unresolved_tickets": i.report.get("unresolved_tickets"),
                "error": i.error,
            }
            for i in items
        ],
    }
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
