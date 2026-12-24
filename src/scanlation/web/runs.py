"""Starting pipeline work from the app: each function checks its input, then queues a job
on the server's `JobManager` and returns it at once. Errors a person can fix (no series
name, a folder that is not there) raise `ValueError` with a sentence to show.

Same steps as the desktop app's Run tab (gui/run_tab.py), so a chapter started here can be
continued or approved there and from the command line.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..chapter_queue import QueueItem, run_queue
from ..chapters import (
    ARCHIVE_EXTS,
    STAGE_DIR,
    ChapterSource,
    InputPlan,
    find_chapters,
    inspect_input,
    stage_pages,
)
from ..config import Config
from ..graph import RunResult, StageEvent, run_chapter
from ..gui import services
from ..mode_hint import advice as mode_advice_text
from ..modes import ModeProfile
from ..run_options import RunOptions
from ..workspace import IMAGE_EXTS, Workspace
from .jobs import Job, JobContext, JobManager, JobState


@dataclass
class AppSettings:
    """What every tab shares: the config file and whether to use the scripted models.
    One per server: the app is for one person, maybe on two devices."""

    config_path: str = ""
    fake: bool = False

    def config(
        self,
        *,
        preset: str | None = None,
        review: str | None = None,
        translator: str | None = None,
        mode: str | None = None,
        series: str | None = None,
        source_lang: str | None = None,
        target_lang: str | None = None,
        for_run: bool = False,
    ) -> Config:
        return services.resolve_config(
            self.config_path,
            self.fake,
            preset,
            services.REVIEW_MODES.get(review or "") if review else None,
            translator=translator,
            mode=mode,
            series=series,
            source_lang=source_lang,
            target_lang=target_lang,
            for_run=for_run,
        )


SCRIPTED = services.SCRIPTED  # run_settings.json "models": the chapter ran on the scripted models


def remember_models(ws: Workspace, fake: bool) -> None:
    if fake:
        ws.save_run_settings(models=SCRIPTED)
    else:
        ws.forget_run_settings("models")


def chapter_config(settings: AppSettings, series: str, chapter: str) -> Config:
    """The config a chapter ran with (its saved preset, review choice, translator and
    mode), for Continue, Approve and the editor: an ablation is finished as an ablation."""
    return services.chapter_config(settings.config_path, settings.fake, series, chapter)


def _names(series: str, chapter: str) -> tuple[str, str]:
    series, chapter = series.strip(), chapter.strip()
    if not series or not chapter:
        raise ValueError("Enter a series name and a chapter first.")
    return series, chapter


def _input(cfg: Config, series: str, chapter: str, source: str, uploads: list[str]) -> Any:
    """A callable that puts the chapter's pages in one folder and returns it: uploaded
    images, one uploaded CBZ, or a folder or CBZ on this computer."""
    uploads = [u for u in uploads or [] if u]
    if uploads:
        archives = [u for u in uploads if Path(u).suffix.lower() in ARCHIVE_EXTS]
        images = [u for u in uploads if Path(u).suffix.lower() in IMAGE_EXTS]
        if archives and (images or len(archives) > 1):
            raise ValueError("Upload page images or one CBZ file, not both.")
        if archives:
            ws = Workspace(cfg.work_dir, series, chapter)
            return lambda: str(stage_pages(archives[0], ws.root / STAGE_DIR))
        if not images:
            raise ValueError("None of the uploaded files is a page image or a CBZ file.")
        return lambda: services.stage_uploads(cfg, series, chapter, images)
    path = Path(source.strip().strip('"'))
    if not source.strip():
        raise ValueError("Give the folder or CBZ file with the raw pages, or upload them.")
    if path.is_dir():
        return lambda: str(path)
    if path.is_file() and path.suffix.lower() in ARCHIVE_EXTS:
        ws = Workspace(cfg.work_dir, series, chapter)
        return lambda: str(stage_pages(path, ws.root / STAGE_DIR))
    raise ValueError(f"Not a folder or a CBZ file: {source.strip()}")


def start_run(
    manager: JobManager,
    settings: AppSettings,
    series: str,
    chapter: str,
    *,
    source: str = "",
    uploads: list[str] | None = None,
    preset: str = "full",
    review: str = "",
    translator: str = "",
    mode: str = "",
    source_lang: str | None = None,
    target_lang: str | None = None,
    memory_pin: str = "",
    rerun: bool = False,
    sfx: bool = False,
) -> Job:
    """Run one chapter from its raw pages. A chapter that already has results needs
    rerun=True: the run replaces its cleaned and typeset pages and its script. sfx: SFX
    subtitles (phase 7) for this run."""
    series, chapter = _names(series, chapter)
    cfg = settings.config(
        preset=preset,
        review=review,
        translator=translator,
        mode=mode,
        series=series,
        source_lang=source_lang,
        target_lang=target_lang,
        for_run=True,
    )
    if sfx:
        cfg.sfx.mode = "subtitle"
    ws = Workspace(cfg.work_dir, series, chapter)
    if ws.page_ids() and not rerun:
        raise ValueError(
            f"{series}, chapter {chapter} already has results. Tick “Run it again” to start "
            "from the raw pages; that replaces the cleaned and typeset pages and the script."
        )
    pages = _input(cfg, series, chapter, source, uploads or [])
    name = Path(source.strip()).name if source.strip() else ""

    def work(ctx: JobContext) -> RunResult:
        input_dir = pages()
        ws.root.mkdir(parents=True, exist_ok=True)
        services.save_run_settings(
            ws,
            preset,
            review or _default_review(),
            translator=translator or None,
            mode=cfg.mode,
            sfx="subtitle" if sfx else None,
        )
        remember_models(ws, settings.fake)
        if name:
            ws.save_run_settings(source=name)
        return run_chapter(
            cfg,
            series,
            chapter,
            input_dir,
            memory_db=memory_pin or None,
            on_event=ctx.on_event,
        )

    return manager.submit(f"Run chapter {chapter} of {series}", work, kind="run", ws=ws)


def _default_review() -> str:
    return next(iter(services.REVIEW_MODES))


def continue_run(manager: JobManager, settings: AppSettings, series: str, chapter: str) -> Job:
    """Carry on a run that stopped or failed, from the stage it had not finished."""
    series, chapter = _names(series, chapter)
    cfg = chapter_config(settings, series, chapter)
    pending = services.pending_stage(cfg, series, chapter)
    if pending is None:
        raise ValueError(f"{series}, chapter {chapter} has no unfinished run to continue.")
    if pending == "human_review":
        raise ValueError("This chapter is waiting for review: approve it on the Review tab.")
    cfg = services.with_saved_options(cfg, series, chapter)
    ws = Workspace(cfg.work_dir, series, chapter)

    def work(ctx: JobContext) -> RunResult:
        return run_chapter(
            cfg, series, chapter, "", continue_after_crash=True, on_event=ctx.on_event
        )

    return manager.submit(
        f"Continue chapter {chapter} of {series}",
        work,
        kind="continue",
        ws=ws,
        continue_from=pending,
    )


def run_demo(manager: JobManager, settings: AppSettings) -> Job:
    """The whole pipeline on two synthetic pages with the scripted models."""
    demo = AppSettings(settings.config_path, fake=True)
    cfg = demo.config(preset="full", for_run=True)
    raws = services.write_demo_raws(cfg)
    ws = Workspace(cfg.work_dir, "Demo Series", "1")

    def work(ctx: JobContext) -> RunResult:
        ws.root.mkdir(parents=True, exist_ok=True)
        services.save_run_settings(ws, "full", _default_review(), mode=cfg.mode)
        remember_models(ws, True)
        return run_chapter(cfg, "Demo Series", "1", str(raws), on_event=ctx.on_event)

    return manager.submit("Run the demo", work, kind="demo", ws=ws)


def queue_folder(
    manager: JobManager,
    settings: AppSettings,
    series: str,
    folder: str,
    *,
    preset: str = "full",
    review: str = "",
    translator: str = "",
    mode: str = "",
    source_lang: str | None = None,
    target_lang: str | None = None,
    stop_at_pause: bool = False,
    rerun: bool = False,
    sfx: bool = False,
    chapters: list[ChapterSource] | None = None,
) -> Job:
    """Run every chapter in a folder (CBZ files or folders of pages) in chapter order, as
    `scanlate queue` does. Chapters closed before are kept unless rerun=True; one that waits
    for review is left waiting. A failure or a stop ends the queue: later chapters need its
    memory."""
    series = series.strip()
    if not series:
        raise ValueError("Enter a series name first.")
    if chapters is None:
        path = Path(folder.strip().strip('"'))
        if not path.is_dir():
            raise ValueError(f"Folder not found: {folder.strip()}")
        chapters = find_chapters(path)
    if not chapters:
        raise ValueError("No chapters found: the folder needs CBZ files or folders of pages.")
    cfg = settings.config(
        preset=preset,
        review=review,
        translator=translator,
        mode=mode,
        series=series,
        source_lang=source_lang,
        target_lang=target_lang,
        for_run=True,
    )
    if sfx:
        cfg.sfx.mode = "subtitle"
    options = RunOptions(sfx="subtitle" if sfx else None)

    def work(ctx: JobContext) -> list[QueueItem]:
        def runner(cfg: Config, series: str, chapter: str, input_dir: str, **_: Any) -> RunResult:
            ws = Workspace(cfg.work_dir, series, chapter)
            ctx.watch(ws)
            remember_models(ws, settings.fake)
            ctx.reset_stages()  # each chapter of the queue starts its own stage list
            on_event: StageEvent = ctx.on_event
            return run_chapter(cfg, series, chapter, input_dir, on_event=on_event)

        return run_queue(
            cfg,
            series,
            chapters,
            preset=preset,
            options=options,
            stop_at_pause=stop_at_pause,
            rerun=rerun,
            log=ctx.log,
            runner=runner,
        )

    return manager.submit(
        f"Queue of {len(chapters)} chapter(s) of {series}",
        work,
        kind="queue",
        series=series,
        chapter="(queue)",
        finish=describe_queue,
    )


def describe_queue(items: Any) -> tuple[JobState, str]:
    counts: dict[str, int] = {}
    for item in items or []:
        counts[item.status] = counts.get(item.status, 0) + 1
    text = ", ".join(f"{n} {status}" for status, n in counts.items()) or "nothing to run"
    failed = counts.get("failed", 0) or counts.get("stopped", 0)
    state: JobState = "failed" if failed else ("waiting" if counts.get("paused") else "done")
    return state, f"Queue finished: {text}."


def approve(
    manager: JobManager,
    settings: AppSettings,
    series: str,
    chapter: str,
    edits: dict[str, dict[str, str]],
) -> Job:
    """Answer the review pause with these edits (the chapter closes), or, on a chapter
    that is not waiting, apply the edits and re-typeset the pages they touch."""
    series, chapter = _names(series, chapter)
    cfg = chapter_config(settings, series, chapter)
    ws = Workspace(cfg.work_dir, series, chapter)
    waiting = services.pending_stage(cfg, series, chapter) == "human_review"

    def work(ctx: JobContext) -> services.ReviewOutcome:
        return services.submit_review(cfg, series, chapter, edits, on_event=ctx.on_event)

    def finish(outcome: Any) -> tuple[JobState, str]:
        if outcome.result is not None and outcome.result.waiting:
            return "waiting", "Still waiting for review: the run paused again."
        return "done", outcome.message

    title = (
        f"Approve chapter {chapter} of {series}" if waiting else f"Apply edits to chapter {chapter}"
    )
    return manager.submit(
        title,
        work,
        kind="approve",
        ws=ws,
        finish=finish,
        continue_from="human_review" if waiting else None,
        tracked=waiting,
    )


@dataclass
class RunPreview:
    """What the Run tab shows for the chosen folder, archive, or uploaded files."""

    kind: str
    summary: str
    rows: list[list[str]]
    suggested_series: str
    suggested_chapter: str
    is_multi: bool
    advice: str


_PLAN_STATUS = {
    "new": "New",
    "done": "Done (skip)",
    "review": "Needs review",
    "stopped": "Stopped",
    "running": "Running",
}


def _plan_summary(plan: InputPlan) -> str:
    if plan.kind == "series_folder":
        text = f"Series folder detected: {len(plan.chapters)} chapter(s)."
    elif plan.kind == "single_chapter_folder" and plan.chapters:
        item = plan.chapters[0]
        text = f"Single chapter folder: {len(item.source.pages)} page(s)."
        if item.status != "new":
            text += f" Status: {_PLAN_STATUS.get(item.status, item.status)}."
    elif plan.kind == "single_archive" and plan.chapters:
        item = plan.chapters[0]
        text = f"Archive: {item.source.path.name} ({len(item.source.pages)} page(s))."
        if item.status != "new":
            text += f" Status: {_PLAN_STATUS.get(item.status, item.status)}."
    elif plan.kind == "image_files":
        text = f"{len(plan.files)} image file(s) selected."
    else:
        text = plan.error
    if plan.warnings:
        text = f"{text} Warning: {'; '.join(plan.warnings)}" if text else "; ".join(plan.warnings)
    return text


def preview_input(
    cfg: Config,
    source: str,
    uploads: list[str] | None,
    *,
    current_series: str,
    auto_series: str,
    mode: str,
    profiles: list[ModeProfile],
    active_chapters: Iterable[tuple[str, str]] | None = None,
    skip_checkpoints: bool = False,
) -> tuple[RunPreview, str, str]:
    """Inspect Run tab input without clobbering a manually typed series name.

    Returns ``(preview, next_series, next_auto_series)``.
    """
    clean_uploads = [u for u in (uploads or []) if u]
    cleaned_source = (source or "").strip().strip('"')
    if not cleaned_source and not clean_uploads:
        return (
            RunPreview("empty", "", [], "", "1", False, ""),
            current_series,
            auto_series,
        )

    archives = [u for u in clean_uploads if Path(u).suffix.lower() in ARCHIVE_EXTS]
    images = [u for u in clean_uploads if Path(u).suffix.lower() in IMAGE_EXTS]
    if clean_uploads and archives and (images or len(archives) > 1):
        return (
            RunPreview(
                "empty",
                "Upload page images or one CBZ file, not both.",
                [],
                "",
                "1",
                False,
                "",
            ),
            current_series,
            auto_series,
        )

    is_auto = not current_series.strip() or current_series.strip() == auto_series
    series_override = "" if is_auto else current_series.strip()
    if clean_uploads and len(archives) == 1 and not images:
        plan = inspect_input(
            source=archives[0],
            work_dir=cfg.work_dir,
            series_override=series_override,
            active_chapters=active_chapters,
            skip_checkpoints=skip_checkpoints,
        )
    elif clean_uploads:
        plan = inspect_input(
            files=images,
            work_dir=cfg.work_dir,
            series_override=series_override,
            active_chapters=active_chapters,
            skip_checkpoints=skip_checkpoints,
        )
    else:
        plan = inspect_input(
            source=cleaned_source,
            work_dir=cfg.work_dir,
            series_override=series_override,
            active_chapters=active_chapters,
            skip_checkpoints=skip_checkpoints,
        )

    if plan.kind == "empty":
        next_series, next_auto = current_series, auto_series
    elif is_auto:
        next_series = plan.suggested_series
        next_auto = plan.suggested_series
    else:
        next_series, next_auto = current_series, ""

    ready = {p.name: p.ready for p in profiles}
    hint = plan.mode_hint
    advice = mode_advice_text(hint, mode, ready=ready.get(hint.mode, False) if hint else True)
    rows = [
        [
            item.source.chapter,
            item.source.path.name,
            str(len(item.source.pages)),
            _PLAN_STATUS.get(item.status, item.status),
        ]
        for item in plan.chapters
    ]
    preview = RunPreview(
        kind=plan.kind,
        summary=_plan_summary(plan),
        rows=rows,
        suggested_series=plan.suggested_series,
        suggested_chapter=plan.suggested_chapter,
        is_multi=plan.kind == "series_folder" and len(plan.chapters) > 1,
        advice=advice,
    )
    return preview, next_series, next_auto


def dispatch_run(
    manager: JobManager,
    settings: AppSettings,
    series: str,
    chapter: str,
    *,
    source: str = "",
    uploads: list[str] | None = None,
    preset: str = "full",
    review: str = "",
    translator: str = "",
    mode: str = "",
    source_lang: str | None = None,
    target_lang: str | None = None,
    memory_pin: str = "",
    rerun: bool = False,
    sfx: bool = False,
    stop_at_pause: bool = False,
) -> Job:
    """Inspect input and dispatch ``queue_folder`` for a series folder, else ``start_run``."""
    clean_uploads = [u for u in (uploads or []) if u]
    cleaned_source = (source or "").strip().strip('"')
    if not clean_uploads and cleaned_source:
        plan = inspect_input(source=cleaned_source)
        if plan.kind == "series_folder":
            return queue_folder(
                manager,
                settings,
                series,
                cleaned_source,
                preset=preset,
                review=review,
                translator=translator,
                mode=mode,
                source_lang=source_lang,
                target_lang=target_lang,
                stop_at_pause=stop_at_pause,
                rerun=rerun,
                sfx=sfx,
            )
    return start_run(
        manager,
        settings,
        series,
        chapter,
        source=source,
        uploads=clean_uploads,
        preset=preset,
        review=review,
        translator=translator,
        mode=mode,
        source_lang=source_lang,
        target_lang=target_lang,
        memory_pin=memory_pin,
        rerun=rerun,
        sfx=sfx,
    )


def can_continue_target(settings: AppSettings, series: str, chapter: str) -> bool:
    """True when a stopped or failed chapter on disk can be continued."""
    series, chapter = (series or "").strip(), (chapter or "").strip()
    if not series or not chapter:
        return False
    cfg = chapter_config(settings, series, chapter)
    pending = services.pending_stage(cfg, series, chapter)
    return pending is not None and pending != "human_review"
