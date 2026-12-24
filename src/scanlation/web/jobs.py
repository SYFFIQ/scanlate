"""The job manager: pipeline work owned by the server, not by a browser tab.

A run, a queue of chapters, an approval that resumes a paused run or an editor change
that needs a model is a job. Jobs wait in one queue and one worker thread runs them in
turn, so one job uses the GPU at a time (the 10 GB card holds one model at a time anyway).
Closing the browser tab stops nothing: the page polls `JobManager.view()` with a timer
and picks the job up again when it is opened, from this device or another.

"Stop after this stage" sets a flag that the job's stage callback checks when the next
stage starts (graph.StopRun), as in the desktop app; the checkpoint is intact and a
Continue job carries on from that stage.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from ..graph import STAGES, RunResult, StopRun
from ..gui import services
from ..gui.services import STAGE_INFO, CallTail
from ..workspace import Workspace

JobState = Literal["queued", "running", "stopping", "stopped", "waiting", "done", "failed"]
FINISHED = ("stopped", "waiting", "done", "failed")
LOG_LIMIT = 2000  # lines kept per job; the oldest go first
JOBS_LOG = "jobs.jsonl"  # in the chapter folder: one line per finished job (the run time)


@dataclass
class StageRow:
    state: str = "pending"  # pending | running | done | failed | waiting | skipped
    detail: str = ""
    seconds: float = -1.0
    visits: int = 0  # QC and the fix round can run more than once


@dataclass
class Job:
    id: int
    title: str
    kind: str  # run | continue | queue | demo | approve | edit | check
    series: str
    chapter: str
    work: Callable[[JobContext], Any] = field(repr=False)
    finish: Callable[[Any], tuple[JobState, str]] | None = field(default=None, repr=False)
    tracked: bool = True  # shows the stage list (a pipeline run) or only the log
    state: JobState = "queued"
    created: float = field(default_factory=time.time)
    started: float = 0.0
    ended: float = 0.0
    stage: str | None = None
    stage_started: float = 0.0
    stages: dict[str, StageRow] = field(default_factory=lambda: {s: StageRow() for s in STAGES})
    log: list[tuple[float, str, str]] = field(default_factory=list)  # (time, text, tag)
    message: str = ""
    error: str = ""
    result: Any = None
    stop_flag: threading.Event = field(default_factory=threading.Event, repr=False)
    tail: CallTail | None = field(default=None, repr=False)
    ws: Workspace | None = field(default=None, repr=False)

    @property
    def finished(self) -> bool:
        return self.state in FINISHED

    @property
    def elapsed(self) -> float:
        if not self.started:
            return 0.0
        return (self.ended or time.time()) - self.started


class JobContext:
    """What a job's work function gets: the stage callback for run_chapter, a log, and a
    way to point the live LLM call list at a chapter."""

    def __init__(self, manager: JobManager, job: Job):
        self._manager = manager
        self.job = job

    @property
    def stop_requested(self) -> bool:
        return self.job.stop_flag.is_set()

    def on_event(self, kind: str, node: str) -> None:
        """graph.StageEvent: called from this worker thread as stages start and end."""
        if kind == "start" and self.stop_requested:
            raise StopRun(node)
        self._manager._stage_event(self.job, kind, node)

    def log(self, text: str, tag: str = "") -> None:
        self._manager._log(self.job, text, tag)

    def reset_stages(self) -> None:
        with self._manager._lock:
            self.job.stages = {s: StageRow() for s in STAGES}
            self.job.stage = None

    def watch(self, ws: Workspace) -> None:
        """Follow this chapter's LLM calls and files (a queue moves from chapter to chapter)."""
        with self._manager._lock:
            self.job.ws = ws
            self.job.tail = CallTail(ws.calls_log)
            self.job.series, self.job.chapter = ws.series, ws.chapter


def describe_run(result: Any) -> tuple[JobState, str]:
    """A finished pipeline run in one line: paused for review, or closed with its numbers."""
    if not isinstance(result, RunResult):
        return "done", "Done."
    if result.waiting:
        count = len((result.interrupt or {}).get("tickets", []))
        return "waiting", (
            f"Waiting for your review: {count} open ticket(s). Open the chapter in Review, "
            "edit any line, then approve."
        )
    report = result.report or {}
    return "done", (
        f"Chapter done: {report.get('pages', 0)} page(s), {report.get('blocks', 0)} line(s), "
        f"{report.get('qc_rounds', 0)} QC fix round(s), "
        f"{report.get('unresolved_tickets', 0)} unresolved ticket(s), "
        f"{report.get('llm_calls', 0)} LLM call(s)."
    )


class JobManager:
    """One queue, one worker thread. Thread-safe: the page's handlers call `submit`,
    `stop` and `view` from Gradio's threads while the worker runs."""

    def __init__(self, *, start: bool = True):
        self._lock = threading.RLock()
        self._wake = threading.Condition(self._lock)
        self._queue: deque[Job] = deque()
        self._jobs: dict[int, Job] = {}
        self._ids = itertools.count(1)
        self._current: Job | None = None
        self._closed = False
        self._thread: threading.Thread | None = None
        if start:
            self.start()

    # ---- control
    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="jobs", daemon=True)
            self._thread.start()

    def close(self) -> None:
        with self._wake:
            self._closed = True
            self._wake.notify_all()

    def submit(
        self,
        title: str,
        work: Callable[[JobContext], Any],
        *,
        kind: str = "run",
        series: str = "",
        chapter: str = "",
        finish: Callable[[Any], tuple[JobState, str]] | None = describe_run,
        tracked: bool = True,
        continue_from: str | None = None,
        ws: Workspace | None = None,
    ) -> Job:
        """Queue a job. ws: the chapter whose LLM calls and files the page follows (a queue
        job points it at each chapter in turn with `JobContext.watch`). continue_from: the
        stage a Continue starts at, so the stage list shows the stages before it as done."""
        if ws is not None:
            series, chapter = ws.series, ws.chapter
        job = Job(
            next(self._ids), title, kind, series, chapter, work, finish=finish, tracked=tracked
        )
        if continue_from in job.stages:
            for node in STAGES[: STAGES.index(continue_from)]:
                job.stages[node].state = "done"
        with self._wake:
            if self.busy_with(series, chapter) and series:
                raise ValueError(
                    f"{series}, chapter {chapter} already has a job queued or running."
                )
            self._jobs[job.id] = job
            self._queue.append(job)
            job.ws = ws
            ahead = len(self._queue) - 1 + (self._current is not None)
            self._log(job, f"Queued: {title}" + (f" ({ahead} job(s) ahead)" if ahead else ""))
            self._wake.notify_all()
        return job

    def stop(self, job_id: int) -> str:
        """Stop a running job after its current stage, or take a queued one off the queue."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.finished:
                return "That job is not running."
            if job.state == "queued":
                self._queue.remove(job)
                job.state, job.ended = "stopped", time.time()
                job.message = "Taken off the queue before it started."
                self._log(job, job.message)
                return job.message
            if not job.tracked:
                return "This job cannot stop part way; it ends on its own."
            job.stop_flag.set()
            job.state = "stopping"
            text = "Stop requested: the job stops when the current stage finishes."
            self._log(job, text)
            return text

    # ---- what the page shows
    def get(self, job_id: int) -> Job | None:
        return self._jobs.get(job_id)

    def jobs(self) -> list[Job]:
        """Every job of this server's life, newest first."""
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.id, reverse=True)

    def current(self) -> Job | None:
        return self._current

    def queued(self) -> list[Job]:
        with self._lock:
            return list(self._queue)

    def latest(self) -> Job | None:
        """The running job, else the newest one."""
        with self._lock:
            if self._current is not None:
                return self._current
            return max(self._jobs.values(), key=lambda j: j.id, default=None)

    def busy_with(self, series: str, chapter: str) -> Job | None:
        """The queued or running job for this chapter, if any."""
        with self._lock:
            for job in [self._current, *self._queue]:
                if job is not None and (job.series, job.chapter) == (series, chapter):
                    return job
        return None

    def active_chapters(self) -> dict[tuple[str, str], JobState]:
        with self._lock:
            out: dict[tuple[str, str], JobState] = {}
            for job in [self._current, *self._queue]:
                if job is not None and job.series:
                    out[(job.series, job.chapter)] = job.state
            return out

    def refresh(self, job: Job) -> None:
        """Read the LLM calls the job's chapter logged since the last look (the page's timer
        calls this through `view`)."""
        with self._lock:
            if job.tail is None:
                return
            for record in job.tail.read():
                self._log(job, "LLM  " + services.describe_call(record), "call")

    def wait(self, job_id: int, timeout: float = 60.0) -> Job:
        """Block until the job has finished (tests and the CLI)."""
        deadline = time.time() + timeout
        job = self._jobs[job_id]
        while not job.finished:
            if time.time() > deadline:
                raise TimeoutError(f"job {job_id} still {job.state}")
            time.sleep(0.02)
        return job

    # ---- the worker
    def _loop(self) -> None:
        while True:
            with self._wake:
                while not self._queue and not self._closed:
                    self._wake.wait()
                if self._closed:
                    return
                job = self._queue.popleft()
                self._current = job
                job.state = "running" if not job.stop_flag.is_set() else "stopping"
                job.started = time.time()
                self._log(job, f"Started: {job.title}")
            self._run(job)
            with self._lock:
                self._current = None

    def _run(self, job: Job) -> None:
        context = JobContext(self, job)
        if job.ws is not None:
            context.watch(job.ws)  # calls logged from now on, not an earlier run's
        try:
            result = job.work(context)
        except StopRun as stop:
            self.refresh(job)
            stage = STAGE_INFO.get(str(stop), (str(stop), ""))[0]
            self._end(
                job,
                "stopped",
                f"Stopped before “{stage}”. Finished stages are saved. Press Continue to carry on.",
            )
            return
        except Exception as exc:  # noqa: BLE001 - shown on the page, the server stays up
            self.refresh(job)
            with self._lock:
                where = (
                    job.stage if job.stage and job.stages[job.stage].state == "running" else None
                )
                if where:
                    job.stages[where].state, job.stages[where].detail = "failed", "failed"
                title = f" at “{STAGE_INFO[where][0]}”" if where else ""
                job.error = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
                self._log(job, job.error.rstrip(), "error")
            self._end(
                job,
                "failed",
                f"Failed{title}: {type(exc).__name__}: {exc}. Fix the cause, then press "
                "Continue to retry from that stage."
                if job.tracked
                else f"Failed: {type(exc).__name__}: {exc}",
            )
            return
        self.refresh(job)
        job.result = result
        state, message = job.finish(result) if job.finish else ("done", "Done.")
        with self._lock:
            if state == "waiting":
                job.stages["human_review"].state = "waiting"
                job.stages["human_review"].detail = "waiting for you"
            elif state == "done" and job.tracked:
                for row in job.stages.values():
                    if row.state == "pending":
                        row.state, row.detail = "skipped", "not needed"
        self._end(job, state, message)

    def _end(self, job: Job, state: JobState, message: str) -> None:
        with self._lock:
            job.state, job.message, job.ended = state, message, time.time()
            self._log(job, message, "ok" if state in ("done", "waiting") else "error")
        if job.ws is not None and job.ws.root.is_dir():
            record = {
                "job": job.kind,
                "title": job.title,
                "state": state,
                "seconds": round(job.elapsed, 1),
                "ended": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(job.ended)),
            }
            with contextlib.suppress(OSError), (job.ws.root / JOBS_LOG).open("a") as fh:
                fh.write(json.dumps(record) + "\n")

    def _stage_event(self, job: Job, kind: str, node: str) -> None:
        self.refresh(job)  # calls made before this event belong above it
        with self._lock:
            row = job.stages.get(node)
            if row is None:
                return
            title = STAGE_INFO[node][0]
            now = time.time()
            if kind == "start":
                row.visits += 1
                row.state = "running"
                row.detail = (
                    f"round {row.visits}" if node in ("qc", "fix") and row.visits > 1 else ""
                )
                job.stage, job.stage_started = node, now
                self._log(job, f"Started {title}")
            elif kind == "end":
                progress = ""
                if job.ws is not None:
                    progress = services.stage_progress(job.ws, node, job.stage_started)
                row.state = "done"
                row.seconds = now - job.stage_started
                if node == "fix":
                    row.detail = f"{row.visits} round(s)"
                elif progress:
                    row.detail = progress
                self._log(job, f"Finished {title} in {services.format_duration(row.seconds)}")
            elif kind == "error":
                row.state, row.detail = "failed", "failed"
                self._log(job, f"{title} failed", "error")

    def _log(self, job: Job, text: str, tag: str = "") -> None:
        with self._lock:
            job.log.append((time.time(), text, tag))
            if len(job.log) > LOG_LIMIT:
                del job.log[: len(job.log) - LOG_LIMIT]


# ---- what the page shows ----------------------------------------------------------------

STATE_TEXT = {
    "queued": "Queued",
    "running": "Running",
    "stopping": "Stopping after this stage",
    "stopped": "Stopped",
    "waiting": "Waiting for your review",
    "done": "Done",
    "failed": "Failed",
}
STAGE_MARK = {
    "pending": "·",
    "running": "▶",
    "done": "✓",
    "failed": "✗",
    "waiting": "⏸",
    "skipped": "–",
}


@dataclass
class JobView:
    """One job as the Run tab shows it, in plain data."""

    job_id: int
    title: str
    state: JobState
    headline: str  # "Running: Read pages (3 / 12 pages read)"
    message: str
    elapsed: str
    stages: list[list[str]]  # [mark, stage, detail, time]
    log: str
    can_stop: bool
    can_continue: bool  # stopped or failed part way: Continue carries on
    review: bool  # paused for review: offer the Review tab


def view_job(manager: JobManager, job: Job | None, log_lines: int = 400) -> JobView | None:
    if job is None:
        return None
    manager.refresh(job)
    with manager._lock:
        stages = []
        for node, row in job.stages.items():
            detail = row.detail
            if row.state == "running" and job.ws is not None:
                detail = services.stage_progress(job.ws, node, job.stage_started) or detail
            took = ""
            if row.state == "running":
                took = services.format_duration(time.time() - job.stage_started)
            elif row.seconds >= 0:
                took = services.format_duration(row.seconds)
            stages.append([STAGE_MARK[row.state], STAGE_INFO[node][0], detail, took])
        headline = STATE_TEXT[job.state]
        if job.state in ("running", "stopping") and job.stage:
            headline += f": {STAGE_INFO[job.stage][0]}"
        lines = [
            (
                ""
                if tag == "error" and "\n" in text
                else time.strftime("%H:%M:%S  ", time.localtime(when))
            )
            + text
            for when, text, tag in job.log[-log_lines:]
        ]
        return JobView(
            job_id=job.id,
            title=job.title,
            state=job.state,
            headline=headline,
            message=job.message,
            elapsed=services.format_duration(job.elapsed),
            stages=stages if job.tracked else [],
            log="\n".join(lines),
            can_stop=job.state in ("queued", "running") and (job.tracked or job.state == "queued"),
            can_continue=job.tracked and job.state in ("stopped", "failed") and job.kind != "queue",
            review=job.state == "waiting",
        )


def queue_rows(manager: JobManager) -> list[list[str]]:
    """[#, job, chapter, state, time] for the queue table, running and queued first."""
    rows = []
    for job in manager.jobs():
        where = f"{job.series}, ch. {job.chapter}" if job.series else ""
        rows.append(
            [
                str(job.id),
                job.title,
                where,
                STATE_TEXT[job.state],
                services.format_duration(job.elapsed),
            ]
        )
    order = {"running": 0, "stopping": 0, "queued": 1}
    return sorted(rows, key=lambda r: (order.get(_state_of(r[3]), 2), -int(r[0])))


def _state_of(text: str) -> str:
    return next((k for k, v in STATE_TEXT.items() if v == text), "")
