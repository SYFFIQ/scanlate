"""Background work for the desktop app.

Tkinter may only be touched from the thread that created it, and a chapter run takes
minutes. So the pipeline runs in a worker thread and hands every UI update back through a
queue that the main thread drains on a timer.
"""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from collections.abc import Callable
from typing import Any

from ..workspace import slug

POLL_MS = 60


class JobRunner:
    """One exclusive "pipeline" job at a time, plus any number of small side jobs."""

    def __init__(self, root: tk.Misc):
        self._root = root
        self._queue: queue.Queue[Callable[[], None]] = queue.Queue()
        self._listeners: list[Callable[[], None]] = []
        self._lock = threading.Lock()
        self.name = ""  # what the exclusive job is doing, "" when idle
        self.active_series = ""
        self.active_chapter = ""
        self._closed = False
        self._after_id: str | None = None
        self._pump()

    @property
    def busy(self) -> bool:
        return bool(self.name)

    def set_active(self, series: str, chapter: str) -> None:
        """Record which chapter the exclusive job owns; notify listeners if it changed."""
        with self._lock:
            changed = (series, chapter) != (self.active_series, self.active_chapter)
            self.active_series = series
            self.active_chapter = chapter
            closed = self._closed
        if not changed or closed:
            return
        if threading.current_thread() is threading.main_thread():
            self._notify()
        else:
            self.post(self._notify)

    def is_active(self, series: str, chapter: str = "") -> bool:
        """Whether the running pipeline job owns this chapter (or series when chapter is empty)."""
        with self._lock:
            if not self.busy or not self.active_series or not series:
                return False
            if slug(self.active_series) != slug(series):
                return False
            if chapter:
                return bool(self.active_chapter) and slug(self.active_chapter) == slug(chapter)
            return True

    def active_map(self) -> dict[tuple[str, str], str]:
        """Active chapter map for `web.library.library(..., active_override=...)`."""
        with self._lock:
            if self.busy and self.active_series and self.active_chapter:
                return {(self.active_series, self.active_chapter): "running"}
            return {}

    def on_change(self, listener: Callable[[], None]) -> None:
        """Call `listener` on the main thread whenever a pipeline job starts or ends."""
        self._listeners.append(listener)

    def post(self, fn: Callable[..., None], *args: Any) -> None:
        """Run fn(*args) on the main thread. Safe to call from a worker thread."""
        with self._lock:
            if self._closed:
                return
        self._queue.put(lambda: fn(*args))

    def start(
        self,
        name: str,
        work: Callable[[], Any],
        done: Callable[[Any], None],
        failed: Callable[[BaseException], None],
        *,
        series: str = "",
        chapter: str = "",
    ) -> bool:
        """Start the exclusive pipeline job. Returns False if one is already running."""
        with self._lock:
            if self.busy:
                return False
            self.name = name
            self.active_series = series
            self.active_chapter = chapter
        self._notify()

        def finish(callback: Callable[[Any], None], value: Any) -> None:
            with self._lock:
                self.name = ""
                self.active_series = ""
                self.active_chapter = ""
            self._notify()
            callback(value)

        self._spawn(work, lambda r: finish(done, r), lambda e: finish(failed, e))
        return True

    def side(
        self,
        work: Callable[[], Any],
        done: Callable[[Any], None],
        failed: Callable[[BaseException], None],
    ) -> None:
        """Run a short task (setup checks, scoring) without blocking the window."""
        self._spawn(work, done, failed)

    def close(self) -> None:
        """Stop polling. Call before the window is destroyed."""
        with self._lock:
            self._closed = True
        if self._after_id is not None:
            self._root.after_cancel(self._after_id)
            self._after_id = None

    # ---- internals
    def _spawn(
        self,
        work: Callable[[], Any],
        done: Callable[[Any], None],
        failed: Callable[[BaseException], None],
    ) -> None:
        def target() -> None:
            try:
                result = work()
            except BaseException as exc:  # noqa: BLE001 - reported to the user by `failed`
                self.post(failed, exc)
            else:
                self.post(done, result)

        threading.Thread(target=target, daemon=True).start()

    def _notify(self) -> None:
        for listener in list(self._listeners):
            listener()

    def _pump(self) -> None:
        if self._closed:
            return
        try:
            while not self._closed:
                try:
                    task = self._queue.get_nowait()
                except queue.Empty:
                    break
                task()
        finally:  # keep polling even if one UI callback raised
            if not self._closed:
                self._after_id = self._root.after(POLL_MS, self._pump)
