"""Run tab: start a chapter or series queue and watch the agents work stage by stage."""

from __future__ import annotations

import math
import threading
import time
import tkinter as tk
import traceback
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import TYPE_CHECKING, Any

from .. import chapters, mode_hint
from ..chapter_queue import QueueItem, check_plan, run_queue
from ..chapters import InputPlan
from ..config import PRESETS, Config
from ..graph import STAGES, RunResult, StageEvent, StopRun, run_chapter
from ..memory import SeriesMemory
from ..modes import ModeProfile
from ..run_options import RunOptions
from ..workspace import Workspace
from . import services, theme
from .services import STAGE_INFO, ChapterView
from .widgets import IMAGE_TYPES, ScrollFrame, auto_wrap, fill_table, make_table, readonly_text

if TYPE_CHECKING:
    from .app import App

LIVE_MEMORY = "Live series memory"
TICK_MS = 500
ARCHIVE_TYPES = [("Comic archives", "*.cbz *.zip"), ("All files", "*.*")]
THINKING_CHOICES = ("default", "on", "off")


class StageRow:
    """One line of the stage list: status icon, name, what it does, progress, time."""

    def __init__(self, parent: ttk.Frame, row: int, node: str):
        title, description = STAGE_INFO[node]
        self.node = node
        self.state = "pending"
        self.runs = 0
        self.seconds = 0.0
        self.icon = tk.Canvas(
            parent,
            width=theme.px(22),
            height=theme.px(22),
            background=theme.SURFACE,
            highlightthickness=0,
        )
        self.icon.grid(row=row, column=0, padx=(14, 10), pady=5)
        self.title = ttk.Label(parent, text=title, style="CardBold.TLabel")
        self.title.grid(row=row, column=1, sticky="w")
        self.description = ttk.Label(parent, text=description, style="CardMuted.TLabel")
        self.description.grid(row=row, column=2, sticky="w", padx=(12, 12))
        self.detail = ttk.Label(parent, text="", style="Card.TLabel")
        self.detail.grid(row=row, column=3, sticky="e", padx=(0, 14))
        self.time = ttk.Label(parent, text="", style="CardMuted.TLabel", width=7, anchor="e")
        self.time.grid(row=row, column=4, sticky="e", padx=(0, 16))
        self.set("pending")

    def set(self, state: str, detail: str | None = None) -> None:
        self.state = state
        if detail is not None:
            self.detail.configure(text=detail)
        self.title.configure(
            foreground=theme.MUTED if state in ("pending", "skipped") else theme.INK
        )
        self._draw()

    def reset(self) -> None:
        self.runs, self.seconds = 0, 0.0
        self.time.configure(text="")
        self.set("pending", "")

    def show_time(self, seconds: float) -> None:
        self.time.configure(text=services.format_duration(seconds) if seconds >= 0 else "")

    def _draw(self) -> None:
        c = self.icon
        c.delete("all")
        box = (3, 3, 19, 19)
        if self.state == "pending":
            c.create_oval(*box, outline=theme.LINE, width=2)
        elif self.state == "skipped":
            c.create_line(7, 11, 15, 11, fill=theme.LINE, width=2)
        elif self.state == "running":
            c.create_oval(*box, outline=theme.ACCENT, width=2)
            c.create_oval(8, 8, 14, 14, fill=theme.ACCENT, outline=theme.ACCENT)
        elif self.state == "done":
            c.create_oval(*box, fill=theme.OK, outline=theme.OK)
            c.create_line([7, 11, 10, 14, 15, 8], fill="#FFFFFF", width=2, capstyle="round")
        elif self.state == "waiting":
            c.create_oval(*box, fill=theme.WARN, outline=theme.WARN)
            c.create_line(9, 7, 9, 15, fill="#FFFFFF", width=2)
            c.create_line(13, 7, 13, 15, fill="#FFFFFF", width=2)
        elif self.state == "failed":
            c.create_oval(*box, fill=theme.DANGER, outline=theme.DANGER)
            c.create_line(8, 8, 14, 14, fill="#FFFFFF", width=2)
            c.create_line(14, 8, 8, 14, fill="#FFFFFF", width=2)
        if theme.SCALE != 1.0:
            c.scale("all", 0, 0, theme.SCALE, theme.SCALE)


class RunTab(ttk.Frame):
    def __init__(self, master: tk.Misc, app: App):
        super().__init__(master, padding=14)
        self.app = app
        self.view: ChapterView | None = None
        self.files: list[str] = []
        self.plan: InputPlan | None = None

        self.target_series_var = tk.StringVar(value="")
        self.target_chapter_var = tk.StringVar(value="1")
        self.existing_series_var = tk.StringVar(value="")
        self.input_var = tk.StringVar(value=app.settings.get("input", ""))
        self.files_var = tk.StringVar()
        self.input_advice_var = tk.StringVar()

        self.stop_at_pause_var = tk.BooleanVar(value=False)
        self.rerun_queue_var = tk.BooleanVar(value=False)

        self.preset_var = tk.StringVar(value="full")
        self.preset_help = tk.StringVar(value=services.PRESET_HELP["full"])
        self.mode_var = tk.StringVar(value="manga")
        self.mode_note = tk.StringVar()
        self.lang_pair_var = tk.StringVar(value="")
        self.translator_var = tk.StringVar(value=services.CONFIG_TRANSLATOR)
        self.qc_note = tk.StringVar()
        self._translators: dict[str, str] = {services.CONFIG_TRANSLATOR: ""}  # label -> name
        self.mode_buttons: dict[str, ttk.Radiobutton] = {}
        self._profiles: dict[str, ModeProfile] = {}

        self.review_var = tk.StringVar(value=next(iter(services.REVIEW_MODES)))
        self.sfx_var = tk.BooleanVar(value=False)
        self.temp_var = tk.StringVar(value="")
        self.thinking_var = tk.StringVar(value="default")
        self.qc_rounds_var = tk.StringVar(value="")
        self.context_len_var = tk.StringVar(value="")
        self._advanced_open = False

        self.memory_var = tk.StringVar(value=LIVE_MEMORY)
        self.error_var = tk.StringVar()
        self.banner_title = tk.StringVar(value="Ready")
        self.banner_text = tk.StringVar()
        self.queue_banner_var = tk.StringVar()
        self.elapsed_var = tk.StringVar()

        self._stop = threading.Event()
        self._tracking: dict[str, Any] | None = None
        self._shown: tuple[str, str] | None = None  # chapter the stage list describes
        self._tick_id: str | None = None
        self._target_after_id: str | None = None
        self._inspect_after_id: str | None = None
        self._snapshot_paths: dict[str, Path] = {}
        self._target_pending: str | None = None
        self._updating_target = False
        self._series_manual = False
        self._chapter_manual = False
        self._auto_series = ""
        self._auto_chapter = "1"
        self._queue_status_series: str | None = None
        self._last_inspected: tuple[str, tuple[str, ...]] | None = None

        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        self._build_form().grid(row=0, column=0, sticky="nsw", padx=(0, 16))
        self._build_progress().grid(row=0, column=1, sticky="nsew")

        self.input_var.trace_add("write", lambda *_: self._input_typed())
        self.target_series_var.trace_add("write", lambda *_: self._target_edited("series"))
        self.target_chapter_var.trace_add("write", lambda *_: self._target_edited("chapter"))
        self.rerun_queue_var.trace_add("write", lambda *_: self._rerun_queue_toggled())

    # ---- layout
    def _build_form(self) -> ScrollFrame:
        # the form scrolls, so its bottom (the demo) is reachable on a short screen (D41)
        self.form = ScrollFrame(self)
        form = self.form.inner
        form.columnconfigure(0, weight=1)
        row = 0

        def add(widget: tk.Widget, pady: tuple[int, int] = (0, 0)) -> int:
            nonlocal row
            widget.grid(row=row, column=0, sticky="ew", pady=pady)
            current = row
            row += 1
            return current

        # Target section (decoupled from header browsing)
        add(ttk.Label(form, text="Target", style="Heading.TLabel"))
        series_row = ttk.Frame(form)
        series_row.columnconfigure(1, weight=1)
        ttk.Label(series_row, text="Series").grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.target_series_entry = ttk.Entry(series_row, textvariable=self.target_series_var)
        self.target_series_entry.grid(row=0, column=1, sticky="ew")
        ttk.Button(series_row, text="New", command=self.new_target).grid(
            row=0, column=2, padx=(6, 0)
        )
        add(series_row, (4, 4))

        existing_row = ttk.Frame(form)
        existing_row.columnconfigure(1, weight=1)
        ttk.Label(existing_row, text="Existing").grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.existing_series_box = ttk.Combobox(
            existing_row, textvariable=self.existing_series_var, values=[], state="readonly"
        )
        self.existing_series_box.grid(row=0, column=1, sticky="ew")
        self.existing_series_box.bind("<<ComboboxSelected>>", lambda _e: self._existing_picked())
        add(existing_row, (0, 4))

        self.chapter_row = ttk.Frame(form)
        ttk.Label(self.chapter_row, text="Chapter").grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.target_chapter_entry = ttk.Entry(
            self.chapter_row, textvariable=self.target_chapter_var, width=12
        )
        self.target_chapter_entry.grid(row=0, column=1, sticky="w")
        add(self.chapter_row, (0, 12))

        # Unified input section (folder / series folder / CBZ / image files)
        add(ttk.Label(form, text="Raw pages", style="Heading.TLabel"))
        add(
            ttk.Label(
                form,
                text="A chapter folder, a series folder of chapters, a .cbz/.zip, or page images.",
                style="Small.TLabel",
                wraplength=theme.px(380),
            ),
            (0, 6),
        )
        self.input_entry = ttk.Entry(form, textvariable=self.input_var)
        add(self.input_entry, (0, 4))
        pick = ttk.Frame(form)
        ttk.Button(pick, text="Folder…", command=self._pick_folder).pack(side="left")
        ttk.Button(pick, text="CBZ…", command=self._pick_archive).pack(side="left", padx=6)
        ttk.Button(pick, text="Images…", command=self._pick_files).pack(side="left")
        add(pick, (0, 4))
        add(
            ttk.Label(
                form, textvariable=self.files_var, style="Small.TLabel", wraplength=theme.px(380)
            ),
            (0, 2),
        )
        add(
            ttk.Label(
                form,
                textvariable=self.input_advice_var,
                style="Small.TLabel",
                wraplength=theme.px(380),
            ),
            (0, 8),
        )

        # Series folder queue checklist (hidden unless series_folder is inspected)
        self.queue_frame = ttk.Frame(form)
        self.queue_frame.columnconfigure(0, weight=1)
        tree_frame, self.queue_tree = make_table(
            self.queue_frame,
            [
                ("include", "Include", 56, False),
                ("chapter", "Ch.", 52, False),
                ("source", "Source", 150, True),
                ("pages", "Pages", 50, False),
                ("status", "Status", 70, False),
            ],
            height=5,
            selectmode="browse",
        )
        tree_frame.grid(row=0, column=0, sticky="ew")
        self.queue_tree.bind("<Button-1>", self._on_queue_click)
        self.queue_tree.bind("<space>", self._on_queue_space)
        ttk.Checkbutton(
            self.queue_frame,
            text="Stop queue if a chapter pauses for review",
            variable=self.stop_at_pause_var,
        ).grid(row=1, column=0, sticky="w", pady=(4, 0))
        ttk.Checkbutton(
            self.queue_frame,
            text="Rerun chapters that are already closed",
            variable=self.rerun_queue_var,
        ).grid(row=2, column=0, sticky="w", pady=(2, 4))
        add(self.queue_frame, (0, 10))
        self.queue_frame.grid_remove()

        # Mode & language pair section
        add(ttk.Label(form, text="Mode", style="Heading.TLabel"), (4, 4))
        self.mode_bar = ttk.Frame(form)
        add(self.mode_bar, (0, 2))
        self._build_mode_bar()
        add(
            ttk.Label(
                form, textvariable=self.mode_note, style="Small.TLabel", wraplength=theme.px(380)
            ),
            (0, 8),
        )

        self.lang_pair_frame = ttk.Frame(form)
        self.lang_pair_frame.columnconfigure(0, weight=1)
        ttk.Label(self.lang_pair_frame, text="Language pair").grid(row=0, column=0, sticky="w")
        self.lang_pair_box = ttk.Combobox(
            self.lang_pair_frame, textvariable=self.lang_pair_var, values=[], state="readonly"
        )
        self.lang_pair_box.grid(row=1, column=0, sticky="ew", pady=(2, 6))
        add(self.lang_pair_frame, (0, 4))
        self.lang_pair_frame.grid_remove()

        # Pipeline section
        add(ttk.Label(form, text="Pipeline", style="Heading.TLabel"), (4, 4))
        add(ttk.Label(form, text="Translator"))
        self.translator_box = ttk.Combobox(
            form,
            textvariable=self.translator_var,
            values=list(self._translators),
            state="readonly",
        )
        self.translator_box.bind("<<ComboboxSelected>>", lambda _e: self._update_qc_note())
        add(self.translator_box, (2, 2))
        add(
            ttk.Label(
                form, textvariable=self.qc_note, style="Small.TLabel", wraplength=theme.px(380)
            ),
            (0, 10),
        )
        add(ttk.Label(form, text="Preset (baseline or ablation)"))
        self.preset_box = ttk.Combobox(
            form, textvariable=self.preset_var, values=sorted(PRESETS), state="readonly"
        )
        self.preset_box.bind("<<ComboboxSelected>>", lambda _e: self._preset_changed())
        add(self.preset_box, (2, 2))
        add(
            ttk.Label(
                form, textvariable=self.preset_help, style="Small.TLabel", wraplength=theme.px(380)
            ),
            (0, 10),
        )
        add(ttk.Label(form, text="Human review"))
        self.review_box = ttk.Combobox(
            form,
            textvariable=self.review_var,
            values=list(services.REVIEW_MODES),
            state="readonly",
        )
        add(self.review_box, (2, 8))

        add(
            ttk.Checkbutton(
                form,
                text="SFX subtitles (an English word beside each sound effect)",
                variable=self.sfx_var,
            ),
            (0, 6),
        )

        # Collapsible advanced run options
        self.advanced_btn = ttk.Button(
            form, text="▸ Advanced run options", command=self._toggle_advanced
        )
        add(self.advanced_btn, (0, 4))
        self.advanced_frame = ttk.Frame(form)
        self.advanced_frame.columnconfigure(1, weight=1)
        ttk.Label(self.advanced_frame, text="Temperature").grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=2
        )
        ttk.Entry(self.advanced_frame, textvariable=self.temp_var, width=14).grid(
            row=0, column=1, sticky="ew", pady=2
        )
        ttk.Label(self.advanced_frame, text="Thinking").grid(
            row=1, column=0, sticky="w", padx=(0, 8), pady=2
        )
        self.thinking_box = ttk.Combobox(
            self.advanced_frame,
            textvariable=self.thinking_var,
            values=THINKING_CHOICES,
            state="readonly",
        )
        self.thinking_box.grid(row=1, column=1, sticky="ew", pady=2)
        ttk.Label(self.advanced_frame, text="Max QC fix rounds").grid(
            row=2, column=0, sticky="w", padx=(0, 8), pady=2
        )
        ttk.Entry(self.advanced_frame, textvariable=self.qc_rounds_var, width=14).grid(
            row=2, column=1, sticky="ew", pady=2
        )
        ttk.Label(self.advanced_frame, text="Min context length").grid(
            row=3, column=0, sticky="w", padx=(0, 8), pady=2
        )
        ttk.Entry(self.advanced_frame, textvariable=self.context_len_var, width=14).grid(
            row=3, column=1, sticky="ew", pady=2
        )
        add(self.advanced_frame, (0, 8))
        self.advanced_frame.grid_remove()

        add(ttk.Label(form, text="Series memory for this run"))
        self.memory_box = ttk.Combobox(
            form, textvariable=self.memory_var, values=[LIVE_MEMORY], state="readonly"
        )
        add(self.memory_box, (2, 2))
        add(
            ttk.Label(
                form,
                text="Pin a rerun or an ablation to a snapshot so it reads what the first run "
                "read. Give a pinned run its own chapter name, for example 4-no_qc.",
                style="Small.TLabel",
                wraplength=theme.px(380),
            ),
            (0, 14),
        )

        buttons = ttk.Frame(form)
        self.run_button = ttk.Button(
            buttons, text="Run chapter", style="Accent.TButton", command=self.start_run
        )
        self.run_button.pack(side="left")
        self.continue_button = ttk.Button(
            buttons, text="Continue", command=self.continue_run, state="disabled"
        )
        self.continue_button.pack(side="left", padx=8)
        self.stop_button = ttk.Button(
            buttons, text="Stop after this stage", command=self.request_stop, state="disabled"
        )
        self.stop_button.pack(side="left")
        add(buttons, (0, 6))
        add(
            ttk.Label(
                form, textvariable=self.error_var, style="Error.TLabel", wraplength=theme.px(380)
            ),
            (0, 10),
        )

        add(ttk.Separator(form), (4, 12))
        add(ttk.Label(form, text="No GPU or models yet?", style="Heading.TLabel"))
        add(
            ttk.Label(
                form,
                text="The demo draws two manga pages and runs the real orchestrator, cleaner, "
                "typesetter, QC checks and memory on them. Only the neural models are "
                "scripted. One line is too long on purpose, so you can watch QC send it back.",
                style="Small.TLabel",
                wraplength=theme.px(380),
            ),
            (2, 8),
        )
        demo = ttk.Frame(form)
        self.demo_button = ttk.Button(demo, text="Run the demo", command=self.run_demo)
        self.demo_button.pack(side="left")
        add(demo)

        for box in (
            self.existing_series_box,
            self.lang_pair_box,
            self.translator_box,
            self.preset_box,
            self.review_box,
            self.thinking_box,
            self.memory_box,
        ):
            self.form.hold_wheel(box)
        return self.form

    def _build_progress(self) -> ttk.Frame:
        side = ttk.Frame(self)
        side.columnconfigure(0, weight=1)
        side.rowconfigure(2, weight=1)

        banner = ttk.Frame(side)
        banner.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        banner.columnconfigure(0, weight=1)
        self.banner_label = ttk.Label(banner, textvariable=self.banner_title, style="Title.TLabel")
        self.banner_label.grid(row=0, column=0, sticky="w")
        ttk.Label(banner, textvariable=self.elapsed_var, style="Muted.TLabel").grid(
            row=0, column=1, sticky="e"
        )
        self.queue_banner_label = ttk.Label(
            banner, textvariable=self.queue_banner_var, style="Bold.TLabel"
        )
        self.queue_banner_label.grid(row=1, column=0, columnspan=2, sticky="w", pady=(2, 0))
        self.banner_detail = auto_wrap(
            ttk.Label(
                banner,
                textvariable=self.banner_text,
                style="Muted.TLabel",
                wraplength=theme.px(760),
            )
        )
        self.banner_detail.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(2, 0))
        actions = ttk.Frame(banner)
        actions.grid(row=3, column=0, columnspan=2, sticky="w", pady=(8, 0))
        self.review_button = ttk.Button(
            actions, text="Go to Review", command=lambda: self.app.show_tab("review")
        )
        self.folder_button = ttk.Button(
            actions, text="Open output folder", command=self._open_output
        )
        self.banner_actions = actions

        card = ttk.Frame(side, style="Card.TFrame", borderwidth=1, padding=(0, 6))
        card.grid(row=1, column=0, sticky="ew")
        card.columnconfigure(2, weight=1)
        self.rows = {node: StageRow(card, index, node) for index, node in enumerate(STAGES)}

        log_frame = ttk.Frame(side)
        log_frame.grid(row=2, column=0, sticky="nsew", pady=(12, 0))
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(1, weight=1)
        head = ttk.Frame(log_frame)
        head.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        ttk.Label(head, text="Activity", style="Heading.TLabel").pack(side="left")
        ttk.Button(head, text="Copy log", command=self._copy_log).pack(side="right")
        frame, self.log = readonly_text(log_frame, height=8)
        frame.grid(row=1, column=0, sticky="nsew")
        self.log.tag_configure("time", foreground=theme.MUTED)
        self.log.tag_configure("error", foreground=theme.DANGER)
        self.log.tag_configure("ok", foreground=theme.OK)
        self.log.tag_configure("call", foreground=theme.MUTED)
        return side

    def _build_mode_bar(self) -> None:
        """One button per mode profile; planned modes are shown but cannot be picked."""
        for child in self.mode_bar.winfo_children():
            child.destroy()
        self.mode_buttons = {}
        try:
            profiles = services.mode_profiles(self.app.config_var.get())
        except Exception:  # noqa: BLE001 - a broken profile must not break the tab
            profiles = []
        self._profiles = {p.name: p for p in profiles}
        for profile in profiles:
            text = profile.display() + ("" if profile.ready else " (planned)")
            button = ttk.Radiobutton(
                self.mode_bar,
                text=text,
                value=profile.name,
                variable=self.mode_var,
                command=self._mode_changed,
                state="normal" if profile.ready else "disabled",
            )
            button.pack(anchor="w")
            self.mode_buttons[profile.name] = button
        self._mode_changed()

    def _mode_changed(self) -> None:
        profile = self._profiles.get(self.mode_var.get())
        if profile is not None and not self.mode_note.get().startswith("This series"):
            self.mode_note.set(profile.description)
        try:
            cfg = self.app.load_config(series="", for_run=False)
        except Exception:  # noqa: BLE001
            cfg = None
        self._update_lang_pairs(cfg, self.target_series_var.get().strip())

    def _lock_mode(self, bound: str | None) -> None:
        """A series keeps the mode of its first run: show it and lock the bar."""
        for name, button in self.mode_buttons.items():
            profile = self._profiles[name]
            if bound:
                button.configure(state="disabled")
            else:
                button.configure(state="normal" if profile.ready else "disabled")
        if bound:
            self.mode_var.set(bound)
            label = self._profiles[bound].display() if bound in self._profiles else bound
            self.mode_note.set(
                f"This series is a {label} series: its mode is fixed. Start a new series to "
                "use another mode."
            )
        else:
            self.mode_note.set("")
            self._mode_changed()

    @staticmethod
    def _series_languages(cfg: Config, series: str) -> tuple[str, str] | None:
        if not series.strip():
            return None
        db = Workspace(cfg.work_dir, series, "_").memory_db
        if not db.exists():
            return None
        memory = SeriesMemory(db)
        try:
            return memory.series_languages()
        finally:
            memory.close()

    def _update_lang_pairs(self, cfg: Config | None, series: str) -> None:
        if not hasattr(self, "lang_pair_box"):
            return
        profile = self._profiles.get(self.mode_var.get())
        if profile is None or len(profile.allowed_pairs()) <= 1:
            self.lang_pair_box.configure(values=[])
            self.lang_pair_var.set("")
            self.lang_pair_frame.grid_remove()
            return
        pairs = [f"{p.source} -> {p.target}" for p in profile.allowed_pairs()]
        self.lang_pair_box.configure(values=pairs)
        stored = self._series_languages(cfg, series) if cfg is not None and series else None
        if stored is not None and f"{stored[0]} -> {stored[1]}" in pairs:
            self.lang_pair_var.set(f"{stored[0]} -> {stored[1]}")
            self.lang_pair_box.configure(state="disabled")
        else:
            if self.lang_pair_var.get() not in pairs:
                self.lang_pair_var.set(pairs[0])
            self.lang_pair_box.configure(state="readonly")
        self.lang_pair_frame.grid()

    def selected_language_pair(self) -> tuple[str | None, str | None]:
        profile = self._profiles.get(self.mode_var.get())
        if profile is None or len(profile.allowed_pairs()) <= 1:
            return (None, None)
        raw = self.lang_pair_var.get().strip()
        if "->" not in raw:
            return (None, None)
        src, tgt = [part.strip() for part in raw.split("->", 1)]
        return (src or None, tgt or None)

    def _set_translators(self, cfg: Config) -> None:
        self._translators = {label: name for name, label in services.translator_options(cfg)}
        self.translator_box.configure(values=list(self._translators))
        if self.translator_var.get() not in self._translators:
            self.translator_var.set(services.CONFIG_TRANSLATOR)

    def translator_name(self) -> str:
        return self._translators.get(self.translator_var.get(), "")

    def _update_qc_note(self) -> None:
        try:
            cfg = self.app.load_config(
                self.preset_var.get(),
                translator=self.translator_name(),
                mode=self.mode_var.get(),
                series=self.target_series_var.get().strip(),
                for_run=False,
            )
        except Exception as exc:  # noqa: BLE001 - shown under the dropdown
            self.qc_note.set(f"Config problem: {exc}")
            return
        self.qc_note.set(services.qc_line(cfg))

    def _toggle_advanced(self) -> None:
        self._advanced_open = not self._advanced_open
        if self._advanced_open:
            self.advanced_btn.configure(text="▾ Advanced run options")
            self.advanced_frame.grid()
        else:
            self.advanced_btn.configure(text="▸ Advanced run options")
            self.advanced_frame.grid_remove()

    # ---- target & input state
    def new_target(self) -> None:
        """Reset RunTab target and options for a brand-new run."""
        self.error_var.set("")
        self._updating_target = True
        try:
            self.target_series_var.set("")
            self.target_chapter_var.set("1")
            self.existing_series_var.set("")
            self._series_manual = False
            self._chapter_manual = False
            self._auto_series = ""
            self._auto_chapter = "1"
        finally:
            self._updating_target = False
        self.preset_var.set("full")
        self._preset_changed()
        self.review_var.set(next(iter(services.REVIEW_MODES)))
        self.translator_var.set(services.CONFIG_TRANSLATOR)
        self.sfx_var.set(False)
        self.temp_var.set("")
        self.thinking_var.set("default")
        self.qc_rounds_var.set("")
        self.context_len_var.set("")
        self.memory_var.set(LIVE_MEMORY)
        if self.plan is not None:
            self._clear_plan()
        if self._tracking is None and not self.app.jobs.busy:
            self._shown = None
            self.elapsed_var.set("")
            self.queue_banner_var.set("")
            for row in self.rows.values():
                row.reset()
            self._banner(
                "Ready",
                "Choose a target series and raw pages, then press Run chapter.",
            )
        self._refresh_target_state(restore_settings=False)

    def load_target(self, series: str, chapter: str) -> None:
        """Load a specific chapter into the Run tab (independent of header browsing)."""
        self.error_var.set("")
        clean_series = series.strip()
        clean_chapter = chapter.strip() or "1"
        self._updating_target = True
        try:
            self.target_series_var.set(clean_series)
            self.target_chapter_var.set(clean_chapter)
            self._series_manual = bool(clean_series)
            self._chapter_manual = True
            self._auto_series = ""
            self._auto_chapter = ""
            if clean_series in list(self.existing_series_box.cget("values")):
                self.existing_series_var.set(clean_series)
            else:
                self.existing_series_var.set("")
        finally:
            self._updating_target = False
        if self.plan is not None:
            self._clear_plan()
        self._refresh_target_state(restore_settings=True)

    def _clear_plan(self) -> None:
        self.plan = None
        self._queue_status_series = None
        self._last_inspected = None
        self.files_var.set("")
        self.input_advice_var.set("")
        self.queue_frame.grid_remove()
        self.chapter_row.grid()
        self.run_button.configure(text="Run chapter")

    def _existing_picked(self) -> None:
        chosen = self.existing_series_var.get().strip()
        if not chosen:
            return
        self._updating_target = True
        try:
            self.target_series_var.set(chosen)
            self._series_manual = True
            self._auto_series = ""
        finally:
            self._updating_target = False
        self._refresh_target_state(restore_settings=False)

    def _target_edited(self, which: str) -> None:
        if self._updating_target:
            return
        if which == "series":
            val = self.target_series_var.get().strip()
            self._series_manual = bool(val)
            if not val:
                self._auto_series = ""
        else:
            self._chapter_manual = True
            self._auto_chapter = ""
        if self._target_after_id is not None:
            self.after_cancel(self._target_after_id)
        self._target_after_id = self.after(150, self._debounced_target_refresh)

    def _debounced_target_refresh(self) -> None:
        self._target_after_id = None
        self._refresh_target_state(restore_settings=False)

    def _rerun_queue_toggled(self) -> None:
        if self.plan is None or self.plan.kind != "series_folder":
            return
        rerun = self.rerun_queue_var.get()
        for item in self.plan.chapters:
            if item.status == "done":
                item.included = rerun
        self._render_queue()

    def _refresh_target_state(self, restore_settings: bool = False) -> None:
        series = self.target_series_var.get().strip()
        chapter = self.target_chapter_var.get().strip()
        try:
            cfg = self.app.load_config(series="", for_run=False)
        except Exception:  # noqa: BLE001
            cfg = None
        if cfg is not None:
            self._lock_mode(services.series_mode(cfg, series))
            self._update_lang_pairs(cfg, series)
            names = [LIVE_MEMORY]
            self._snapshot_paths = {}
            if series:
                for path in services.snapshots(cfg.work_dir, series):
                    label = f"Snapshot {path.stem.replace('_', ' ')}"
                    self._snapshot_paths[label] = path
                    names.append(label)
            self.memory_box.configure(values=names)
            if self.memory_var.get() not in names:
                self.memory_var.set(LIVE_MEMORY)

            is_queue = self.plan is not None and self.plan.kind == "series_folder"
            if is_queue and self.plan is not None and series != self._queue_status_series:
                chapters.refresh_plan_statuses(
                    self.plan,
                    work_dir=cfg.work_dir,
                    series=series,
                    active_chapters=set(self.app.jobs.active_map().keys()),
                    skip_checkpoints=self.app.jobs.busy and not self.app.jobs.active_series,
                    rerun=self.rerun_queue_var.get(),
                )
                self._queue_status_series = series
                self._render_queue()
            if series and chapter and not is_queue:
                if not self.app.jobs.is_active(series, chapter):
                    try:
                        self._target_pending = services.pending_stage(cfg, series, chapter)
                    except Exception:  # noqa: BLE001
                        self._target_pending = None
                else:
                    self._target_pending = None
            else:
                self._target_pending = None

            if restore_settings and series and chapter:
                ws = Workspace(cfg.work_dir, series, chapter)
                saved = services.load_run_settings(ws)
                if saved:
                    if saved.get("preset") in PRESETS:
                        self.preset_var.set(saved["preset"])
                        self._preset_changed()
                    opts = RunOptions.from_saved(saved)
                    review_val = saved.get("review")
                    if review_val in services.REVIEW_MODES:
                        self.review_var.set(review_val)
                    elif opts.review:
                        policy_to_label = {
                            v: k for k, v in services.REVIEW_MODES.items() if v is not None
                        }
                        if opts.review in policy_to_label:
                            self.review_var.set(policy_to_label[opts.review])
                    labels = {name: label for label, name in self._translators.items()}
                    if saved.get("translator") in labels:
                        self.translator_var.set(labels[saved["translator"]])
                    self.sfx_var.set(saved.get("sfx") == "subtitle")
                    self.temp_var.set("" if opts.temperature is None else f"{opts.temperature:g}")
                    self.thinking_var.set(
                        "default" if opts.thinking is None else ("on" if opts.thinking else "off")
                    )
                    self.qc_rounds_var.set(
                        "" if opts.max_qc_rounds is None else str(opts.max_qc_rounds)
                    )
                    self.context_len_var.set(
                        "" if opts.context_length is None else str(opts.context_length)
                    )
                if self._tracking is None and not self.app.jobs.busy:
                    self._shown = (series, chapter)
                    self.elapsed_var.set("")
                    self.queue_banner_var.set("")
                    for row in self.rows.values():
                        row.reset()
                    view = services.load_chapter(cfg, series, chapter, check_pending=False)
                    view.pending = self._target_pending
                    self._show_idle_banner(view)
        self._update_qc_note()
        self._update_buttons()

    # ---- app hooks
    def refresh(self, view: ChapterView) -> None:
        """Update config-derived dropdowns without ever overwriting RunTab's target."""
        self.view = view
        self._set_translators(view.cfg)
        self.existing_series_box.configure(values=services.series_names(view.cfg.work_dir))
        self._refresh_target_state(restore_settings=False)

    def set_busy(self, busy: bool) -> None:
        self._update_buttons()

    def remembered(self) -> dict[str, Any]:
        return {"input": self.input_var.get().strip()}

    def destroy(self) -> None:
        for timer in (self._tick_id, self._target_after_id, self._inspect_after_id):
            if timer is not None:
                self.after_cancel(timer)
        self._tick_id = None
        self._target_after_id = None
        self._inspect_after_id = None
        super().destroy()

    def _update_buttons(self) -> None:
        busy = self.app.jobs.busy
        is_queue = self.plan is not None and self.plan.kind == "series_folder"
        resumable = (
            not is_queue
            and self._target_pending is not None
            and self._target_pending != "human_review"
        )
        self.run_button.configure(state="disabled" if busy else "normal")
        self.demo_button.configure(state="disabled" if busy else "normal")
        self.continue_button.configure(state="normal" if resumable and not busy else "disabled")
        tracking = busy and self._tracking is not None and not self._stop.is_set()
        self.stop_button.configure(state="normal" if tracking else "disabled")

    def _show_idle_banner(self, view: ChapterView) -> None:
        if view.waiting_for_review:
            self._banner(
                "Waiting for your review",
                "This chapter is paused before it closes. Check the pages on the Review tab, "
                "edit any line, then approve.",
                theme.WARN,
                review=True,
            )
            self._mark_done_before("human_review")
            self.rows["human_review"].set("waiting", "waiting for you")
        elif view.pending:
            self._banner(
                "Unfinished run",
                f"This chapter stopped before “{STAGE_INFO[view.pending][0]}”. Press Continue "
                "to carry on from there, or Run chapter to start again from the raws.",
                theme.WARN,
            )
            self._mark_done_before(view.pending)
        elif view.exists:
            self._banner(
                "Ready",
                "This chapter has been run before: its pages are on the Review tab. Running it "
                "again starts from the raw pages and replaces the results.",
                review=True,
                folder=True,
            )
        else:
            self._banner(
                "Ready",
                "Choose the raw pages and press Run chapter. Each stage lights up as its agent "
                "works.",
            )

    def _mark_done_before(self, node: str) -> None:
        """Stages ahead of `node` have finished in an earlier session (the fix loop may or
        may not have run, so that row is left alone)."""
        if node in STAGES:
            for earlier in STAGES[: STAGES.index(node)]:
                if earlier != "fix":
                    self.rows[earlier].set("done")

    # ---- form events & input inspection
    def _pick_folder(self) -> None:
        start = self.input_var.get().strip()
        initial = start if Path(start).is_dir() else str(Path(start).parent) if start else ""
        chosen = filedialog.askdirectory(
            parent=self, title="Folder with raw pages or chapters", initialdir=initial or None
        )
        if chosen:
            self.files = []
            self.input_var.set(chosen)
            self.inspect_current_input()

    def _pick_archive(self) -> None:
        start = self.input_var.get().strip()
        initial = start if Path(start).is_dir() else str(Path(start).parent) if start else ""
        chosen = filedialog.askopenfilename(
            parent=self,
            title="Comic archive (.cbz / .zip)",
            initialdir=initial or None,
            filetypes=ARCHIVE_TYPES,
        )
        if chosen:
            self.files = []
            self.input_var.set(chosen)
            self.inspect_current_input()

    def _pick_files(self) -> None:
        chosen = filedialog.askopenfilenames(
            parent=self, title="Raw page images", filetypes=IMAGE_TYPES
        )
        if chosen:
            self.files = list(chosen)
            self.input_var.set("")
            self.inspect_current_input()

    def _input_typed(self) -> None:
        if self.input_var.get().strip():
            self.files = []
        if self._inspect_after_id is not None:
            self.after_cancel(self._inspect_after_id)
        self._inspect_after_id = self.after(150, self.inspect_current_input)

    def inspect_current_input(self) -> InputPlan:
        """Inspect the current folder/archive/image selection and update target & checklist."""
        if self._inspect_after_id is not None:
            self.after_cancel(self._inspect_after_id)
            self._inspect_after_id = None

        source = self.input_var.get().strip()
        self._last_inspected = (source, tuple(self.files))
        try:
            cfg = self.app.load_config(series="", for_run=False)
            work_dir = cfg.work_dir
        except Exception:  # noqa: BLE001
            work_dir = ""

        current_series = self.target_series_var.get().strip()
        current_chapter = self.target_chapter_var.get().strip()
        respect_override = self._series_manual and bool(current_series)
        plan = chapters.inspect_input(
            source=source,
            files=self.files or None,
            work_dir=work_dir,
            series_override=current_series if respect_override else "",
            active_chapters=set(self.app.jobs.active_map().keys()),
            skip_checkpoints=self.app.jobs.busy and not self.app.jobs.active_series,
        )
        self.plan = plan

        if plan.error:
            self._queue_status_series = None
            if not source and not self.files:
                self.files_var.set("")
                self._updating_target = True
                try:
                    if (
                        not self._series_manual
                        or not current_series
                        or current_series == self._auto_series
                    ):
                        self.target_series_var.set("")
                        self._auto_series = ""
                        self._series_manual = False
                    if not self._chapter_manual or current_chapter == self._auto_chapter:
                        self.target_chapter_var.set("1")
                        self._auto_chapter = "1"
                        self._chapter_manual = False
                finally:
                    self._updating_target = False
            else:
                self.files_var.set(plan.error)
            self.input_advice_var.set("")
            self.queue_frame.grid_remove()
            self.chapter_row.grid()
            self.run_button.configure(text="Run chapter")
            self._update_buttons()
            return plan

        self._updating_target = True
        try:
            if not self._series_manual or not current_series or current_series == self._auto_series:
                self.target_series_var.set(plan.suggested_series)
                self._auto_series = plan.suggested_series
                self._series_manual = False
            next_chapter = (
                plan.suggested_chapter
                if plan.kind in ("single_chapter_folder", "single_archive")
                and plan.suggested_chapter
                else "1"
            )
            if not self._chapter_manual or current_chapter == self._auto_chapter:
                self.target_chapter_var.set(next_chapter)
                self._auto_chapter = next_chapter
                self._chapter_manual = False
        finally:
            self._updating_target = False

        if plan.kind == "series_folder":
            self.chapter_row.grid_remove()
            self.queue_frame.grid()
            if self.rerun_queue_var.get():
                for item in plan.chapters:
                    if item.status == "done":
                        item.included = True
            self._queue_status_series = self.target_series_var.get().strip()
            self._render_queue()
            self.run_button.configure(text="Run queue")
            self.files_var.set(f"Series folder: {len(plan.chapters)} chapter(s)")
        elif plan.kind == "single_chapter_folder":
            self._queue_status_series = None
            self.chapter_row.grid()
            self.queue_frame.grid_remove()
            self.run_button.configure(text="Run chapter")
            self.files_var.set(f"Chapter folder: {len(plan.chapters[0].source.pages)} page(s)")
        elif plan.kind == "single_archive":
            self._queue_status_series = None
            self.chapter_row.grid()
            self.queue_frame.grid_remove()
            self.run_button.configure(text="Run chapter")
            self.files_var.set(f"Archive: {len(plan.chapters[0].source.pages)} page(s)")
        else:
            self._queue_status_series = None
            self.chapter_row.grid()
            self.queue_frame.grid_remove()
            self.run_button.configure(text="Run chapter")
            self.files_var.set(f"{len(plan.files)} file(s) selected")

        notes: list[str] = []
        if plan.mode_hint is not None:
            suggested_profile = self._profiles.get(plan.mode_hint.mode)
            ready = suggested_profile.ready if suggested_profile is not None else False
            advice = mode_hint.advice(plan.mode_hint, self.mode_var.get(), ready=ready)
            if advice:
                notes.append(advice)
        if plan.warnings:
            notes.append("Warning: " + "; ".join(plan.warnings))
        self.input_advice_var.set("\n".join(notes))

        self._refresh_target_state(restore_settings=False)
        return plan

    def _render_queue(self) -> None:
        if self.plan is None:
            fill_table(self.queue_tree, [])
            return
        rows = [
            (
                "[✓]" if item.included else "[ ]",
                item.source.chapter,
                item.source.path.name,
                len(item.source.pages),
                item.status,
            )
            for item in self.plan.chapters
        ]
        fill_table(self.queue_tree, rows)

    def toggle_queue_item(self, index: int) -> None:
        if self.plan is None or not (0 <= index < len(self.plan.chapters)):
            return
        item = self.plan.chapters[index]
        item.included = not item.included
        self._render_queue()

    def _on_queue_click(self, event: tk.Event) -> None:
        iid = self.queue_tree.identify_row(event.y)
        if iid:
            self.toggle_queue_item(int(iid))

    def _on_queue_space(self, _event: tk.Event) -> str | None:
        selected = self.queue_tree.selection()
        if selected:
            self.toggle_queue_item(int(selected[0]))
            return "break"
        return None

    def _preset_changed(self) -> None:
        preset = self.preset_var.get()
        self.preset_help.set(services.PRESET_HELP.get(preset, ""))
        no_qc = not PRESETS.get(preset, {}).get("use_qc", True)
        self.review_box.configure(state="disabled" if no_qc else "readonly")
        self._update_qc_note()

    def _open_output(self) -> None:
        ws = self._tracking["ws"] if self._tracking else None
        if ws is None:
            series = self.target_series_var.get().strip()
            chapter = self.target_chapter_var.get().strip()
            if series and chapter:
                try:
                    cfg = self.app.load_config(series="", for_run=False)
                    ws = Workspace(cfg.work_dir, series, chapter)
                except Exception:  # noqa: BLE001
                    ws = None
        if ws is None and self.view is not None:
            ws = self.view.ws
        if ws is not None:
            folder = ws.root / "typeset"
            services.open_path(folder if folder.is_dir() else ws.root)

    def _copy_log(self) -> None:
        self.clipboard_clear()
        self.clipboard_append(self.log.get("1.0", "end").strip())
        self.app.set_status("Log copied to the clipboard.")

    # ---- options & config
    def build_run_options(self) -> RunOptions:
        """Validate and return RunOptions from the SFX and Advanced fields."""
        temp: float | None = None
        raw_temp = self.temp_var.get().strip()
        if raw_temp:
            try:
                temp = float(raw_temp)
            except ValueError as exc:
                raise ValueError("Temperature must be a number (e.g. 0.3).") from exc
            if math.isnan(temp) or math.isinf(temp) or temp < 0:
                raise ValueError("Temperature must be a non-negative number.")

        thinking_raw = self.thinking_var.get().strip()
        thinking: bool | None = {"default": None, "on": True, "off": False}.get(thinking_raw)

        qc_rounds: int | None = None
        raw_rounds = self.qc_rounds_var.get().strip()
        if raw_rounds:
            try:
                qc_rounds = int(raw_rounds)
            except ValueError as exc:
                raise ValueError("Max QC fix rounds must be a whole number.") from exc
            if qc_rounds < 0:
                raise ValueError("Max QC fix rounds must be 0 or more.")

        context_len: int | None = None
        raw_ctx = self.context_len_var.get().strip()
        if raw_ctx:
            try:
                context_len = int(raw_ctx)
            except ValueError as exc:
                raise ValueError("Min context length must be a whole number.") from exc
            if context_len <= 0:
                raise ValueError("Min context length must be a positive whole number.")

        return RunOptions(
            temperature=temp,
            thinking=thinking,
            max_qc_rounds=qc_rounds,
            context_length=context_len,
            sfx="subtitle" if self.sfx_var.get() else None,
        )

    def run_config(self, for_run: bool = True) -> Config | None:
        """The config with this tab's target series, mode, language pair, translator,
        preset, review mode, and advanced options; or None with the error shown."""
        review = services.REVIEW_MODES.get(self.review_var.get())
        try:
            options = self.build_run_options()
            src_lang, tgt_lang = self.selected_language_pair()
            return self.app.load_config(
                self.preset_var.get(),
                review,
                translator=self.translator_name(),
                mode=self.mode_var.get(),
                series=self.target_series_var.get().strip(),
                source_lang=src_lang,
                target_lang=tgt_lang,
                options=options,
                for_run=for_run,
            )
        except Exception as exc:  # noqa: BLE001 - shown next to the Run button
            self.error_var.set(f"Config problem: {exc}")
            return None

    # ---- starting runs
    def start_run(self) -> None:
        self.error_var.set("")
        if self._target_after_id is not None:
            self.after_cancel(self._target_after_id)
            self._debounced_target_refresh()
        folder = self.input_var.get().strip()
        if (
            self.plan is None
            or self._inspect_after_id is not None
            or self._last_inspected != (folder, tuple(self.files))
        ) and (folder or self.files):
            self.inspect_current_input()

        series = self.target_series_var.get().strip()
        chapter = self.target_chapter_var.get().strip()
        if not series:
            self.error_var.set("Enter a series name first.")
            return
        if not self.files and not folder:
            self.error_var.set("Choose a folder, .cbz/.zip archive, or pick image files.")
            return
        if self.plan is not None and self.plan.error:
            self.error_var.set(self.plan.error)
            return

        if self.plan is not None and self.plan.kind == "series_folder":
            self._start_queue_run(series)
            return

        if not chapter:
            self.error_var.set("Enter a chapter name or number first.")
            return
        cfg = self.run_config()
        if cfg is None:
            return
        opts = self.build_run_options()
        ws = Workspace(cfg.work_dir, series, chapter)
        if ws.page_ids() and not messagebox.askyesno(
            "Run this chapter again?",
            f"{series}, chapter {chapter} already has results. Running it again starts from "
            "the raw pages and replaces the cleaned and typeset pages and the script.",
            parent=self,
        ):
            return
        pin = self._snapshot_paths.get(self.memory_var.get())
        files = list(self.files)
        plan = self.plan
        services.save_run_settings(
            ws,
            self.preset_var.get(),
            self.review_var.get(),
            translator=self.translator_name(),
            mode=cfg.mode,
            sfx=opts.sfx,
            options=opts,
        )

        def work(on_event: StageEvent) -> RunResult:
            if plan is not None and plan.kind == "single_archive":
                input_dir = str(
                    chapters.stage_pages(plan.chapters[0].source.path, ws.root / chapters.STAGE_DIR)
                )
            elif files:
                input_dir = services.stage_uploads(cfg, series, chapter, files)
            else:
                input_dir = folder
            return run_chapter(
                cfg,
                series,
                chapter,
                input_dir,
                memory_db=str(pin) if pin else None,
                on_event=on_event,
            )

        self._launch(f"Running chapter {chapter}", ws, work, None)

    def _start_queue_run(self, series: str) -> None:
        assert self.plan is not None
        if self.app.jobs.busy:
            return
        selected = [item.source for item in self.plan.chapters if item.included]
        if not selected:
            self.error_var.set("Select at least one chapter in the queue.")
            return
        problems = check_plan(selected)
        if problems:
            self.error_var.set("Queue problem: " + "; ".join(problems))
            return
        cfg = self.run_config()
        if cfg is None:
            return
        opts = self.build_run_options()
        review = services.REVIEW_MODES.get(self.review_var.get())
        queue_opts = replace(opts, review=review)
        preset = self.preset_var.get()
        stop_at_pause = self.stop_at_pause_var.get()
        rerun = self.rerun_queue_var.get()
        total = len(selected)
        index_by_ch = {src.chapter: idx + 1 for idx, src in enumerate(selected)}

        self._stop.clear()
        self._shown = (series, selected[0].chapter)
        for row in self.rows.values():
            row.reset()
        first_ws = Workspace(cfg.work_dir, series, selected[0].chapter)
        self._tracking = {
            "ws": first_ws,
            "started": time.time(),
            "stage": None,
            "stage_started": 0.0,
            "tail": services.CallTail(first_ws.calls_log),
            "calls": [],
            "fix_rounds": 0,
        }
        self.queue_banner_var.set(f"Queue: {total} chapter(s) queued for {series}")
        self._banner("Running queue", f"Running {total} chapter(s) in order for {series}.")
        self._hide_actions()
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self._write(f"Queue started: {series} ({total} chapter(s))")
        if self._tick_id is not None:
            self.after_cancel(self._tick_id)
        self._tick_id = self.after(TICK_MS, self._tick)

        def runner(q_cfg: Config, q_series: str, q_ch: str, q_pages: str) -> RunResult:
            if self._stop.is_set():
                raise StopRun("raw_prep")
            self.app.jobs.set_active(q_series, q_ch)
            ws = Workspace(q_cfg.work_dir, q_series, q_ch)
            idx = index_by_ch.get(q_ch, 1)
            self.app.jobs.post(self._queue_chapter_started, ws, idx, total, q_ch)

            def on_event(kind: str, node: str) -> None:
                if kind == "start" and self._stop.is_set():
                    raise StopRun(node)
                self.app.jobs.post(self._stage_event, kind, node, time.time())

            return run_chapter(q_cfg, q_series, q_ch, q_pages, on_event=on_event)

        def work() -> list[QueueItem]:
            return run_queue(
                cfg,
                series,
                selected,
                preset=preset,
                options=queue_opts,
                stop_at_pause=stop_at_pause,
                rerun=rerun,
                log=lambda msg: self.app.jobs.post(self._write, msg),
                runner=runner,
            )

        self.app.jobs.start(
            f"Running queue ({series})",
            work,
            lambda items: self._finish_queue(items, None),
            lambda err: self._finish_queue(None, err),
            series=series,
            chapter=selected[0].chapter,
        )
        self.app.reload()

    def _queue_chapter_started(self, ws: Workspace, idx: int, total: int, chapter: str) -> None:
        self._drain_calls()
        self._shown = (ws.series, ws.chapter)
        for row in self.rows.values():
            row.reset()
        self.queue_banner_var.set(f"Chapter {idx} of {total}: Ch. {chapter} — running")
        if self._tracking is not None:
            self._tracking["ws"] = ws
            self._tracking["stage"] = None
            self._tracking["stage_started"] = 0.0
            self._tracking["tail"] = services.CallTail(ws.calls_log)
            self._tracking["calls"] = []
            self._tracking["fix_rounds"] = 0
        self._write(f"Chapter {idx} of {total}: Ch. {chapter} started")

    def _finish_queue(self, items: list[QueueItem] | None, error: BaseException | None) -> None:
        tracking = self._tracking
        self._drain_calls()
        self._tracking = None
        if self._tick_id is not None:
            self.after_cancel(self._tick_id)
            self._tick_id = None
        total_secs = time.time() - tracking["started"] if tracking else 0.0
        self.elapsed_var.set(services.format_duration(total_secs))
        self.queue_banner_var.set("")
        if error is not None:
            self._banner("Queue failed", f"{type(error).__name__}: {error}", theme.DANGER)
            self._write(f"Queue failed: {type(error).__name__}: {error}", "error")
        elif items is not None:
            counts: dict[str, int] = {}
            for item in items:
                counts[item.status] = counts.get(item.status, 0) + 1
            order = ("closed", "paused", "kept", "waiting", "stopped", "failed", "not run")
            summary = ", ".join(f"{counts[k]} {k}" for k in order if counts.get(k)) or "0 chapters"
            if counts.get("failed"):
                failed_item = next(i for i in items if i.status == "failed")
                self._banner(
                    "Queue stopped on failure",
                    f"{summary}. Chapter {failed_item.source.chapter}: {failed_item.error}",
                    theme.DANGER,
                )
            elif counts.get("stopped"):
                self._banner(
                    "Queue stopped",
                    f"{summary}. Finished chapters are saved.",
                    theme.WARN,
                )
            elif counts.get("paused"):
                self._banner(
                    "Queue finished (review needed)",
                    f"{summary}. Open paused chapters in Review.",
                    theme.WARN,
                    review=True,
                )
            else:
                self._banner(
                    "Queue done",
                    f"{summary}. Took {services.format_duration(total_secs)}.",
                    theme.OK,
                )
            self._write(
                f"Queue finished: {summary}",
                "error" if counts.get("failed") else "ok",
            )
        self.inspect_current_input()
        self.app.reload()

    def continue_run(self) -> None:
        self.error_var.set("")
        if self._target_after_id is not None:
            self.after_cancel(self._target_after_id)
            self._debounced_target_refresh()
        series = self.target_series_var.get().strip()
        chapter = self.target_chapter_var.get().strip()
        pending = self._target_pending
        if not series or not chapter or not pending:
            return
        try:
            cfg = self.app.chapter_config(series, chapter)
        except Exception as exc:  # noqa: BLE001 - shown next to the Continue button
            self.error_var.set(f"Config problem: {exc}")
            return
        ws = Workspace(cfg.work_dir, series, chapter)

        def work(on_event: StageEvent) -> RunResult:
            return run_chapter(
                cfg, series, chapter, "", continue_after_crash=True, on_event=on_event
            )

        self._launch(f"Continuing chapter {chapter}", ws, work, pending)

    def run_demo(self) -> None:
        self.error_var.set("")
        self.app.fake_var.set(True)
        self._updating_target = True
        try:
            self.target_series_var.set("Demo Series")
            self.target_chapter_var.set("1")
            self._series_manual = True
            self._chapter_manual = True
            self._auto_series = ""
            self._auto_chapter = ""
        finally:
            self._updating_target = False
        self.app.series_var.set("Demo Series")
        self.app.chapter_var.set("1")
        self.mode_var.set("manga")
        self.preset_var.set("full")
        self._preset_changed()
        cfg = self.run_config()
        if cfg is None:
            return
        try:
            raws = services.write_demo_raws(cfg)
        except OSError as exc:
            self.error_var.set(f"Could not write the demo pages: {exc}")
            return
        self.files = []
        self.input_var.set(str(raws))
        self.inspect_current_input()
        opts = self.build_run_options()
        ws = Workspace(cfg.work_dir, "Demo Series", "1")
        services.save_run_settings(
            ws,
            self.preset_var.get(),
            self.review_var.get(),
            translator=self.translator_name(),
            mode=cfg.mode,
            sfx=opts.sfx,
            options=opts,
        )

        def work(on_event: StageEvent) -> RunResult:
            return run_chapter(cfg, "Demo Series", "1", str(raws), on_event=on_event)

        self._launch("Running the demo", ws, work, None)

    def _launch(
        self,
        title: str,
        ws: Workspace,
        work: Callable[[StageEvent], RunResult],
        continue_from: str | None,
    ) -> None:
        if self.app.jobs.busy:
            return
        on_event = self.track(ws, continue_from)
        self.app.jobs.start(
            title,
            lambda: work(on_event),
            lambda result: self.finish(result, None),
            lambda error: self.finish(None, error),
            series=ws.series,
            chapter=ws.chapter,
        )
        self.app.reload()  # the chapter may be new: list it, refresh views

    def request_stop(self) -> None:
        self._stop.set()
        self._update_buttons()
        self._write("Stop requested: the run will stop when the current stage finishes.")
        self.banner_text.set("Stopping after the current stage. Finished stages are kept.")

    # ---- tracking a run (also used by the Review tab when it resumes a paused run)
    def track(self, ws: Workspace, continue_from: str | None = None) -> StageEvent:
        """Prepare the stage list for a run and return the callback its worker thread calls."""
        self._stop.clear()
        self.queue_banner_var.set("")
        key = (ws.series, ws.chapter)
        fresh = continue_from is None or key != self._shown
        self._shown = key
        if continue_from is None:
            for row in self.rows.values():
                row.reset()
        else:  # keep what the first part of the run showed
            for row in self.rows.values():
                if row.state in ("running", "failed", "waiting", "skipped"):
                    row.set("pending", "")
            self._mark_done_before(continue_from)
        self._tracking = {
            "ws": ws,
            "started": time.time(),
            "stage": None,
            "stage_started": 0.0,
            "tail": services.CallTail(ws.calls_log),
            "calls": [],  # LLM calls read from the log but not shown yet
            "fix_rounds": 0,
        }
        self._banner("Running", "Each stage runs over the whole chapter before the next starts.")
        self._hide_actions()
        if fresh:
            self.log.configure(state="normal")
            self.log.delete("1.0", "end")
            self.log.configure(state="disabled")
        started = "Run started" if continue_from is None else "Run continued"
        self._write(f"{started}: {ws.series}, chapter {ws.chapter}")
        if self._tick_id is not None:
            self.after_cancel(self._tick_id)
        self._tick_id = self.after(TICK_MS, self._tick)

        def on_event(kind: str, node: str) -> None:  # worker thread
            if kind == "start" and self._stop.is_set():
                raise StopRun(node)
            self.app.jobs.post(self._stage_event, kind, node, time.time())

        return on_event

    def _stage_event(self, kind: str, node: str, when: float) -> None:
        tracking = self._tracking
        row = self.rows.get(node)
        if tracking is None or row is None:
            return
        title = STAGE_INFO[node][0]
        self._drain_calls(until=when)  # calls made before this event belong above it
        if kind == "start":
            tracking.update(stage=node, stage_started=when)
            row.runs += 1
            detail = ""
            if node == "fix":
                tracking["fix_rounds"] += 1
                detail = f"round {tracking['fix_rounds']}"
                self._write(f"QC raised tickets: fix round {tracking['fix_rounds']}", when=when)
            elif row.runs > 1:
                detail = f"pass {row.runs}"
            row.set("running", detail)
            self._write(f"{title} started", when=when)
            self._update_buttons()
        elif kind == "error":
            spent = max(when - tracking["stage_started"], 0.0)
            row.show_time(row.seconds + spent)
            row.set("failed", "failed")
            tracking.update(stage=None, failed=node)
            self._write(f"{title} failed after {spent:.1f} s", "error", when=when)
        else:
            spent = max(when - tracking["stage_started"], 0.0)
            row.seconds += spent
            row.show_time(row.seconds)
            final = services.stage_progress(tracking["ws"], node, tracking["stage_started"])
            if node == "fix":
                final = f"{tracking['fix_rounds']} round(s)"
            elif node == "human_review":
                final = ""
            elif row.runs > 1:
                final = f"{row.runs} passes"
            row.set("done", final)
            self._write(f"{title} finished in {spent:.1f} s", when=when)
            tracking["stage"] = None

    def _tick(self) -> None:
        self._tick_id = None
        tracking = self._tracking
        if tracking is None:
            return
        self.elapsed_var.set(services.format_duration(time.time() - tracking["started"]))
        # A short delay, so a stage event that is still in the queue is logged first.
        self._drain_calls(until=time.time() - 0.25)
        stage = tracking["stage"]
        if stage:
            row = self.rows[stage]
            row.show_time(row.seconds + time.time() - tracking["stage_started"])
            progress = services.stage_progress(tracking["ws"], stage, tracking["stage_started"])
            if progress and stage != "fix" and row.runs == 1:
                row.detail.configure(text=progress)
        self._tick_id = self.after(TICK_MS, self._tick)

    def _drain_calls(self, until: float | None = None) -> None:
        """Show the LLM calls logged so far (up to time `until`), each at its own time."""
        tracking = self._tracking
        if tracking is None:
            return
        waiting: list[dict[str, Any]] = tracking["calls"] + tracking["tail"].read()
        tracking["calls"] = []
        for record in waiting:
            when = float(record.get("ts") or 0)
            if until is not None and when > until:
                tracking["calls"].append(record)
            else:
                self._write("LLM  " + services.describe_call(record), "call", when=when or None)

    def finish(self, result: RunResult | None, error: BaseException | None) -> None:
        """Called on the main thread when the tracked run ends, however it ends."""
        tracking = self._tracking
        self._drain_calls()
        self._tracking = None
        if self._tick_id is not None:
            self.after_cancel(self._tick_id)
            self._tick_id = None
        total = time.time() - tracking["started"] if tracking else 0.0
        self.elapsed_var.set(services.format_duration(total))
        broken = (tracking or {}).get("failed")
        running = self.rows.get(broken) if broken else None
        if running is None:
            running = next((r for r in self.rows.values() if r.state == "running"), None)
        if isinstance(error, StopRun):
            stage = STAGE_INFO.get(str(error), (str(error), ""))[0]
            self._banner(
                "Stopped",
                f"Stopped before “{stage}”. Finished stages are saved. Press Continue to carry on.",
                theme.WARN,
            )
            self._write(f"Stopped before {stage}")
        elif error is not None:
            if running is not None and running.state != "failed":
                running.set("failed", "failed")
            where = f" at “{STAGE_INFO[running.node][0]}”" if running else ""
            self._banner(
                f"Run failed{where}",
                f"{type(error).__name__}: {error}\nThe full error is in the activity log. "
                "Fix the cause, then press Continue to retry from the stage that failed.",
                theme.DANGER,
            )
            self._write(f"Run failed{where}: {type(error).__name__}: {error}", "error")
            details = "".join(traceback.format_exception(type(error), error, error.__traceback__))
            self._write(details.rstrip(), "error", stamp=False)
        elif result is not None and result.waiting:
            count = len((result.interrupt or {}).get("tickets", []))
            self.rows["human_review"].set("waiting", "waiting for you")
            self._banner(
                "Waiting for your review",
                f"The pipeline paused after {services.format_duration(total)} with {count} open "
                "ticket(s). Check the pages on the Review tab, edit any line, then approve.",
                theme.WARN,
                review=True,
            )
            self._write(f"Paused for human review: {count} open ticket(s)")
        elif result is not None:
            report = result.report or {}
            rounds = int(report.get("qc_rounds") or 0)
            if rounds and self.rows["fix"].state == "pending":  # ran in an earlier session
                self.rows["fix"].set("done", f"{rounds} round(s)")
            for row in self.rows.values():
                if row.state == "pending":
                    row.set("skipped", "not needed")
            self._banner(
                "Chapter done",
                f"{report.get('pages', 0)} page(s), {report.get('blocks', 0)} line(s), "
                f"{report.get('qc_rounds', 0)} QC fix round(s), "
                f"{report.get('unresolved_tickets', 0)} unresolved ticket(s), "
                f"{report.get('llm_calls', 0)} LLM call(s). "
                f"Took {services.format_duration(total)}.",
                theme.OK,
                review=True,
                folder=True,
            )
            self._write("Chapter closed", "ok")
        self.app.reload()
        if result is not None and result.waiting:
            ws = tracking["ws"] if tracking else None
            if ws is not None and self.app.selection() != (ws.series, ws.chapter):
                self.app.open_chapter(ws.series, ws.chapter, tab="review")
            else:
                self.app.show_tab("review")

    # ---- small helpers
    def _banner(
        self,
        title: str,
        text: str,
        color: str = theme.INK,
        review: bool = False,
        folder: bool = False,
    ) -> None:
        self.banner_title.set(title)
        self.banner_text.set(text)
        self.banner_label.configure(foreground=color)
        self._hide_actions()
        if review:
            self.review_button.pack(side="left", padx=(0, 8))
        if folder:
            self.folder_button.pack(side="left")

    def _hide_actions(self) -> None:
        self.review_button.pack_forget()
        self.folder_button.pack_forget()

    def _write(
        self, text: str, tag: str = "", stamp: bool = True, when: float | None = None
    ) -> None:
        self.log.configure(state="normal")
        if stamp:
            clock = time.strftime("%H:%M:%S  ", time.localtime(when))
            self.log.insert("end", clock, "time")
        self.log.insert("end", text + "\n", tag)
        self.log.configure(state="disabled")
        self.log.see("end")
