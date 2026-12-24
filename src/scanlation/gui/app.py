"""The desktop app's main window: chapter picker, tabs, status bar.

Start it with `scanlate gui`. Each tab lives in its own module; this file owns what they
share (the selected series and chapter, the loaded config, the background job runner).
"""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from ..config import Config
from ..run_options import RunOptions
from . import services, theme
from .ab_tab import ABTab
from .eval_tab import EvalTab
from .jobs import JobRunner
from .library_tab import LibraryTab
from .memory_tab import MemoryTab
from .reader_tab import ReaderTab
from .review_tab import ReviewTab
from .run_tab import RunTab
from .services import ChapterView
from .setup_tab import SetupTab
from .widgets import path_row

CONFIG_TYPES = [("YAML config", "*.yaml *.yml"), ("All files", "*.*")]


class App(tk.Tk):
    def __init__(self, config_path: str | None = None, remember: bool = True):
        theme.enable_high_dpi()
        super().__init__()
        self.title("Scanlation pipeline")
        self.fonts = theme.apply(self)
        self.jobs = JobRunner(self)
        self.remember = remember
        self.settings = services.load_settings() if remember else {}
        self.view: ChapterView | None = None

        self.config_var = tk.StringVar(
            value=config_path or self.settings.get("config") or services.default_config_path()
        )
        self.series_var = tk.StringVar(value=self.settings.get("series", ""))
        self.chapter_var = tk.StringVar(value=self.settings.get("chapter", "1"))
        self.fake_var = tk.BooleanVar(value=bool(self.settings.get("fake", False)))
        self.status_var = tk.StringVar()
        self.job_var = tk.StringVar()
        self.work_var = tk.StringVar()

        self._build_header()
        self._build_status()  # packed before the tabs, so a short window never hides it
        self._build_tabs()

        screen = (self.winfo_screenwidth() - 40, self.winfo_screenheight() - 100)
        self.minsize(min(theme.px(1080), screen[0]), min(theme.px(720), screen[1]))
        default = f"{min(theme.px(1360), screen[0])}x{min(theme.px(860), screen[1])}"
        self.geometry(self.settings.get("geometry") or default)
        self.jobs.on_change(self._busy_changed)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.bind("<F5>", lambda _e: self.open_selection())
        self.reload()
        # Show Library when chapters exist; keep Run selected on an empty workspace.
        if not self.series_box.cget("values"):
            self.show_tab("run")

    # ---- layout
    def _build_header(self) -> None:
        bar = ttk.Frame(self, padding=(14, 12, 14, 4))
        bar.pack(fill="x")
        ttk.Label(bar, text="Series").grid(row=0, column=0, sticky="w")
        self.series_box = ttk.Combobox(bar, textvariable=self.series_var, width=28)
        self.series_box.grid(row=1, column=0, sticky="w", padx=(0, 10))
        ttk.Label(bar, text="Chapter").grid(row=0, column=1, sticky="w")
        self.chapter_box = ttk.Combobox(bar, textvariable=self.chapter_var, width=12)
        self.chapter_box.grid(row=1, column=1, sticky="w", padx=(0, 10))
        self.open_button = ttk.Button(bar, text="Open", command=self.open_selection)
        self.open_button.grid(row=1, column=2, sticky="w", padx=(0, 8))
        self.new_work_button = ttk.Button(bar, text="+ New work", command=self.new_work)
        self.new_work_button.grid(row=1, column=3, sticky="w", padx=(0, 24))

        ttk.Label(bar, text="Config file").grid(row=0, column=4, sticky="w")
        path_row(
            bar,
            self.config_var,
            kind="file",
            title="Choose the pipeline config",
            filetypes=CONFIG_TYPES,
            on_pick=self.open_selection,
        ).grid(row=1, column=4, sticky="ew", padx=(0, 18))
        bar.columnconfigure(4, weight=1)
        ttk.Checkbutton(
            bar,
            text="Fake models (no GPU)",
            variable=self.fake_var,
            command=self.open_selection,
        ).grid(row=1, column=5, sticky="e")

        self.series_box.bind("<<ComboboxSelected>>", lambda _e: self._series_picked())
        self.chapter_box.bind("<<ComboboxSelected>>", lambda _e: self.open_selection())
        for box in (self.series_box, self.chapter_box):
            box.bind("<Return>", lambda _e: self.open_selection())

    def _build_tabs(self) -> None:
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=(6, 0))
        self.library_tab = LibraryTab(self.notebook, self)
        self.run_tab = RunTab(self.notebook, self)
        self.review_tab = ReviewTab(self.notebook, self)
        self.reader_tab = ReaderTab(self.notebook, self)
        self.memory_tab = MemoryTab(self.notebook, self)
        self.eval_tab = EvalTab(self.notebook, self)
        self.ab_tab = ABTab(self.notebook, self)
        self.setup_tab = SetupTab(self.notebook, self)
        self.tabs = {
            "library": (self.library_tab, "Library"),
            "run": (self.run_tab, "Run"),
            "review": (self.review_tab, "Review"),
            "reader": (self.reader_tab, "Reader"),
            "memory": (self.memory_tab, "Series memory"),
            "eval": (self.eval_tab, "Evaluation"),
            "ab": (self.ab_tab, "Blind A/B"),
            "setup": (self.setup_tab, "Setup"),
        }
        for tab, title in self.tabs.values():
            self.notebook.add(tab, text=title)

    def _build_status(self) -> None:
        bar = ttk.Frame(self, padding=(14, 6, 14, 8))
        bar.pack(fill="x", side="bottom")
        self.status_label = ttk.Label(bar, textvariable=self.status_var, style="Muted.TLabel")
        self.status_label.pack(side="left")
        ttk.Label(bar, textvariable=self.work_var, style="Small.TLabel").pack(side="right")
        self.progress = ttk.Progressbar(bar, mode="indeterminate", length=theme.px(120))
        self.job_label = ttk.Label(bar, textvariable=self.job_var, style="Bold.TLabel")

    # ---- shared state
    def selection(self) -> tuple[str, str]:
        return self.series_var.get().strip(), self.chapter_var.get().strip()

    def load_config(
        self,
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
        """The config for the current settings and series. Raises if the file is missing or
        invalid, or (for_run) the mode is planned or not the series' mode."""
        return services.resolve_config(
            self.config_var.get(),
            self.fake_var.get(),
            preset,
            human_review,
            translator=translator,
            mode=mode,
            series=self.selection()[0] if series is None else series,
            source_lang=source_lang,
            target_lang=target_lang,
            options=options,
            for_run=for_run,
        )

    def chapter_config(self, series: str, chapter: str) -> Config:
        """The config a chapter ran with (its saved preset, review choice, translator, mode
        and run options), independent of the Run tab."""
        return services.chapter_config(
            self.config_var.get(),
            self.fake_var.get(),
            series,
            chapter,
        )

    def try_config(
        self, preset: str | None = None, human_review: str | None = None
    ) -> Config | None:
        try:
            return self.load_config(preset, human_review)
        except Exception as exc:  # noqa: BLE001 - any config problem is shown, not raised
            self.set_status(f"Config problem: {exc}", "error")
            return None

    def set_status(self, text: str, level: str = "info") -> None:
        styles = {"info": "Muted.TLabel", "ok": "Ok.TLabel", "error": "Error.TLabel"}
        self.status_label.configure(style=styles.get(level, "Muted.TLabel"))
        self.status_var.set(text)

    def show_tab(self, name: str) -> None:
        self.notebook.select(self.tabs[name][0])

    def current_tab(self) -> str:
        selected = self.notebook.select()
        return next((k for k, (tab, _) in self.tabs.items() if str(tab) == selected), "")

    # ---- loading
    def open_selection(self) -> None:
        """Load the series and chapter named in the header (the Open button, Enter, F5)."""
        if self.view is not None and self.selection() != (self.view.series, self.view.chapter):
            count = self.review_tab.edit_count()
            if count and not messagebox.askyesno(
                "Unsaved edits",
                f"You have {count} edit(s) on chapter {self.view.chapter} that are not applied "
                "yet. Discard them and open the other chapter?",
                parent=self,
            ):
                self.series_var.set(self.view.series)
                self.chapter_var.set(self.view.chapter)
                return
        self.reload()

    def open_chapter(
        self,
        series: str,
        chapter: str,
        tab: str | None = None,
        page_index: int | None = None,
    ) -> None:
        """Load a specific chapter into the header and optionally jump to a tab/page."""
        self.series_var.set(series)
        self.chapter_var.set(chapter)
        self.open_selection()
        if self.selection() != (series.strip(), chapter.strip()):
            return
        if tab is not None and tab in self.tabs:
            self.show_tab(tab)
            if tab == "review" and page_index is not None:
                self.review_tab.go_to_page(page_index)
            elif tab == "reader" and page_index is not None:
                self.reader_tab.go_to(page_index)

    def load_into_run(self, series: str, chapter: str) -> None:
        """Load a chapter into the Run tab and switch to it."""
        self.run_tab.load_target(series, chapter)
        self.show_tab("run")

    def new_work(self) -> None:
        """Reset the Run tab for a new series/chapter and show it."""
        self.run_tab.new_target()
        self.show_tab("run")

    def reload(self) -> None:
        """Read the selected chapter from disk again and refresh every tab."""
        cfg = self.try_config()
        if cfg is None:
            return
        series, chapter = self.selection()
        self.series_box.configure(values=services.series_names(cfg.work_dir))
        self.chapter_box.configure(values=services.chapter_names(cfg.work_dir, series))
        chapter_active = self.jobs.is_active(series, chapter) or (
            self.jobs.busy and not self.jobs.active_series
        )
        try:
            # While a run is active on this chapter its worker owns the checkpoint database.
            self.view = services.load_chapter(
                cfg, series, chapter, check_pending=not chapter_active
            )
        except Exception as exc:  # noqa: BLE001
            self.set_status(f"Could not load the chapter: {type(exc).__name__}: {exc}", "error")
            return
        self.work_var.set(f"Work folder: {Path(cfg.work_dir).resolve()}")
        for tab, _ in self.tabs.values():
            tab.refresh(self.view)
        if chapter_active:
            self.set_status(f"{series}, chapter {chapter}: run in progress.")
        else:
            self.set_status(self._describe(self.view))

    def _series_picked(self) -> None:
        cfg = self.try_config()
        if cfg is not None:
            chapters = services.chapter_names(cfg.work_dir, self.series_var.get())
            if chapters and self.chapter_var.get().strip() not in chapters:
                self.chapter_var.set(chapters[-1])
        self.open_selection()

    @staticmethod
    def _describe(view: ChapterView) -> str:
        if not view.series:
            return "Type a series name and a chapter, then run it on the Run tab."
        if not view.exists and view.pending is None:
            return f"{view.series}, chapter {view.chapter}: not run yet."
        lines = sum(len(p.blocks) for p in view.pages)
        text = f"{view.series}, chapter {view.chapter}: {len(view.pages)} page(s), {lines} line(s)."
        if view.waiting_for_review:
            text += " Waiting for your review."
        elif view.pending:
            text += f" Unfinished run, next stage: {services.STAGE_INFO[view.pending][0]}."
        return text

    # ---- jobs
    def _busy_changed(self) -> None:
        busy = self.jobs.busy
        if busy:
            self.job_var.set(self.jobs.name)
            self.progress.pack(side="right", padx=(10, 16))
            self.job_label.pack(side="right")
            self.progress.start(14)
        else:
            self.progress.stop()
            self.progress.pack_forget()
            self.job_label.pack_forget()
        for tab, _ in self.tabs.values():
            tab.set_busy(busy)

    def close(self) -> None:
        if self.jobs.busy and not messagebox.askyesno(
            "A run is in progress",
            "Close the app now? The stage that is running will be lost, but the run can be "
            "continued later from its last finished stage (Run tab, Continue).",
            parent=self,
        ):
            return
        edits = self.review_tab.edit_count()
        if edits and not messagebox.askyesno(
            "Unsaved edits",
            f"You have {edits} edit(s) on the Review tab that are not applied yet. Close and "
            "discard them?",
            parent=self,
        ):
            return
        if self.remember:
            series, chapter = self.selection()
            self.settings.update(
                config=self.config_var.get().strip(),
                series=series,
                chapter=chapter,
                fake=self.fake_var.get(),
                geometry=self.geometry(),
                **self.run_tab.remembered(),
            )
            services.save_settings(self.settings)
        self.jobs.close()
        self.destroy()


def launch(config_path: str | None = None) -> None:
    App(config_path).mainloop()
