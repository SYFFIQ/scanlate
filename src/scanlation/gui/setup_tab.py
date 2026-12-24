"""Setup tab: what the config file says, and whether the machine is ready for a real run."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import TYPE_CHECKING

from ..doctor import Check, problems, run_checks
from . import services, theme
from .services import ChapterView
from .widgets import auto_wrap, fill_table, make_table, readonly_text

if TYPE_CHECKING:
    from .app import App

MARKS = {"ok": "OK", "fail": "Problem", "note": "Note"}


class SetupTab(ttk.Frame):
    def __init__(self, master: tk.Misc, app: App):
        super().__init__(master, padding=14)
        self.app = app
        self.view: ChapterView | None = None
        self.result_var = tk.StringVar(
            value="Checks the Python packages, model files, fonts and model servers that the "
            "current config needs. Run it before the first real chapter."
        )

        self.columnconfigure(0, weight=1, uniform="half")
        self.columnconfigure(1, weight=1, uniform="half")
        self.rowconfigure(1, weight=1)

        head = ttk.Frame(self)
        head.grid(row=0, column=0, sticky="ew", padx=(0, 14), pady=(0, 6))
        ttk.Label(head, text="Current configuration", style="Heading.TLabel").pack(side="left")
        ttk.Button(head, text="Open work folder", command=self._open_work).pack(side="right")
        ttk.Button(head, text="Open config file", command=self._open_config).pack(
            side="right", padx=(0, 6)
        )
        table, self.config_table = make_table(
            self, [("setting", "Setting", 170, False), ("value", "Value", 380, True)], height=18
        )
        table.grid(row=1, column=0, sticky="nsew", padx=(0, 14))
        ttk.Label(
            self,
            text="Models, switches and paths are set in the YAML config file. Edit it in any "
            "text editor, then press Open at the top (or F5) to load the changes.",
            style="Small.TLabel",
            wraplength=theme.px(600),
        ).grid(row=2, column=0, sticky="w", pady=(8, 0))

        head = ttk.Frame(self)
        head.grid(row=0, column=1, sticky="ew", pady=(0, 6))
        ttk.Label(head, text="Ready for a real run?", style="Heading.TLabel").pack(side="left")
        self.check_button = ttk.Button(
            head, text="Run checks", style="Accent.TButton", command=self.run_checks
        )
        self.check_button.pack(side="right")
        # A text box, not a table: the checks carry advice ("ollama pull ...") that has to
        # be readable in full and easy to copy.
        box, self.checks = readonly_text(self, height=18)
        box.grid(row=1, column=1, sticky="nsew")
        indent = theme.px(86)
        self.checks.configure(tabs=(indent,))
        self.checks.tag_configure("section", font=self.app.fonts["bold"], spacing1=theme.px(10))
        for level, color in (("ok", theme.OK), ("fail", theme.DANGER), ("note", theme.MUTED)):
            self.checks.tag_configure(
                level, foreground=color, lmargin1=theme.px(8), lmargin2=indent
            )
        self.result_label = auto_wrap(
            ttk.Label(
                self, textvariable=self.result_var, style="Small.TLabel", wraplength=theme.px(600)
            )
        )
        self.result_label.grid(row=2, column=1, sticky="ew", pady=(8, 0))

    # ---- app hooks
    def refresh(self, view: ChapterView) -> None:
        self.view = view
        rows = services.config_rows(
            view.cfg, self.app.config_var.get().strip(), self.app.fake_var.get()
        )
        fill_table(self.config_table, rows)

    def set_busy(self, busy: bool) -> None:
        pass

    # ---- actions
    def run_checks(self) -> None:
        cfg = self.app.try_config()
        if cfg is None:
            return
        self.check_button.configure(state="disabled")
        self.result_label.configure(style="Small.TLabel")
        self.result_var.set("Checking… model servers get up to 5 seconds each to answer.")

        def done(checks: list[Check]) -> None:
            self.check_button.configure(state="normal")
            self.checks.configure(state="normal")
            self.checks.delete("1.0", "end")
            section = ""
            for check in checks:
                if check.section != section:
                    section = check.section
                    self.checks.insert("end", section + "\n", "section")
                self.checks.insert("end", f"{MARKS[check.level]}\t{check.text}\n", check.level)
            self.checks.configure(state="disabled")
            failed = problems(checks)
            self.result_label.configure(style="Error.TLabel" if failed else "Ok.TLabel")
            if failed:
                self.result_var.set(f"{failed} problem(s) to fix before a real run.")
            elif self.app.fake_var.get():
                self.result_var.set(
                    "All good for fake models. Untick “Fake models” at the top and run the "
                    "checks again before a real run."
                )
            else:
                self.result_var.set("All good.")

        def failed(error: BaseException) -> None:
            self.check_button.configure(state="normal")
            self.result_label.configure(style="Error.TLabel")
            self.result_var.set(f"The checks could not run: {type(error).__name__}: {error}")

        self.app.jobs.side(lambda: run_checks(cfg), done, failed)

    def _open_config(self) -> None:
        path = self.app.config_var.get().strip()
        if path and Path(path).is_file():
            services.open_path(path)
        else:
            self.app.set_status("No config file is set: the built-in defaults are in use.")

    def _open_work(self) -> None:
        if self.view is not None:
            folder = Path(self.view.cfg.work_dir)
            folder.mkdir(parents=True, exist_ok=True)
            services.open_path(folder)
