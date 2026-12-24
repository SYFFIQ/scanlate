"""Blind A/B tab: the human study. Two systems' pages side by side, sides shuffled per page.

Votes go to a CSV that records which system won, never which side it was on. The
Evaluation tab turns that file into win rates and Krippendorff's alpha.
"""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import TYPE_CHECKING, Any

from ..ui import ab_current, ab_start, ab_vote
from . import theme
from .services import ChapterView
from .widgets import ImageView, auto_wrap, load_image, path_row

if TYPE_CHECKING:
    from .app import App


class ABTab(ttk.Frame):
    def __init__(self, master: tk.Misc, app: App):
        super().__init__(master, padding=14)
        self.app = app
        self.study: dict[str, Any] = {}
        self.dir_a = tk.StringVar()
        self.dir_b = tk.StringVar()
        self.rater = tk.StringVar()
        self.votes = tk.StringVar()
        self.progress_var = tk.StringVar(
            value="Choose two folders of typeset pages with matching file names (for example "
            "the full pipeline and the B1 baseline), enter the rater's name and press Start."
        )

        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)
        self._build_form().grid(row=0, column=0, sticky="ew")
        self.progress_label = auto_wrap(
            ttk.Label(
                self,
                textvariable=self.progress_var,
                style="Muted.TLabel",
                wraplength=theme.px(1100),
            )
        )
        self.progress_label.grid(row=1, column=0, sticky="ew", pady=(10, 8))

        images = ttk.Frame(self)
        images.grid(row=2, column=0, sticky="nsew")
        images.columnconfigure(0, weight=1, uniform="side")
        images.columnconfigure(1, weight=1, uniform="side")
        images.rowconfigure(0, weight=1)
        self.left = ImageView(images)
        self.left.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.right = ImageView(images)
        self.right.grid(row=0, column=1, sticky="nsew", padx=(6, 0))

        buttons = ttk.Frame(self)
        buttons.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        for column in range(3):
            buttons.columnconfigure(column, weight=1, uniform="vote")
        self.vote_buttons = []
        for column, (choice, label) in enumerate(
            (
                ("left", "Left is better  (←)"),
                ("tie", "No difference  (↓)"),
                ("right", "Right is better  (→)"),
            )
        ):
            button = ttk.Button(
                buttons, text=label, command=lambda c=choice: self.vote(c), state="disabled"
            )
            button.grid(row=0, column=column, sticky="ew", padx=4)
            self.vote_buttons.append(button)

        top = self.winfo_toplevel()
        for key, choice in (("<Left>", "left"), ("<Right>", "right"), ("<Down>", "tie")):
            top.bind(key, lambda event, c=choice: self._key(event, c), add="+")

    def _build_form(self) -> ttk.Frame:
        form = ttk.Frame(self)
        for column, weight in ((0, 3), (1, 3), (3, 2)):
            form.columnconfigure(column, weight=weight)
        ttk.Label(form, text="System A folder").grid(row=0, column=0, sticky="w")
        ttk.Label(form, text="System B folder").grid(row=0, column=1, sticky="w")
        ttk.Label(form, text="Rater name").grid(row=0, column=2, sticky="w")
        ttk.Label(form, text="Votes file (CSV, appended to)").grid(row=0, column=3, sticky="w")
        path_row(form, self.dir_a, kind="folder", title="System A pages").grid(
            row=1, column=0, sticky="ew", padx=(0, 10)
        )
        path_row(form, self.dir_b, kind="folder", title="System B pages").grid(
            row=1, column=1, sticky="ew", padx=(0, 10)
        )
        ttk.Entry(form, textvariable=self.rater, width=16).grid(
            row=1, column=2, sticky="ew", padx=(0, 10)
        )
        path_row(
            form,
            self.votes,
            kind="save",
            title="Votes CSV",
            filetypes=[("CSV", "*.csv")],
        ).grid(row=1, column=3, sticky="ew", padx=(0, 10))
        ttk.Button(form, text="Start", style="Accent.TButton", command=self.start).grid(
            row=1, column=4
        )
        return form

    # ---- app hooks
    def refresh(self, view: ChapterView) -> None:
        if not self.votes.get().strip():
            self.votes.set(str(Path(view.cfg.work_dir) / "ab_votes.csv"))
        if not self.dir_a.get().strip() and (view.ws.root / "typeset").is_dir():
            self.dir_a.set(str(view.ws.root / "typeset"))

    def set_busy(self, busy: bool) -> None:
        pass

    # ---- the study
    def start(self) -> None:
        try:
            self.study = ab_start(
                self.dir_a.get(), self.dir_b.get(), self.rater.get(), self.votes.get()
            )
        except ValueError as exc:
            self.study = {}
            self._message(str(exc), error=True)
            self._show()
            return
        self._show()

    def vote(self, choice: str) -> None:
        if not self._active():
            return
        try:
            self.study = ab_vote(self.study, choice)
        except OSError as exc:
            self._message(f"Could not write the votes file: {exc}", error=True)
            return
        self._show()

    def _active(self) -> bool:
        return bool(self.study) and self.study["index"] < len(self.study["items"])

    def _show(self) -> None:
        active = self._active()
        for button in self.vote_buttons:
            button.configure(state="normal" if active else "disabled")
        if not self.study:
            self.left.show(None)
            self.right.show(None)
            return
        left, right, text = ab_current(self.study)
        self.left.show(load_image(Path(left)) if left else None)
        self.right.show(load_image(Path(right)) if right else None)
        if active:
            text += ". Which page reads better? Judge the translation and the lettering."
        else:
            text += f" Votes saved to {self.study['csv']}."
        self._message(text)

    def _message(self, text: str, error: bool = False) -> None:
        self.progress_label.configure(style="Error.TLabel" if error else "Muted.TLabel")
        self.progress_var.set(text)

    def _key(self, event: tk.Event, choice: str) -> None:
        typing = isinstance(event.widget, (tk.Entry, ttk.Entry, tk.Text, ttk.Combobox))
        if self.app.current_tab() == "ab" and not typing:
            self.vote(choice)
