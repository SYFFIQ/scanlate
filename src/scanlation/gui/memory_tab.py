"""Series memory tab: glossary, characters and chapter summaries of the selected series."""

from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, ttk
from typing import TYPE_CHECKING

from ..memory import Character, GlossaryEntry, SeriesMemory
from ..web import panels
from ..workspace import slug
from . import services, theme
from .services import ChapterView, MemoryView
from .widgets import fill_table, make_table, readonly_text, set_text

if TYPE_CHECKING:
    from .app import App

FILTERS = ("All terms", "locked", "proposed", "deprecated")


class MemoryTab(ttk.Frame):
    def __init__(self, master: tk.Misc, app: App):
        super().__init__(master, padding=14)
        self.app = app
        self.view: ChapterView | None = None
        self.memory = MemoryView()
        self._shown: list[GlossaryEntry] = []
        self._load_error = False

        self.summary_var = tk.StringVar()
        self.filter_var = tk.StringVar(value=FILTERS[0])
        self.search_var = tk.StringVar()
        self.term_var = tk.StringVar()
        self.translation_var = tk.StringVar()
        self.message_var = tk.StringVar()

        self.columnconfigure(0, weight=3)
        self.columnconfigure(1, weight=2)
        self.rowconfigure(1, weight=1)
        ttk.Label(self, textvariable=self.summary_var, style="Muted.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 10)
        )
        self._build_glossary().grid(row=1, column=0, sticky="nsew", padx=(0, 14))
        self._build_side().grid(row=1, column=1, sticky="nsew")
        self.search_var.trace_add("write", lambda *_: self._fill_glossary())

    def _build_glossary(self) -> ttk.Frame:
        frame = ttk.Frame(self)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(1, weight=1)
        head = ttk.Frame(frame)
        head.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        ttk.Label(head, text="Glossary", style="Heading.TLabel").pack(side="left")
        self.export_csv_button = ttk.Button(head, text="Export CSV…", command=self.export_csv)
        self.export_csv_button.pack(side="left", padx=(10, 4))
        self.import_csv_button = ttk.Button(head, text="Import CSV…", command=self.import_csv)
        self.import_csv_button.pack(side="left")
        ttk.Entry(head, textvariable=self.search_var, width=22).pack(side="right")
        ttk.Label(head, text="Search", style="Muted.TLabel").pack(side="right", padx=(12, 6))
        choice = ttk.Combobox(
            head, textvariable=self.filter_var, values=FILTERS, state="readonly", width=12
        )
        choice.pack(side="right")
        choice.bind("<<ComboboxSelected>>", lambda _e: self._fill_glossary())

        table, self.glossary = make_table(
            frame,
            [
                ("status", "Status", 86, False),
                ("seen", "Seen", 48, False),
                ("term", "Term", 150, True),
                ("translation", "Translation", 190, True),
                ("type", "Type", 70, False),
                ("note", "Note", 160, True),
            ],
            height=12,
        )
        table.grid(row=1, column=0, sticky="nsew")
        self.glossary.tag_configure("locked", foreground=theme.INK)
        self.glossary.tag_configure("proposed", foreground=theme.ACCENT)
        self.glossary.tag_configure("deprecated", foreground=theme.MUTED)
        self.glossary.bind("<<TreeviewSelect>>", lambda _e: self._term_picked())

        form = ttk.LabelFrame(frame, text="Lock or change a term")
        form.grid(row=2, column=0, sticky="ew", pady=(12, 0))
        form.columnconfigure(1, weight=1)
        form.columnconfigure(3, weight=1)
        ttk.Label(form, text="Term").grid(row=0, column=0, sticky="w", padx=(0, 6))
        ttk.Entry(form, textvariable=self.term_var).grid(row=0, column=1, sticky="ew")
        ttk.Label(form, text="Translation").grid(row=0, column=2, sticky="w", padx=(12, 6))
        entry = ttk.Entry(form, textvariable=self.translation_var)
        entry.grid(row=0, column=3, sticky="ew")
        entry.bind("<Return>", lambda _e: self.lock())
        self.lock_button = ttk.Button(
            form, text="Lock term", style="Accent.TButton", command=self.lock
        )
        self.lock_button.grid(row=0, column=4, padx=(12, 0))
        ttk.Label(
            form,
            text="A locked term is a rule for the translator, and QC checks it on every page. "
            "Locking a different translation retires the old one and lists the approved lines "
            "that still use it.",
            style="Small.TLabel",
            wraplength=theme.px(640),
        ).grid(row=1, column=0, columnspan=5, sticky="w", pady=(8, 0))
        self.message_label = ttk.Label(
            form, textvariable=self.message_var, style="Ok.TLabel", wraplength=theme.px(640)
        )
        self.message_label.grid(row=2, column=0, columnspan=5, sticky="w", pady=(6, 0))
        return frame

    def _build_side(self) -> ttk.Frame:
        frame = ttk.Frame(self)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(1, weight=1)
        frame.rowconfigure(4, weight=1)
        ttk.Label(frame, text="Characters", style="Heading.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 6)
        )
        table, self.characters = make_table(
            frame,
            [
                ("name", "Name", 90, False),
                ("source", "Source name", 90, False),
                ("style", "Speech style", 130, True),
                ("notes", "Notes", 170, True),
            ],
            height=6,
        )
        table.grid(row=1, column=0, sticky="nsew")
        char_btns = ttk.Frame(frame)
        char_btns.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        self.edit_char_button = ttk.Button(
            char_btns, text="Edit / Rename…", command=self.open_character_dialog
        )
        self.edit_char_button.pack(side="left")
        self.delete_char_button = ttk.Button(
            char_btns, text="Delete", command=self.delete_selected_character
        )
        self.delete_char_button.pack(side="left", padx=(6, 0))
        ttk.Label(frame, text="Chapter summaries", style="Heading.TLabel").grid(
            row=3, column=0, sticky="w", pady=(14, 6)
        )
        box, self.summaries = readonly_text(frame, height=8)
        box.grid(row=4, column=0, sticky="nsew")
        self.summaries.tag_configure("chapter", font=self.app.fonts["bold"])
        return frame

    # ---- app hooks
    def refresh(self, view: ChapterView) -> None:
        self.view = view
        try:
            self.memory = services.load_memory(view.cfg, view.series)
        except Exception as exc:  # noqa: BLE001 - e.g. the database is locked by a run
            self._load_error = True
            self.memory = MemoryView()
            self.summary_var.set(f"Could not read the series memory: {exc}")
            self._fill_glossary()
            fill_table(self.characters, [])
            set_text(self.summaries, "")
            self._update_write_state()
            return
        self._load_error = False
        memory = self.memory
        if not view.series:
            self.summary_var.set("Pick a series at the top to see its memory.")
        elif not memory.exists:
            self.summary_var.set(
                f"{view.series} has no memory yet. It is created when a chapter runs and "
                "filled in when the chapter closes."
            )
        else:
            locked = sum(1 for e in memory.glossary if e.status == "locked")
            hits, total = memory.consistency
            parts = [
                view.series,
                f"{len(memory.glossary)} term(s), {locked} locked",
                f"{len(memory.characters)} character(s)",
                f"{memory.approved_lines} approved line(s)",
            ]
            if total:
                parts.append(f"name consistency {hits}/{total} ({hits / total:.0%})")
            self.summary_var.set("  ·  ".join(parts))
        self._fill_glossary()
        fill_table(
            self.characters,
            [(c.name, c.source_name, c.speech_style, c.notes) for c in memory.characters],
        )
        self.summaries.configure(state="normal")
        self.summaries.delete("1.0", "end")
        for chapter, summary in memory.summaries:
            self.summaries.insert("end", f"Chapter {chapter}\n", "chapter")
            self.summaries.insert("end", summary + "\n\n")
        self.summaries.configure(state="disabled")
        if not memory.summaries:
            set_text(self.summaries, "No chapter has been closed yet." if memory.exists else "")
        self._update_write_state()

    def set_busy(self, busy: bool) -> None:
        del busy
        self._update_write_state()

    def _series_locked(self) -> bool:
        view = self.view
        if view is None or not view.series:
            return False
        return self.app.jobs.is_active(view.series) or (
            self.app.jobs.busy and not self.app.jobs.active_series
        )

    def _update_write_state(self) -> None:
        locked = self._series_locked() or self._load_error
        has_series = self.view is not None and bool(self.view.series.strip())
        has_memory = has_series and self.memory.exists
        self.lock_button.configure(state="disabled" if locked else "normal")
        self.import_csv_button.configure(state="disabled" if locked or not has_series else "normal")
        self.edit_char_button.configure(state="disabled" if locked or not has_memory else "normal")
        self.delete_char_button.configure(
            state="disabled" if locked or not has_memory else "normal"
        )
        self.export_csv_button.configure(state="normal" if has_memory else "disabled")

    # ---- events
    def _fill_glossary(self) -> None:
        wanted = self.filter_var.get()
        needle = self.search_var.get().strip().lower()
        self._shown = [
            e
            for e in self.memory.glossary
            if (wanted == FILTERS[0] or e.status == wanted)
            and (not needle or needle in e.term.lower() or needle in e.translation.lower())
        ]
        fill_table(
            self.glossary,
            [(e.status, e.seen_count, e.term, e.translation, e.type, e.note) for e in self._shown],
            [(e.status,) for e in self._shown],
        )

    def _term_picked(self) -> None:
        selected = self.glossary.selection()
        if selected and int(selected[0]) < len(self._shown):
            entry = self._shown[int(selected[0])]
            self.term_var.set(entry.term)
            self.translation_var.set(entry.translation)

    def lock(self) -> None:
        if self.view is None or self._series_locked():
            return
        try:
            message = services.lock_term(
                self.view.cfg, self.view.series, self.term_var.get(), self.translation_var.get()
            )
        except Exception as exc:  # noqa: BLE001 - shown under the form
            self.message_label.configure(style="Error.TLabel")
            self.message_var.set(str(exc))
            return
        self.refresh(self.view)
        self.message_label.configure(style="Ok.TLabel")
        self.message_var.set(message)

    def export_csv(self, path: str | None = None) -> None:
        if self.view is None or not self.view.series.strip():
            self.message_label.configure(style="Error.TLabel")
            self.message_var.set("Pick a series first.")
            return
        db = services.memory_db(self.view.cfg, self.view.series)
        if not db.exists():
            self.message_label.configure(style="Error.TLabel")
            self.message_var.set("This series has no memory yet.")
            return
        target = path
        if target is None:
            target = filedialog.asksaveasfilename(
                parent=self,
                title="Export glossary CSV",
                initialfile=f"{slug(self.view.series)}_glossary.csv",
                defaultextension=".csv",
                filetypes=[("CSV", "*.csv"), ("All files", "*.*")],
            )
        if not target:
            return
        memory = SeriesMemory(db)
        try:
            count = memory.export_glossary_csv(target)
        except OSError as exc:
            self.message_label.configure(style="Error.TLabel")
            self.message_var.set(f"Could not export CSV: {exc}")
            return
        finally:
            memory.close()
        self.message_label.configure(style="Ok.TLabel")
        self.message_var.set(f"Exported {count} term(s) to {target}.")

    def import_csv(self, path: str | None = None) -> None:
        if self.view is None or not self.view.series.strip():
            self.message_label.configure(style="Error.TLabel")
            self.message_var.set("Pick a series first.")
            return
        if self._series_locked():
            self.message_label.configure(style="Error.TLabel")
            self.message_var.set("Wait for the active run on this series to finish.")
            return
        target = path
        if target is None:
            target = filedialog.askopenfilename(
                parent=self,
                title="Import glossary CSV",
                filetypes=[("CSV", "*.csv"), ("All files", "*.*")],
            )
        if not target:
            return
        try:
            message = panels.import_glossary(self.view.cfg, self.view.series, target)
        except Exception as exc:  # noqa: BLE001 - shown under the form
            self.message_label.configure(style="Error.TLabel")
            self.message_var.set(f"Could not import CSV: {exc}")
            return
        self.refresh(self.view)
        self.message_label.configure(style="Ok.TLabel")
        self.message_var.set(message)

    def _selected_character(self) -> Character | None:
        selected = self.characters.selection()
        if selected and int(selected[0]) < len(self.memory.characters):
            return self.memory.characters[int(selected[0])]
        return None

    def edit_selected_character(
        self,
        *,
        new_name: str | None = None,
        source_name: str | None = None,
        speech_style: str | None = None,
        notes: str | None = None,
        name: str | None = None,
    ) -> str | None:
        if self.view is None or not self.view.series.strip() or self._series_locked():
            self.message_label.configure(style="Error.TLabel")
            self.message_var.set("Cannot edit characters right now.")
            return None
        char = self._selected_character()
        target_name = name if name is not None else (char.name if char is not None else None)
        if not target_name:
            self.message_label.configure(style="Error.TLabel")
            self.message_var.set("Select a character first.")
            return None
        try:
            message = services.edit_character(
                self.view.cfg,
                self.view.series,
                target_name,
                new_name=new_name,
                source_name=source_name,
                speech_style=speech_style,
                notes=notes,
            )
        except Exception as exc:  # noqa: BLE001
            self.message_label.configure(style="Error.TLabel")
            self.message_var.set(str(exc))
            return None
        self.refresh(self.view)
        self.message_label.configure(style="Ok.TLabel")
        self.message_var.set(message)
        return message

    def delete_selected_character(self, name: str | None = None) -> bool:
        if self.view is None or not self.view.series.strip() or self._series_locked():
            return False
        char = self._selected_character()
        target_name = name if name is not None else (char.name if char is not None else None)
        if not target_name:
            self.message_label.configure(style="Error.TLabel")
            self.message_var.set("Select a character first.")
            return False
        try:
            deleted = services.delete_character(self.view.cfg, self.view.series, target_name)
        except Exception as exc:  # noqa: BLE001
            self.message_label.configure(style="Error.TLabel")
            self.message_var.set(str(exc))
            return False
        self.refresh(self.view)
        self.message_label.configure(style="Ok.TLabel" if deleted else "Error.TLabel")
        self.message_var.set(
            f"Deleted character '{target_name}'."
            if deleted
            else f"Character '{target_name}' not found."
        )
        return deleted

    def open_character_dialog(self) -> None:
        if self.view is None or self._series_locked():
            return
        char = self._selected_character()
        if char is None:
            self.message_label.configure(style="Error.TLabel")
            self.message_var.set("Select a character first.")
            return
        dialog = tk.Toplevel(self)
        dialog.title(f"Edit character: {char.name}")
        dialog.transient(self.winfo_toplevel())
        dialog.grab_set()
        body = ttk.Frame(dialog, padding=14)
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)

        name_var = tk.StringVar(value=char.name)
        source_var = tk.StringVar(value=char.source_name)
        style_var = tk.StringVar(value=char.speech_style)
        notes_var = tk.StringVar(value=char.notes)
        for row, (label, var) in enumerate(
            (
                ("Name", name_var),
                ("Source name", source_var),
                ("Speech style", style_var),
                ("Notes", notes_var),
            )
        ):
            ttk.Label(body, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=4)
            ttk.Entry(body, textvariable=var, width=36).grid(row=row, column=1, sticky="ew", pady=4)

        err_var = tk.StringVar()
        ttk.Label(body, textvariable=err_var, style="Error.TLabel", wraplength=320).grid(
            row=4, column=0, columnspan=2, sticky="w", pady=(6, 0)
        )

        buttons = ttk.Frame(body)
        buttons.grid(row=5, column=0, columnspan=2, sticky="e", pady=(10, 0))
        ttk.Button(buttons, text="Cancel", command=dialog.destroy).pack(side="right", padx=(6, 0))

        def save() -> None:
            result = self.edit_selected_character(
                name=char.name,
                new_name=name_var.get(),
                source_name=source_var.get(),
                speech_style=style_var.get(),
                notes=notes_var.get(),
            )
            if result is None:
                err_var.set(self.message_var.get() or "Could not save character.")
                return
            dialog.destroy()

        ttk.Button(buttons, text="Save", style="Accent.TButton", command=save).pack(side="right")
