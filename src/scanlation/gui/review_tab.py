"""Review tab: look at each page, read the script next to it, edit lines, settle tickets.

Click a text box on the page (or a row in the script) to select a line. Edits are held
until you press the button in the top bar: that approves a run that waits for review, or
re-typesets the edited pages of a finished chapter.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import TYPE_CHECKING, Any

from PIL import Image

from ..deps import build_deps
from ..schema import BBox, PageScript, TextBlock, Ticket
from ..web import editor
from . import services, theme
from .reader_tab import _unbind_one, is_typing_widget, safe_focus_get
from .services import STAGE_INFO, ChapterView, ReviewOutcome
from .widgets import Box, ImageView, fill_table, load_image, make_table, one_line

if TYPE_CHECKING:
    from .app import App

_POPDOWN_FOCUS = object()

VIEWS = (
    ("typeset", "Typeset"),
    ("raw", "Raw"),
    ("clean", "Clean"),
    ("mask", "Mask"),
    ("compare", "Raw | Typeset"),
)
COMPARE_GAP = 24


class ReviewTab(ttk.Frame):
    def __init__(self, master: tk.Misc, app: App):
        super().__init__(master, padding=(14, 10, 14, 10))
        self.app = app
        self.view: ChapterView | None = None
        self.page_index = 0
        self.block_id: str | None = None
        self.edits: dict[tuple[str, str], str] = {}  # (page_id, block_id) -> new translation
        self._images: dict[str, Image.Image | None] = {}
        self._loading = False
        self._busy = False
        self._ticket_rows: list[Ticket] = []
        self._risky_rows: list[services.RiskyLine] = []

        self.state_title = tk.StringVar()
        self.state_text = tk.StringVar()
        self.kind_var = tk.StringVar(value="typeset")
        self.tool_var = tk.StringVar(value="pick")
        self.new_kind_var = tk.StringVar(value="dialogue")
        self.boxes_var = tk.BooleanVar(value=True)
        self.panels_var = tk.BooleanVar(value=False)
        self.page_var = tk.StringVar()
        self.meta_var = tk.StringVar()
        self.source_var = tk.StringVar()
        self.count_var = tk.StringVar()
        self.draft_var = tk.StringVar()
        self.editor_kind_var = tk.StringVar(value="dialogue")
        self.font_size_var = tk.StringVar()
        self.confirm_delete_var = tk.BooleanVar(value=False)
        self.light_open_var = tk.BooleanVar(value=True)
        self.risky_summary_var = tk.StringVar(value="")
        self.ticket_var = tk.StringVar()
        self.page_only_var = tk.BooleanVar(value=False)

        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self._build_bar().grid(row=0, column=0, sticky="ew", pady=(0, 10))
        self.panes = ttk.Panedwindow(self, orient="horizontal")
        self.panes.grid(row=1, column=0, sticky="nsew")
        self.panes.add(self._build_pages(self.panes), weight=0)
        self.panes.add(self._build_image(self.panes), weight=3)
        self.panes.add(self._build_script(self.panes), weight=2)
        self._sashes_set = False
        self.panes.bind("<Configure>", self._place_sashes)

        self._app_binds: list[tuple[str, str]] = []
        for seq in ("<KeyPress-j>", "<KeyPress-J>", "<KeyPress-k>", "<KeyPress-K>"):
            funcid = self.app.bind(seq, self._on_app_key, add="+")
            if funcid:
                self._app_binds.append((seq, funcid))

        self._sync_controls()

    def destroy(self) -> None:
        for seq, funcid in self._app_binds:
            _unbind_one(self.app, seq, funcid)
        self._app_binds.clear()
        super().destroy()

    def _place_sashes(self, event: tk.Event) -> None:
        """Give the page image about half the width the first time the tab is laid out.
        After that the dividers stay where the user drags them."""
        if self._sashes_set or event.width < theme.px(600):
            return
        self._sashes_set = True
        pages = theme.px(186)
        self.panes.sashpos(0, pages)
        self.panes.sashpos(1, pages + int((event.width - pages) * 0.54))

    # ---- layout
    def _build_bar(self) -> ttk.Frame:
        bar = ttk.Frame(self)
        bar.columnconfigure(0, weight=1)
        self.state_label = ttk.Label(bar, textvariable=self.state_title, style="Heading.TLabel")
        self.state_label.grid(row=0, column=0, sticky="w")
        ttk.Label(bar, textvariable=self.state_text, style="Muted.TLabel").grid(
            row=1, column=0, sticky="w"
        )
        self.discard_button = ttk.Button(bar, text="Discard edits", command=self.discard_edits)
        self.discard_button.grid(row=0, column=1, rowspan=2, padx=(0, 8))
        self.apply_button = ttk.Button(
            bar, text="Apply edits", style="Accent.TButton", command=self.submit
        )
        self.apply_button.grid(row=0, column=2, rowspan=2)
        return bar

    def _build_pages(self, parent: tk.Misc) -> ttk.Frame:
        frame = ttk.Frame(parent, padding=(0, 0, 8, 0))
        frame.rowconfigure(1, weight=1)
        frame.columnconfigure(0, weight=1)
        ttk.Label(frame, text="Pages", style="Heading.TLabel").grid(row=0, column=0, sticky="w")
        table, self.pages = make_table(
            frame,
            [
                ("page", "Page", 58, False),
                ("lines", "Lines", 46, False),
                ("open", "Open", 46, True),
            ],
            height=12,
        )
        table.grid(row=1, column=0, sticky="nsew", pady=(4, 0))
        self.pages.tag_configure("open", foreground=theme.DANGER)
        self.pages.bind("<<TreeviewSelect>>", lambda _e: self._page_picked())
        return frame

    def _build_image(self, parent: tk.Misc) -> ttk.Frame:
        frame = ttk.Frame(parent, padding=(4, 0, 8, 0))
        frame.rowconfigure(2, weight=1)
        frame.columnconfigure(0, weight=1)
        tools = ttk.Frame(frame)
        tools.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        for kind, label in VIEWS:
            ttk.Radiobutton(
                tools,
                text=label,
                value=kind,
                variable=self.kind_var,
                style="Toolbutton",
                command=self._view_changed,
            ).pack(side="left", padx=(0, 2))
        ttk.Checkbutton(
            tools, text="Line boxes", variable=self.boxes_var, command=self._show_page
        ).pack(side="right")
        ttk.Checkbutton(
            tools, text="Panels", variable=self.panels_var, command=self._show_page
        ).pack(side="right", padx=(0, 8))

        draw_bar = ttk.Frame(frame)
        draw_bar.grid(row=1, column=0, sticky="ew", pady=(0, 6))
        self.pick_tool_button = ttk.Radiobutton(
            draw_bar,
            text="Pick a line",
            value="pick",
            variable=self.tool_var,
            style="Toolbutton",
            command=self._tool_changed,
        )
        self.pick_tool_button.pack(side="left", padx=(0, 2))
        self.draw_tool_button = ttk.Radiobutton(
            draw_bar,
            text="Draw a box",
            value="draw",
            variable=self.tool_var,
            style="Toolbutton",
            command=self._tool_changed,
        )
        self.draw_tool_button.pack(side="left", padx=(0, 10))
        ttk.Label(draw_bar, text="Drawn box kind", style="Muted.TLabel").pack(
            side="left", padx=(0, 6)
        )
        self.new_kind_box = ttk.Combobox(
            draw_bar,
            textvariable=self.new_kind_var,
            values=editor.KINDS,
            state="readonly",
            width=12,
        )
        self.new_kind_box.pack(side="left")

        self.image = ImageView(frame, on_box=self._box_clicked, on_draw=self.on_box_drawn)
        self.image.grid(row=2, column=0, sticky="nsew")
        nav = ttk.Frame(frame)
        nav.grid(row=3, column=0, sticky="ew", pady=(6, 0))
        self.prev_button = ttk.Button(nav, text="Previous", command=lambda: self._step_page(-1))
        self.prev_button.pack(side="left")
        self.next_button = ttk.Button(nav, text="Next", command=lambda: self._step_page(1))
        self.next_button.pack(side="left", padx=(6, 12))
        for text, command in (
            ("+", lambda: self.image.zoom_step(1)),
            ("−", lambda: self.image.zoom_step(-1)),
            ("100%", lambda: self.image.zoom_to(1.0)),
            ("Fit", self.image.zoom_fit),
        ):
            ttk.Button(nav, text=text, command=command, width=len(text) + 1, padding=(6, 5)).pack(
                side="right", padx=(4, 0)
            )
        # Packed last, so on a narrow pane the label gives way before the buttons do.
        ttk.Label(nav, textvariable=self.page_var, style="Muted.TLabel").pack(side="left")
        return frame

    def _build_script(self, parent: tk.Misc) -> ttk.Frame:
        frame = ttk.Frame(parent, padding=(4, 0, 0, 0))
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(1, weight=2, minsize=theme.px(120))
        frame.rowconfigure(4, weight=2, minsize=theme.px(130))

        ttk.Label(frame, text="Script for this page", style="Heading.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        table, self.lines = make_table(
            frame,
            [
                ("n", "#", 34, False),
                ("source", "Source", 150, True),
                ("translation", "Translation", 210, True),
                ("read", "Read", 64, False),
                ("fit", "Fit", 70, False),
            ],
            height=7,
        )
        table.grid(row=1, column=0, sticky="nsew", pady=(4, 8))
        self.lines.tag_configure("edited", foreground=theme.ACCENT)
        self.lines.tag_configure("overflow", foreground=theme.DANGER)
        self.lines.tag_configure("skip", foreground=theme.MUTED)
        self.lines.tag_configure("doubt", foreground=theme.WARN)
        self.lines.bind("<<TreeviewSelect>>", lambda _e: self._line_picked())

        card = ttk.Frame(frame, style="Card.TFrame", borderwidth=1, padding=10)
        card.grid(row=2, column=0, sticky="ew")
        card.columnconfigure(0, weight=1)
        ttk.Label(card, textvariable=self.meta_var, style="CardSmall.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="w"
        )
        # The source text can be corrected when the OCR misread it (or read nothing, D3);
        # "Re-translate this line" then asks the translator again for this line only.
        self.source_entry = ttk.Entry(
            card, textvariable=self.source_var, font=self.app.fonts["heading_plain"]
        )
        self.source_entry.grid(row=1, column=0, sticky="ew", pady=(4, 6))
        self.retranslate_button = ttk.Button(
            card, text="Re-translate this line", command=self._retranslate
        )
        self.retranslate_button.grid(row=1, column=1, sticky="e", padx=(8, 0), pady=(4, 6))
        self.editor = tk.Text(
            card,
            height=3,
            wrap="word",
            undo=True,
            background=theme.SURFACE,
            foreground=theme.INK,
            insertbackground=theme.INK,
            relief="flat",
            highlightthickness=1,
            highlightbackground=theme.LINE,
            highlightcolor=theme.ACCENT,
            padx=8,
            pady=6,
            font=self.app.fonts["heading_plain"],
        )
        self.editor.grid(row=2, column=0, columnspan=2, sticky="ew")
        self.editor.bind("<<Modified>>", lambda _e: self._edited())
        self.count_label = ttk.Label(card, textvariable=self.count_var, style="CardSmall.TLabel")
        self.count_label.grid(row=3, column=0, sticky="w", pady=(6, 0))
        self.revert_button = ttk.Button(card, text="Revert line", command=self._revert_line)
        self.revert_button.grid(row=3, column=1, sticky="e", pady=(6, 0))
        self.draft_label = ttk.Label(
            card, textvariable=self.draft_var, style="CardSmall.TLabel", wraplength=theme.px(420)
        )
        self.draft_label.grid(row=4, column=0, columnspan=2, sticky="w", pady=(4, 0))
        card.bind(
            "<Configure>",
            lambda e: self.draft_label.configure(wraplength=max(e.width - theme.px(30), 120)),
        )

        # Collapsible Light editor
        light = ttk.Frame(frame)
        light.grid(row=3, column=0, sticky="ew", pady=(8, 4))
        light.columnconfigure(0, weight=1)
        self.light_toggle = ttk.Button(
            light, text="Light editor ▾", command=self._toggle_light, style="Toolbutton"
        )
        self.light_toggle.grid(row=0, column=0, sticky="w")
        self.light_body = ttk.Frame(light, style="Card.TFrame", borderwidth=1, padding=8)
        self.light_body.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        self.light_body.columnconfigure(1, weight=1)

        ttk.Label(self.light_body, text="Kind", style="CardSmall.TLabel").grid(
            row=0, column=0, sticky="w", padx=(0, 6)
        )
        self.editor_kind_box = ttk.Combobox(
            self.light_body,
            textvariable=self.editor_kind_var,
            values=editor.KINDS,
            state="readonly",
            width=12,
        )
        self.editor_kind_box.grid(row=0, column=1, sticky="w", padx=(0, 6))
        self.set_kind_button = ttk.Button(self.light_body, text="Set kind", command=self.apply_kind)
        self.set_kind_button.grid(row=0, column=2, sticky="e")

        ttk.Label(self.light_body, text="Font size (px)", style="CardSmall.TLabel").grid(
            row=1, column=0, sticky="w", padx=(0, 6), pady=(6, 0)
        )
        self.font_size_entry = ttk.Entry(self.light_body, textvariable=self.font_size_var, width=6)
        self.font_size_entry.grid(row=1, column=1, sticky="w", padx=(0, 6), pady=(6, 0))
        self.set_lettering_button = ttk.Button(
            self.light_body, text="Set lettering", command=self.apply_lettering
        )
        self.set_lettering_button.grid(row=1, column=2, sticky="e", pady=(6, 0))

        ttk.Label(self.light_body, text="Manual line breaks", style="CardSmall.TLabel").grid(
            row=2, column=0, sticky="nw", padx=(0, 6), pady=(6, 0)
        )
        self.breaks_text = tk.Text(
            self.light_body,
            height=2,
            width=20,
            wrap="word",
            background=theme.SURFACE,
            foreground=theme.INK,
            insertbackground=theme.INK,
            relief="flat",
            highlightthickness=1,
            highlightbackground=theme.LINE,
            highlightcolor=theme.ACCENT,
            padx=6,
            pady=4,
            font="TkDefaultFont",
        )
        self.breaks_text.grid(row=2, column=1, columnspan=2, sticky="ew", pady=(6, 0))

        self.confirm_delete_check = ttk.Checkbutton(
            self.light_body,
            text="Yes, this box is not text",
            variable=self.confirm_delete_var,
        )
        self.confirm_delete_check.grid(row=3, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self.delete_box_button = ttk.Button(
            self.light_body, text="Delete this box", command=self.delete_selected_box
        )
        self.delete_box_button.grid(row=3, column=2, sticky="e", pady=(6, 0))

        # Bottom 4-tab notebook: Risky lines, QC tickets, Line history, Edit log
        self.bottom_notebook = ttk.Notebook(frame)
        self.bottom_notebook.grid(row=4, column=0, sticky="nsew", pady=(6, 0))

        risky_tab = ttk.Frame(self.bottom_notebook, padding=6)
        risky_tab.columnconfigure(0, weight=1)
        risky_tab.rowconfigure(1, weight=1)
        rhead = ttk.Frame(risky_tab)
        rhead.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        ttk.Label(rhead, textvariable=self.risky_summary_var, style="Muted.TLabel").pack(
            side="left"
        )
        ttk.Button(rhead, text="Next (J)", command=lambda: self.step_risky_line(1)).pack(
            side="right"
        )
        ttk.Button(rhead, text="Prev (K)", command=lambda: self.step_risky_line(-1)).pack(
            side="right", padx=(0, 4)
        )
        rtable, self.risky_tree = make_table(
            risky_tab,
            [
                ("page", "Page", 56, False),
                ("line", "Line", 52, False),
                ("why", "Why", 320, True),
            ],
            height=5,
        )
        rtable.grid(row=1, column=0, sticky="nsew")
        self.risky_tree.bind("<<TreeviewSelect>>", lambda _e: self._risky_picked())
        self.bottom_notebook.add(risky_tab, text="Risky lines")

        tickets_tab = ttk.Frame(self.bottom_notebook, padding=6)
        tickets_tab.columnconfigure(0, weight=1)
        tickets_tab.rowconfigure(1, weight=1)
        thead = ttk.Frame(tickets_tab)
        thead.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        ttk.Label(thead, text="QC tickets", style="Muted.TLabel").pack(side="left")
        ttk.Checkbutton(
            thead, text="This page only", variable=self.page_only_var, command=self._fill_tickets
        ).pack(side="right")
        ttable, self.tickets = make_table(
            tickets_tab,
            [
                ("page", "Page", 50, False),
                ("line", "Line", 44, False),
                ("round", "Round", 56, False),
                ("severity", "Severity", 68, False),
                ("category", "Category", 96, False),
                ("status", "Status", 82, False),
                ("message", "Message", 150, True),
            ],
            height=5,
        )
        ttable.grid(row=1, column=0, sticky="nsew")
        self.tickets.tag_configure("open", foreground=theme.DANGER)
        self.tickets.tag_configure("escalated", foreground=theme.WARN)
        self.tickets.tag_configure("settled", foreground=theme.MUTED)
        self.tickets.bind("<<TreeviewSelect>>", lambda _e: self._ticket_picked())
        self.ticket_label = ttk.Label(
            tickets_tab,
            textvariable=self.ticket_var,
            style="Small.TLabel",
            wraplength=theme.px(440),
        )
        self.ticket_label.grid(row=2, column=0, sticky="ew", pady=(4, 0))
        tickets_tab.bind(
            "<Configure>", lambda e: self.ticket_label.configure(wraplength=max(e.width - 20, 120))
        )
        self.bottom_notebook.add(tickets_tab, text="QC tickets")

        history_tab = ttk.Frame(self.bottom_notebook, padding=6)
        history_tab.columnconfigure(0, weight=1)
        history_tab.rowconfigure(0, weight=1)
        htable, self.history_tree = make_table(
            history_tab,
            [
                ("time", "Time", 130, False),
                ("old", "Old", 160, True),
                ("new", "New", 160, True),
            ],
            height=5,
        )
        htable.grid(row=0, column=0, sticky="nsew")
        self.bottom_notebook.add(history_tab, text="Line history")

        log_tab = ttk.Frame(self.bottom_notebook, padding=6)
        log_tab.columnconfigure(0, weight=1)
        log_tab.rowconfigure(0, weight=1)
        ltable, self.edit_log_tree = make_table(
            log_tab,
            [
                ("time", "Time", 120, False),
                ("line", "Line", 70, False),
                ("what", "What", 80, False),
                ("old", "Old", 110, True),
                ("new", "New", 110, True),
                ("where", "Where", 90, False),
            ],
            height=5,
        )
        ltable.grid(row=0, column=0, sticky="nsew")
        self.bottom_notebook.add(log_tab, text="Edit log")
        return frame

    # ---- app hooks
    def refresh(self, view: ChapterView) -> None:
        same = (
            self.view is not None
            and (self.view.series, self.view.chapter) == (view.series, view.chapter)
            and str(self.view.ws.root) == str(view.ws.root)
        )
        self.view = view
        if not same:
            self.edits.clear()
            self.page_index, self.block_id = 0, None
        known = {(p.page_id, b.id): b.translation for p in view.pages for b in p.blocks}
        self.edits = {k: v for k, v in self.edits.items() if k in known and known[k] != v}
        self.page_index = max(0, min(self.page_index, len(view.pages) - 1))
        self._fill_pages()
        self._show_page(reload_images=True)
        self._fill_risky()
        self._fill_tickets()
        self._fill_edit_log()
        self._sync_controls()

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._sync_controls()

    def _is_active_chapter(self) -> bool:
        view = self.view
        if view is None or not view.series:
            return False
        return self.app.jobs.is_active(view.series, view.chapter) or (
            self.app.jobs.busy and not self.app.jobs.active_series
        )

    def _is_series_busy(self) -> bool:
        view = self.view
        if view is None or not view.series:
            return False
        return self.app.jobs.is_active(view.series) or (
            self.app.jobs.busy and not self.app.jobs.active_series
        )

    def _same_chapter(self, series: str, chapter: str) -> bool:
        return self.view is not None and (self.view.series, self.view.chapter) == (series, chapter)

    def _sync_controls(self) -> None:
        active = self._is_active_chapter()
        series_busy = active or self._is_series_busy()
        busy = self._busy or self.app.jobs.busy
        block = self._block()
        has_page = self._page() is not None and self.view is not None

        self.editor.configure(state="disabled" if active or block is None else "normal")
        usable = block is not None and not block.skip and not active
        self.source_entry.configure(state="normal" if usable and not busy else "disabled")
        self.retranslate_button.configure(state="normal" if usable and not busy else "disabled")

        can_light = block is not None and not active
        can_sync_light = block is not None and not series_busy
        self.editor_kind_box.configure(state="readonly" if can_sync_light else "disabled")
        self.set_kind_button.configure(state="normal" if can_sync_light else "disabled")
        self.font_size_entry.configure(state="normal" if can_sync_light else "disabled")
        self.breaks_text.configure(state="normal" if can_sync_light else "disabled")
        self.set_lettering_button.configure(state="normal" if can_sync_light else "disabled")
        self.confirm_delete_check.configure(
            state="normal" if can_light and not busy else "disabled"
        )
        self.delete_box_button.configure(state="normal" if can_light and not busy else "disabled")

        can_draw = has_page and not active and not busy
        self.draw_tool_button.configure(state="normal" if can_draw else "disabled")
        self.new_kind_box.configure(state="readonly" if can_draw else "disabled")
        if not can_draw and self.tool_var.get() == "draw":
            self.tool_var.set("pick")
            self.image.set_tool("pick")

        self._update_count()
        self._update_state()

    def edit_count(self) -> int:
        return len(self.edits)

    # ---- data helpers
    def _page(self) -> PageScript | None:
        pages = self.view.pages if self.view else []
        return pages[self.page_index] if 0 <= self.page_index < len(pages) else None

    def _block(self) -> TextBlock | None:
        page = self._page()
        return page.block(self.block_id) if page and self.block_id else None

    def _text(self, page: PageScript, block: TextBlock) -> str:
        return self.edits.get((page.page_id, block.id), block.translation)

    @staticmethod
    def _fit(block: TextBlock) -> str:
        if block.skip:
            return "in art"
        if block.render is None:
            return ""
        return "overflow" if block.render.overflow else "ok"

    # ---- filling the widgets
    def _fill_pages(self) -> None:
        pages = self.view.pages if self.view else []
        rows = [(p.page_id, len(p.blocks), len(p.open_tickets()) or "") for p in pages]
        tags = [("open",) if p.open_tickets() else () for p in pages]
        fill_table(self.pages, rows, tags)
        if pages:
            self.pages.selection_set(str(self.page_index))
            self.pages.see(str(self.page_index))

    def _fill_lines(self) -> None:
        page = self._page()
        blocks = page.ordered() if page else []
        rows, tags = [], []
        for number, block in enumerate(blocks, start=1):
            assert page is not None
            edited = (page.page_id, block.id) in self.edits
            fit = "edited" if edited else self._fit(block)
            read = services.read_status(block)
            rows.append((number, block.source_text, self._text(page, block), read, fit))
            tags.append(
                ("edited",)
                if edited
                else ("overflow",)
                if fit == "overflow"
                else ("doubt",)
                if read in ("unread", "check")
                else ("skip",)
                if block.skip
                else ()
            )
        fill_table(self.lines, rows, tags)
        ids = [b.id for b in blocks]
        if self.block_id not in ids:
            self.block_id = ids[0] if ids else None
        if self.block_id:
            self.lines.selection_set(str(ids.index(self.block_id)))
            self.lines.see(str(ids.index(self.block_id)))
        self._load_editor()

    def _fill_tickets(self) -> None:
        pages = self.view.pages if self.view else []
        current = self._page()
        tickets = [
            t
            for p in pages
            for t in p.tickets
            if not self.page_only_var.get() or (current and p.page_id == current.page_id)
        ]
        order = {"open": 0, "escalated": 1, "addressed": 2, "resolved": 3}
        tickets.sort(key=lambda t: (order.get(t.status, 9), t.page_id, t.round))
        self._ticket_rows = tickets
        rows = [
            (t.page_id, t.block_id or "", t.round, t.severity, t.category, t.status, t.message)
            for t in tickets
        ]
        tags = [(t.status if t.status in ("open", "escalated") else "settled",) for t in tickets]
        fill_table(self.tickets, rows, tags)
        self.ticket_var.set("" if tickets else "No tickets for this chapter." if pages else "")

    def _fill_risky(self) -> None:
        if self.view is None or not self.view.pages:
            self._risky_rows = []
            self.risky_summary_var.set("")
            fill_table(self.risky_tree, [])
            return
        lines = services.risky_lines(self.view.pages, self.view.cfg.pipeline.fix_severity)
        self._risky_rows = lines
        self.risky_summary_var.set(services.risky_summary(lines))
        rows = [(r.page_id, r.block_id or "(page)", "; ".join(r.reasons)) for r in lines]
        fill_table(self.risky_tree, rows)

    def _fill_history(self) -> None:
        page, block = self._page(), self._block()
        if self.view is None or page is None or block is None or not self.view.ws.root.is_dir():
            fill_table(self.history_tree, [])
            return
        fill_table(self.history_tree, services.edit_history(self.view.ws, page.page_id, block.id))

    def _fill_edit_log(self) -> None:
        if self.view is None or not self.view.ws.root.is_dir():
            fill_table(self.edit_log_tree, [])
            return
        fill_table(self.edit_log_tree, services.edit_log_rows(self.view.ws))

    def _show_page(self, reload_images: bool = False) -> None:
        page = self._page()
        if reload_images:
            self._images.clear()
        pages = self.view.pages if self.view else []
        self.page_var.set(f"Page {self.page_index + 1} of {len(pages)}" if pages else "")
        self.prev_button.configure(state="normal" if self.page_index > 0 else "disabled")
        self.next_button.configure(
            state="normal" if self.page_index < len(pages) - 1 else "disabled"
        )
        self._fill_lines()
        if page is None or self.view is None:
            self.image.show(
                None,
                placeholder="No pages yet.\nRun a chapter on the Run tab, or pick a series and "
                "chapter at the top and press Open.",
            )
            return
        kind = self.kind_var.get()
        image, offsets = self._compose(page, kind)
        boxes: list[Box] = []
        if image is not None and self.panels_var.get():
            for number, panel in enumerate(page.panels, start=1):
                for dx in offsets:
                    boxes.append(
                        Box(
                            f"panel:{number}",
                            panel.x1 + dx,
                            panel.y1,
                            panel.x2 + dx,
                            panel.y2,
                            f"P{number}",
                            theme.OK,
                            True,
                        )
                    )
        if image is not None and self.boxes_var.get():
            for number, block in enumerate(page.ordered(), start=1):
                overflow = block.render is not None and block.render.overflow
                doubt = services.read_status(block) in ("unread", "check")
                color = (
                    theme.DANGER
                    if overflow
                    else theme.WARN
                    if doubt
                    else theme.MUTED
                    if block.skip
                    else theme.ACCENT
                )
                for dx in offsets:
                    # The bubble, not the tight text box, so the outline and the number
                    # sit around the lettering instead of on top of it.
                    b = block.bubble or block.bbox
                    boxes.append(
                        Box(
                            block.id,
                            b.x1 + dx,
                            b.y1,
                            b.x2 + dx,
                            b.y2,
                            str(number),
                            color,
                            block.skip,
                        )
                    )
        missing = f"No {dict(VIEWS)[kind].lower()} image for this page yet."
        self.image.show(image, boxes, self.block_id, placeholder=missing)

    def _picture(self, page: PageScript, kind: str) -> Image.Image | None:
        if kind not in self._images and self.view is not None:
            self._images[kind] = load_image(services.image_path(self.view.ws, page, kind))
        return self._images.get(kind)

    def _compose(self, page: PageScript, kind: str) -> tuple[Image.Image | None, list[int]]:
        """The image to show and the x offsets at which the page (and its boxes) appear."""
        if kind != "compare":
            return self._picture(page, kind), [0]
        left, right = self._picture(page, "raw"), self._picture(page, "typeset")
        if left is None or right is None:
            return (left if left is not None else right), [0]
        height = max(left.height, right.height)
        canvas = Image.new("RGB", (left.width + COMPARE_GAP + right.width, height), theme.CANVAS_BG)
        canvas.paste(left, (0, 0))
        canvas.paste(right, (left.width + COMPARE_GAP, 0))
        return canvas, [0, left.width + COMPARE_GAP]

    def _load_editor(self) -> None:
        page, block = self._page(), self._block()
        self._loading = True
        self.editor.configure(state="normal")
        self.editor.delete("1.0", "end")
        self.breaks_text.configure(state="normal")
        self.breaks_text.delete("1.0", "end")
        if page is None or block is None:
            self.meta_var.set("Select a line to edit its translation.")
            self.source_var.set("")
            self.count_var.set("")
            self.draft_var.set("")
            self.editor_kind_var.set("dialogue")
            self.font_size_var.set("")
            self.confirm_delete_var.set(False)
            self.editor.configure(state="disabled")
            self.breaks_text.configure(state="disabled")
            self.revert_button.configure(state="disabled")
            self.source_entry.configure(state="disabled")
            self.retranslate_button.configure(state="disabled")
        else:
            number = page.ordered().index(block) + 1
            parts = [f"{page.page_id}, line {number} ({block.id})", block.kind.replace("_", " ")]
            if block.speaker:
                parts.append(f"speaker: {block.speaker}")
            if block.skip:
                parts.append("left in the art, not typeset")
            read = services.read_status(block)
            if read == "unread":
                parts.append("the OCR read nothing: type the source, or the translation")
            elif read == "check":
                parts.append(f"doubtful read ({', '.join(block.read_flags)})")
            elif read:
                parts.append(f"read by {read}")
            self.meta_var.set("  ·  ".join(parts))
            self.source_var.set(block.source_text)
            self.editor_kind_var.set(block.kind)
            self.font_size_var.set(str(block.font_size) if block.font_size else "")
            self.breaks_text.insert("1.0", "\n".join(block.manual_lines))
            self.confirm_delete_var.set(False)
            self.editor.insert("1.0", self._text(page, block))
            first = one_line(block.draft)
            self.draft_var.set(
                f"Translator's first draft: {first}" if first and first != block.translation else ""
            )
        self.editor.edit_reset()
        self.editor.edit_modified(False)
        self._loading = False
        self._fill_history()
        self._sync_controls()

    def _update_count(self) -> None:
        page, block = self._page(), self._block()
        if page is None or block is None:
            return
        length = len(self._text(page, block))
        budget = block.char_budget
        over = bool(budget) and length > budget
        text = f"{length} characters"
        if budget:
            text += f"  ·  about {budget} fit this bubble"
        self.count_var.set(text)
        self.count_label.configure(foreground=theme.DANGER if over else theme.MUTED)
        edited = (page.page_id, block.id) in self.edits
        disabled = self._is_active_chapter()
        self.revert_button.configure(state="normal" if edited and not disabled else "disabled")

    def _update_state(self) -> None:
        view = self.view
        count = len(self.edits)
        can_apply = False
        label = "Apply edits"
        color = theme.INK
        if view is None or not view.pages:
            title = "No chapter open"
            text = "Run a chapter, or pick a series and chapter at the top and press Open."
        elif view.waiting_for_review:
            tickets = sum(len(p.open_tickets()) for p in view.pages)
            title, color = "Waiting for your review", theme.WARN
            text = (
                f"{tickets} open ticket(s)." if tickets else "QC has no open tickets."
            ) + " Edit any line that needs it, then approve to close the chapter."
            label = (
                f"Apply {count} edit(s) and close chapter" if count else "Approve and close chapter"
            )
            can_apply = True
        elif view.pending:
            title, color = "Run not finished", theme.WARN
            text = (
                f"This chapter stopped before “{STAGE_INFO[view.pending][0]}”. Continue it on "
                "the Run tab before editing."
            )
        else:
            lines = sum(len(p.blocks) for p in view.pages)
            title = f"{view.series}, chapter {view.chapter}"
            text = f"{len(view.pages)} page(s), {lines} line(s)."
            if count:
                text = (
                    f"{count} edit(s) not applied yet. Applying re-typesets those pages; lines "
                    "already stored in series memory keep their old text."
                )
                label = f"Apply {count} edit(s) and re-typeset"
            can_apply = bool(count)
        active = self._is_active_chapter()
        busy = self._busy or self.app.jobs.busy
        if active or busy:
            can_apply = False
        self.state_title.set(title)
        self.state_text.set(text)
        self.state_label.configure(foreground=color)
        self.apply_button.configure(text=label, state="normal" if can_apply else "disabled")
        self.discard_button.configure(state="normal" if count and not active else "disabled")

    # ---- events
    # Treeview selection events are delivered later, through the event queue, also for
    # selections the code makes itself. So each handler does nothing when the selection
    # already matches what is shown.
    def _page_picked(self) -> None:
        selected = self.pages.selection()
        if selected and int(selected[0]) != self.page_index:
            self._go_to(int(selected[0]), None)

    def go_to_page(self, index: int, block_id: str | None = None) -> None:
        """Show page `index`, optionally selecting `block_id`."""
        self._go_to(index, block_id)

    def _step_page(self, step: int) -> None:
        self._go_to(self.page_index + step, None)

    def _go_to(self, index: int, block_id: str | None) -> None:
        pages = self.view.pages if self.view else []
        if not 0 <= index < len(pages):
            return
        changed = index != self.page_index
        self.page_index = index
        if changed:
            self.block_id = block_id
            self.pages.selection_set(str(index))
            self.pages.see(str(index))
            self._show_page(reload_images=True)
            if self.page_only_var.get():
                self._fill_tickets()
        elif block_id:
            self._select_block(block_id)

    def _line_picked(self) -> None:
        page = self._page()
        selected = self.lines.selection()
        blocks = page.ordered() if page else []
        if selected and int(selected[0]) < len(blocks):
            block_id = blocks[int(selected[0])].id
            if block_id != self.block_id:
                self._select_block(block_id, from_table=True)

    def _box_clicked(self, block_id: str) -> None:
        self._select_block(block_id)
        self.editor.focus_set()

    def _select_block(self, block_id: str, from_table: bool = False) -> None:
        page = self._page()
        if page is None or page.block(block_id) is None:
            return
        self.block_id = block_id
        if not from_table:
            index = [b.id for b in page.ordered()].index(block_id)
            self.lines.selection_set(str(index))
            self.lines.see(str(index))
        self.image.select(block_id)
        self._load_editor()

    def _toggle_light(self) -> None:
        opened = not self.light_open_var.get()
        self.light_open_var.set(opened)
        if opened:
            self.light_body.grid()
            self.light_toggle.configure(text="Light editor ▾")
        else:
            self.light_body.grid_remove()
            self.light_toggle.configure(text="Light editor ▸")

    def _view_changed(self) -> None:
        if self.kind_var.get() == "compare" and self.tool_var.get() == "draw":
            self.tool_var.set("pick")
            self.image.set_tool("pick")
        self._show_page()

    def _tool_changed(self) -> None:
        if self.tool_var.get() == "draw":
            if self._is_active_chapter() or self._busy or self.app.jobs.busy:
                self.tool_var.set("pick")
                self.image.set_tool("pick")
                return
            if self.kind_var.get() == "compare":
                self.kind_var.set("typeset")
                self._show_page()
        self.image.set_tool(self.tool_var.get())

    def _risky_picked(self) -> None:
        selected = self.risky_tree.selection()
        if not selected or self.view is None or int(selected[0]) >= len(self._risky_rows):
            return
        line = self._risky_rows[int(selected[0])]
        index = next((i for i, p in enumerate(self.view.pages) if p.page_id == line.page_id), None)
        if index is not None:
            self._go_to(index, line.block_id)

    def step_risky_line(self, step: int) -> bool:
        """Jump to the next (+1) or previous (-1) risky line in reading order."""
        if self.view is None or not self.view.pages:
            return False
        lines = services.risky_lines(self.view.pages, self.view.cfg.pipeline.fix_severity)
        page = self._page()
        here = (
            services.line_position(self.view.pages, page.page_id, self.block_id)
            if page is not None
            else None
        )
        target = services.step_risky(lines, here, step)
        if target is None:
            return False
        index = next(
            (i for i, p in enumerate(self.view.pages) if p.page_id == target.page_id), None
        )
        if index is None:
            return False
        self._go_to(index, target.block_id)
        for row_idx, item in enumerate(self._risky_rows):
            if item.page_id == target.page_id and item.block_id == target.block_id:
                self.risky_tree.selection_set(str(row_idx))
                self.risky_tree.see(str(row_idx))
                break
        return True

    def handle_key(self, keysym: str, focus_widget: Any = None) -> bool:
        """Handle J/K risky-line shortcuts when not typing in an input widget."""
        if is_typing_widget(focus_widget) or self.view is None or not self.view.pages:
            return False
        low = keysym.lower()
        if low == "j":
            return self.step_risky_line(1)
        if low == "k":
            return self.step_risky_line(-1)
        return False

    def _on_app_key(self, event: tk.Event) -> str | None:
        if not self.winfo_exists() or self.app.current_tab() != "review":
            return None
        focus = safe_focus_get(self.app, fallback=_POPDOWN_FOCUS)
        if focus is _POPDOWN_FOCUS:
            return None
        handled = self.handle_key(event.keysym, focus_widget=focus)
        return "break" if handled else None

    def apply_kind(self) -> None:
        view, page, block = self.view, self._page(), self._block()
        if (
            view is None
            or page is None
            or block is None
            or self._is_active_chapter()
            or self._is_series_busy()
        ):
            return
        kind = self.editor_kind_var.get()
        try:
            cfg = self.app.chapter_config(view.series, view.chapter)
            deps = build_deps(cfg, view.series, view.chapter)
            try:
                changed = editor.set_kind(deps, page.page_id, block.id, kind)
            finally:
                deps.close()
        except Exception as exc:  # noqa: BLE001 - shown in the status bar
            self.app.set_status(f"Set kind failed: {exc}", "error")
            return
        if changed:
            self.app.reload()
            self.app.set_status(f"{block.id} is now {kind}; page typeset again.", "ok")
        else:
            self.app.set_status("No change.", "info")

    def apply_lettering(self) -> None:
        view, page, block = self.view, self._page(), self._block()
        if (
            view is None
            or page is None
            or block is None
            or self._is_active_chapter()
            or self._is_series_busy()
        ):
            return
        raw_size = self.font_size_var.get().strip()
        font_size: int | None = None
        if raw_size:
            try:
                font_size = int(raw_size)
            except ValueError:
                self.app.set_status("Font size must be a whole number (px).", "error")
                return
        breaks = self.breaks_text.get("1.0", "end-1c")
        try:
            cfg = self.app.chapter_config(view.series, view.chapter)
            deps = build_deps(cfg, view.series, view.chapter)
            try:
                updated = editor.set_lettering(deps, page.page_id, block.id, font_size, breaks)
            finally:
                deps.close()
        except Exception as exc:  # noqa: BLE001 - shown in the status bar
            self.app.set_status(f"Set lettering failed: {exc}", "error")
            return
        self.app.reload()
        fits = (
            " It overflows the bubble."
            if updated.render is not None and updated.render.overflow
            else ""
        )
        self.app.set_status(
            f"{block.id}: {editor.describe_lettering(updated)}.{fits}",
            "ok",
        )

    def on_box_drawn(self, box: BBox) -> None:
        view, page = self.view, self._page()
        if (
            view is None
            or page is None
            or self.app.jobs.busy
            or self._is_active_chapter()
            or self.kind_var.get() == "compare"
        ):
            return
        kind = self.new_kind_var.get() or "dialogue"
        try:
            editor.check_box(page, box)
            cfg = self.app.chapter_config(view.series, view.chapter)
        except Exception as exc:  # noqa: BLE001 - shown in the status bar
            self.app.set_status(f"Cannot add box: {exc}", "error")
            return
        series, chapter, page_id = view.series, view.chapter, page.page_id

        def work() -> TextBlock:
            deps = build_deps(cfg, series, chapter)
            try:
                return editor.add_box(deps, page_id, box, kind)
            finally:
                deps.close()

        def done(new_block: TextBlock) -> None:
            if self._same_chapter(series, chapter):
                self.block_id = new_block.id
                self.tool_var.set("pick")
                self.image.set_tool("pick")
                self.app.reload()
            read = new_block.source_text or "nothing (type it in Review)"
            self.app.set_status(
                f"Added {new_block.id} on {page_id}: read {read}; "
                f"translated “{new_block.translation}”.",
                "ok",
            )

        def failed(error: BaseException) -> None:
            self.app.set_status(f"Adding box failed: {type(error).__name__}: {error}", "error")

        self.app.jobs.start(
            f"Add a box on {page_id}",
            work,
            done,
            failed,
            series=series,
            chapter=chapter,
        )

    def delete_selected_box(self) -> None:
        view, page, block = self.view, self._page(), self._block()
        if (
            view is None
            or page is None
            or block is None
            or self.app.jobs.busy
            or self._is_active_chapter()
        ):
            return
        if not self.confirm_delete_var.get():
            self.app.set_status("Tick 'Yes, this box is not text' before deleting a box.", "error")
            return
        try:
            cfg = self.app.chapter_config(view.series, view.chapter)
        except Exception as exc:  # noqa: BLE001 - shown in the status bar
            self.app.set_status(f"Config problem: {exc}", "error")
            return
        series, chapter, page_id, block_id = view.series, view.chapter, page.page_id, block.id

        def work() -> None:
            deps = build_deps(cfg, series, chapter)
            try:
                editor.delete_box(deps, page_id, block_id)
            finally:
                deps.close()

        def done(_result: None) -> None:
            if self._same_chapter(series, chapter):
                self.confirm_delete_var.set(False)
                if self.block_id == block_id:
                    self.block_id = None
                self.app.reload()
            self.app.set_status(f"Deleted {block_id} on {page_id}; the art is back.", "ok")

        def failed(error: BaseException) -> None:
            self.app.set_status(f"Deleting box failed: {type(error).__name__}: {error}", "error")

        self.app.jobs.start(
            f"Delete {block_id} on {page_id}",
            work,
            done,
            failed,
            series=series,
            chapter=chapter,
        )

    def _ticket_picked(self) -> None:
        selected = self.tickets.selection()
        if not selected or self.view is None or int(selected[0]) >= len(self._ticket_rows):
            return
        ticket = self._ticket_rows[int(selected[0])]
        text = ticket.message
        if ticket.suggestion:
            text += f"  Suggestion: {ticket.suggestion}"
        self.ticket_var.set(f"{text}  (found by {ticket.source.replace('_', ' ')})")
        index = next(
            (i for i, p in enumerate(self.view.pages) if p.page_id == ticket.page_id), None
        )
        if index is not None:
            self._go_to(index, ticket.block_id)

    def _edited(self) -> None:
        if self._loading or not self.editor.edit_modified():
            return
        self.editor.edit_modified(False)
        page, block = self._page(), self._block()
        if page is None or block is None:
            return
        text = self.editor.get("1.0", "end-1c").strip()
        key = (page.page_id, block.id)
        if text == block.translation:
            self.edits.pop(key, None)
        else:
            self.edits[key] = text
        row = str([b.id for b in page.ordered()].index(block.id))
        edited = key in self.edits
        self.lines.set(row, "translation", one_line(text))
        self.lines.set(row, "fit", "edited" if edited else self._fit(block))
        self.lines.item(row, tags=("edited",) if edited else ())
        self._update_count()
        self._update_state()

    def _retranslate(self) -> None:
        """Save the corrected source text and ask the translator for this line again. The
        new translation arrives as an edit, to accept with the other edits."""
        view, page, block = self.view, self._page(), self._block()
        if view is None or page is None or block is None or self.app.jobs.busy:
            return
        try:
            cfg = self.app.chapter_config(view.series, view.chapter)
        except Exception as exc:  # noqa: BLE001 - shown in the status bar
            self.app.set_status(f"Config problem: {exc}", "error")
            return
        source = self.source_var.get()
        key = (page.page_id, block.id)
        series, chapter = view.series, view.chapter

        def done(text: str) -> None:
            if self._same_chapter(series, chapter):
                if text:
                    self.edits[key] = text
                self.app.reload()
            self.app.set_status(
                f"New translation for {key[0]}/{key[1]}: apply it with the other edits."
                if text
                else "The translator returned nothing for this line.",
                "ok" if text else "error",
            )

        def failed(error: BaseException) -> None:
            self.app.set_status(f"Re-translating failed: {type(error).__name__}: {error}", "error")

        self.app.jobs.start(
            "Re-translating a line",
            lambda: services.retranslate_line(cfg, series, chapter, key[0], key[1], source),
            done,
            failed,
            series=series,
            chapter=chapter,
        )

    def _revert_line(self) -> None:
        page, block = self._page(), self._block()
        if page is None or block is None:
            return
        self.edits.pop((page.page_id, block.id), None)
        self._fill_lines()
        self._update_state()

    def discard_edits(self) -> None:
        self.edits.clear()
        self._fill_lines()
        self._update_state()

    # ---- applying
    def submit(self) -> None:
        view = self.view
        if view is None or self.app.jobs.busy:
            return
        # The chapter's own saved config: decoupled from the Run tab.
        try:
            cfg = self.app.chapter_config(view.series, view.chapter)
        except Exception as exc:  # noqa: BLE001 - shown in the status bar
            self.app.set_status(f"Config problem: {exc}", "error")
            return
        edits: dict[str, dict[str, str]] = {}
        for (page_id, block_id), text in self.edits.items():
            edits.setdefault(page_id, {})[block_id] = text
        waiting = view.waiting_for_review
        on_event = self.app.run_tab.track(view.ws, "human_review") if waiting else None
        series, chapter = view.series, view.chapter

        def done(outcome: ReviewOutcome) -> None:
            same = self._same_chapter(series, chapter)
            if same:
                self.edits.clear()
            if waiting:
                self.app.run_tab.finish(outcome.result, None)
            elif same:
                self.app.reload()
            self.app.set_status(outcome.message, "ok")

        def failed(error: BaseException) -> None:
            if waiting:
                self.app.run_tab.finish(None, error)
            elif self._same_chapter(series, chapter):
                self.app.reload()
            self.app.set_status(f"Review failed: {type(error).__name__}: {error}", "error")

        self.app.jobs.start(
            "Closing the chapter" if waiting else "Re-typesetting",
            lambda: services.submit_review(cfg, series, chapter, edits, on_event),
            done,
            failed,
            series=series,
            chapter=chapter,
        )
