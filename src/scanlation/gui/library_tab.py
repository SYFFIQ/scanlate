"""Library tab: cover cards and a chapter table loaded in the background."""

from __future__ import annotations

import contextlib
import sys
import tkinter as tk
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from tkinter import filedialog, ttk
from typing import TYPE_CHECKING, Generic, TypeVar

from PIL import Image, ImageTk

from ..web import library
from ..web.library import ChapterCard
from ..workspace import Workspace, slug
from . import services, theme
from .services import ChapterView
from .widgets import fill_table, make_table, wheel_steps

if TYPE_CHECKING:
    from .app import App

T = TypeVar("T")
ThumbKey = tuple[str, int, int]

ALL_SERIES = "All series"
TABLE_COLUMNS = (
    ("series", "Series", 190, True),
    ("chapter", "Chapter", 90, False),
    ("pages", "Pages", 64, False),
    ("status", "Status", 180, False),
    ("translator", "Translator", 190, True),
    ("run_time", "Run time", 86, False),
)
STATUS_COLORS = {
    "running": theme.ACCENT,
    "queued": theme.ACCENT,
    "review": theme.WARN,
    "stopped": theme.WARN,
    "done": theme.OK,
    "exported": theme.OK,
    "new": theme.MUTED,
}


class ThumbCache(Generic[T]):
    """Bounded LRU cache keyed by ``(str(path), st_mtime_ns, st_size)``."""

    def __init__(self, capacity: int = 64) -> None:
        self.capacity = max(1, capacity)
        self._items: OrderedDict[ThumbKey, T] = OrderedDict()

    @staticmethod
    def key_for(path: Path) -> ThumbKey | None:
        try:
            st = path.stat()
        except OSError:
            return None
        return (str(path), st.st_mtime_ns, st.st_size)

    def keys(self) -> set[ThumbKey]:
        return set(self._items)

    def get(self, key: ThumbKey) -> T | None:
        if key not in self._items:
            return None
        self._items.move_to_end(key)
        return self._items[key]

    def put(self, key: ThumbKey, value: T) -> None:
        self._items[key] = value
        self._items.move_to_end(key)
        while len(self._items) > self.capacity:
            self._items.popitem(last=False)

    def get_or_load(
        self,
        path: Path,
        size: tuple[int, int],
        loader: Callable[[Path, tuple[int, int]], T],
    ) -> T | None:
        key = self.key_for(path)
        if key is None:
            return None
        if key in self._items:
            self._items.move_to_end(key)
            return self._items[key]
        value = loader(path, size)
        self.put(key, value)
        return value


class LibraryTab(ttk.Frame):
    """Browse every series and chapter without blocking the Tk main thread."""

    def __init__(self, master: tk.Misc, app: App):
        super().__init__(master, padding=14)
        self.app = app
        self.view: ChapterView | None = None
        self.cards: list[ChapterCard] = []
        self.filtered_cards: list[ChapterCard] = []
        self._scan_loading = False
        self._thumbs_loading = False
        self._pending_reload = False
        self._scan_token = 0
        self._thumb_token = 0
        self._thumbs: ThumbCache[ImageTk.PhotoImage] = ThumbCache(capacity=64)
        self._visible_photos: list[ImageTk.PhotoImage] = []
        self._card_frames: dict[tuple[str, str], tk.Frame] = {}
        self._card_keys: dict[tuple[str, str], ThumbKey] = {}
        self._thumb_labels: dict[ThumbKey, list[tk.Label]] = {}
        self._selected_key: tuple[str, str] | None = None
        self._exporting: set[tuple[str, str]] = set()
        self._syncing_selection = False
        self._thumb_size = (theme.px(120), theme.px(170))

        self.series_filter_var = tk.StringVar(value=ALL_SERIES)
        self.search_var = tk.StringVar()
        self.summary_var = tk.StringVar(value="No chapters loaded yet.")

        self._build_toolbar()
        self._build_body()

        self._search_trace = self.search_var.trace_add("write", lambda *_: self._apply_filter())
        self._update_buttons()

    @property
    def loading(self) -> bool:
        return self._scan_loading or self._thumbs_loading

    def destroy(self) -> None:
        self._scan_token += 1
        self._thumb_token += 1
        with contextlib.suppress(tk.TclError):
            self.search_var.trace_remove("write", self._search_trace)
        self._visible_photos.clear()
        self._thumb_labels.clear()
        super().destroy()

    # ---- layout
    def _build_toolbar(self) -> None:
        top = ttk.Frame(self)
        top.pack(fill="x", pady=(0, 6))

        self.refresh_btn = ttk.Button(top, text="Refresh", command=self.reload_library)
        self.refresh_btn.pack(side="left", padx=(0, 6))
        self.new_btn = ttk.Button(
            top, text="+ New series / run", style="Accent.TButton", command=self.app.new_work
        )
        self.new_btn.pack(side="left", padx=(0, 12))
        self.read_btn = ttk.Button(top, text="Read", command=self._open_read)
        self.read_btn.pack(side="left", padx=(0, 6))
        self.review_btn = ttk.Button(top, text="Review", command=self._open_review)
        self.review_btn.pack(side="left", padx=(0, 6))
        self.continue_btn = ttk.Button(top, text="Continue", command=self._continue_selected)
        self.continue_btn.pack(side="left", padx=(0, 6))
        self.open_folder_btn = ttk.Button(top, text="Open Folder", command=self._open_folder)
        self.open_folder_btn.pack(side="left")

        filter_box = ttk.Frame(top)
        filter_box.pack(side="right")
        ttk.Label(filter_box, text="Series").pack(side="left", padx=(0, 4))
        self.series_filter = ttk.Combobox(
            filter_box,
            textvariable=self.series_filter_var,
            state="readonly",
            values=(ALL_SERIES,),
            width=20,
        )
        self.series_filter.pack(side="left", padx=(0, 10))
        self.series_filter.bind("<<ComboboxSelected>>", lambda _e: self._apply_filter())
        ttk.Label(filter_box, text="Search").pack(side="left", padx=(0, 4))
        self.search_entry = ttk.Entry(filter_box, textvariable=self.search_var, width=20)
        self.search_entry.pack(side="left")

        bottom = ttk.Frame(self)
        bottom.pack(fill="x", pady=(0, 8))
        self.export_cbz_btn = ttk.Button(
            bottom, text="Export CBZ", command=lambda: self.export_selected("cbz")
        )
        self.export_cbz_btn.pack(side="left", padx=(0, 6))
        self.export_draft_btn = ttk.Button(
            bottom, text="Export Draft CBZ", command=lambda: self.export_selected("draft")
        )
        self.export_draft_btn.pack(side="left", padx=(0, 6))
        self.export_folder_btn = ttk.Button(
            bottom, text="Export Image Folder…", command=lambda: self.export_selected("folder")
        )
        self.export_folder_btn.pack(side="left")
        ttk.Label(bottom, textvariable=self.summary_var, style="Small.TLabel").pack(side="right")

    def _build_body(self) -> None:
        paned = ttk.Panedwindow(self, orient="vertical")
        paned.pack(fill="both", expand=True)

        strip_outer = ttk.Frame(paned)
        strip_outer.columnconfigure(0, weight=1)
        strip_outer.rowconfigure(0, weight=1)
        self.strip_canvas = tk.Canvas(
            strip_outer,
            height=self._thumb_size[1] + theme.px(76),
            background=theme.BG,
            highlightthickness=1,
            highlightbackground=theme.LINE,
            bd=0,
        )
        self.strip_xbar = ttk.Scrollbar(
            strip_outer, orient="horizontal", command=self.strip_canvas.xview
        )
        self.strip_canvas.configure(xscrollcommand=self.strip_xbar.set)
        self.strip_canvas.grid(row=0, column=0, sticky="nsew")
        self.strip_xbar.grid(row=1, column=0, sticky="ew")

        self.strip_inner = ttk.Frame(self.strip_canvas, padding=(8, 8))
        self._strip_window = self.strip_canvas.create_window(
            0, 0, window=self.strip_inner, anchor="nw"
        )
        self.strip_inner.bind("<Configure>", lambda _e: self._update_strip_scroll(), add="+")
        self.strip_canvas.bind("<Configure>", lambda _e: self._update_strip_scroll(), add="+")
        self._bind_wheel(self.strip_canvas)
        self._bind_wheel(self.strip_inner)
        paned.add(strip_outer, weight=0)

        table_frame, self.table = make_table(paned, TABLE_COLUMNS, height=10)
        self.table.bind("<<TreeviewSelect>>", lambda _e: self._table_selected())
        self.table.bind("<Double-1>", lambda _e: self._table_double_clicked())
        paned.add(table_frame, weight=1)

    def _wheel_events(self) -> tuple[str, ...]:
        events = ("<MouseWheel>",)
        if sys.platform.startswith("linux"):
            events += ("<Button-4>", "<Button-5>")
        return events

    def _bind_wheel(self, widget: tk.Misc) -> None:
        for name in self._wheel_events():
            widget.bind(name, self._on_strip_wheel, add="+")

    def _on_strip_wheel(self, event: tk.Event) -> str:
        self.strip_canvas.xview_scroll(wheel_steps(event) * 3, "units")
        return "break"

    def _update_strip_scroll(self) -> None:
        width = max(self.strip_inner.winfo_reqwidth(), self.strip_canvas.winfo_width())
        height = max(self.strip_inner.winfo_reqheight(), self.strip_canvas.winfo_height())
        self.strip_canvas.configure(scrollregion=(0, 0, width, height))

    # ---- app hooks
    def _untargeted_busy(self) -> bool:
        return self.app.jobs.busy and not self.app.jobs.active_series

    def refresh(self, view: ChapterView) -> None:
        self.view = view
        self.reload_library()

    def set_busy(self, busy: bool) -> None:
        self._update_buttons()
        if not busy and self._pending_reload:
            self._pending_reload = False
            self.reload_library()

    # ---- background loading
    def reload_library(self) -> None:
        if self._untargeted_busy():
            # An untargeted pipeline job may own checkpoints.sqlite; defer until it finishes.
            self._pending_reload = True
            self._scan_token += 1
            self._thumb_token += 1
            self._scan_loading = False
            self._thumbs_loading = False
            self._update_buttons()
            return
        cfg = self.app.try_config()
        if cfg is None:
            return
        self._pending_reload = False
        active_override = self.app.jobs.active_map()
        thumb_size = self._thumb_size
        thumb_capacity = self._thumbs.capacity
        cached_keys = self._thumbs.keys()
        self._scan_token += 1
        self._thumb_token += 1
        token = self._scan_token
        self._scan_loading = True
        self._thumbs_loading = False
        self.summary_var.set("Loading library…")

        def work() -> tuple[
            int,
            dict[str, list[ChapterCard]],
            dict[tuple[str, str], ThumbKey],
            dict[ThumbKey, Image.Image],
        ]:
            shelves = library.library(cfg, active_override=active_override)
            card_keys: dict[tuple[str, str], ThumbKey] = {}
            loaded: dict[ThumbKey, Image.Image] = {}
            for shelf in shelves.values():
                for card in shelf:
                    if not card.cover:
                        continue
                    path = Path(card.cover)
                    key = ThumbCache.key_for(path)
                    if key is None:
                        continue
                    card_keys[(card.series, card.chapter)] = key
                    if key in cached_keys or key in loaded or len(loaded) >= thumb_capacity:
                        continue
                    try:
                        with Image.open(path) as img:
                            rgb = img.convert("RGB")
                            rgb.thumbnail(thumb_size, Image.Resampling.LANCZOS)
                            loaded[key] = rgb
                    except (OSError, ValueError):
                        continue
            return token, shelves, card_keys, loaded

        def done(
            result: tuple[
                int,
                dict[str, list[ChapterCard]],
                dict[tuple[str, str], ThumbKey],
                dict[ThumbKey, Image.Image],
            ],
        ) -> None:
            got_token, shelves, card_keys, loaded = result
            if not self.winfo_exists() or got_token != self._scan_token:
                return
            self._scan_loading = False
            for key, img in loaded.items():
                self._thumbs.put(key, ImageTk.PhotoImage(img))
            self.cards = [card for shelf in shelves.values() for card in shelf]
            self._card_keys = card_keys
            names = [ALL_SERIES, *sorted(shelves, key=str.lower)]
            self.series_filter.configure(values=names)
            if self.series_filter_var.get() not in names:
                self.series_filter_var.set(ALL_SERIES)
            self._apply_filter()

        def failed(exc: BaseException) -> None:
            if not self.winfo_exists() or token != self._scan_token:
                return
            self._scan_loading = False
            self.summary_var.set("Could not load library.")
            self.app.set_status(f"Could not load library: {type(exc).__name__}: {exc}", "error")

        self.app.jobs.side(work, done, failed)

    def _load_missing_thumbs(self, to_load: dict[ThumbKey, Path]) -> None:
        self._thumb_token += 1
        token = self._thumb_token
        scan_token = self._scan_token
        thumb_size = self._thumb_size
        self._thumbs_loading = True

        def work() -> tuple[int, int, dict[ThumbKey, Image.Image]]:
            loaded: dict[ThumbKey, Image.Image] = {}
            for key, path in to_load.items():
                try:
                    with Image.open(path) as img:
                        rgb = img.convert("RGB")
                        rgb.thumbnail(thumb_size, Image.Resampling.LANCZOS)
                        loaded[key] = rgb
                except (OSError, ValueError):
                    continue
            return token, scan_token, loaded

        def done(result: tuple[int, int, dict[ThumbKey, Image.Image]]) -> None:
            got_token, got_scan_token, loaded = result
            if (
                not self.winfo_exists()
                or got_token != self._thumb_token
                or got_scan_token != self._scan_token
            ):
                return
            self._thumbs_loading = False
            thumb_w, thumb_h = self._thumb_size
            for key, img in loaded.items():
                photo = ImageTk.PhotoImage(img)
                self._thumbs.put(key, photo)
                for label in self._thumb_labels.get(key, ()):
                    if label.winfo_exists():
                        self._visible_photos.append(photo)
                        label.configure(image=photo, text="", width=thumb_w, height=thumb_h)

        def failed(_exc: BaseException) -> None:
            if (
                not self.winfo_exists()
                or token != self._thumb_token
                or scan_token != self._scan_token
            ):
                return
            self._thumbs_loading = False

        self.app.jobs.side(work, done, failed)

    # ---- filtering and rendering
    def _apply_filter(self) -> None:
        if not self.winfo_exists():
            return
        series_pick = self.series_filter_var.get()
        query = self.search_var.get().strip().lower()
        filtered: list[ChapterCard] = []
        for card in self.cards:
            if series_pick != ALL_SERIES and card.series != series_pick:
                continue
            if query:
                haystack = " ".join(
                    (card.series, card.chapter, card.translator, card.status_text)
                ).lower()
                if query not in haystack:
                    continue
            filtered.append(card)
        self.filtered_cards = filtered

        if self._selected_key is not None and not any(
            (c.series, c.chapter) == self._selected_key for c in filtered
        ):
            self._selected_key = None

        self._render_cards()
        self._render_table()
        self._sync_selection_widgets()
        self._update_buttons()

        total = len(self.cards)
        shown = len(filtered)
        if total == 0:
            self.summary_var.set("No chapters yet. Click “+ New series / run” to start.")
        elif shown == total:
            self.summary_var.set(f"{total} chapter(s)")
        else:
            self.summary_var.set(f"{shown} of {total} chapter(s)")

    def _render_cards(self) -> None:
        for child in self.strip_inner.winfo_children():
            child.destroy()
        self._card_frames.clear()
        self._visible_photos.clear()
        self._thumb_labels.clear()

        if not self.filtered_cards:
            self._thumb_token += 1
            self._thumbs_loading = False
            msg = "No matching chapters." if self.cards else "Your library is empty."
            label = ttk.Label(self.strip_inner, text=msg, style="Muted.TLabel", padding=(12, 24))
            label.pack(side="left")
            self._bind_wheel(label)
            self._update_strip_scroll()
            return

        thumb_w, thumb_h = self._thumb_size
        card_w = thumb_w + theme.px(16)
        missing: dict[ThumbKey, Path] = {}
        for card in self.filtered_cards:
            pair = (card.series, card.chapter)
            frame = tk.Frame(
                self.strip_inner,
                background=theme.SURFACE,
                highlightthickness=2,
                highlightbackground=theme.LINE,
                highlightcolor=theme.ACCENT,
                padx=theme.px(6),
                pady=theme.px(6),
                cursor="hand2",
            )
            frame.pack(side="left", padx=(0, theme.px(10)), fill="y")
            self._card_frames[pair] = frame

            key = self._card_keys.get(pair)
            photo = self._thumbs.get(key) if key is not None else None
            if photo is not None:
                self._visible_photos.append(photo)
                thumb = tk.Label(
                    frame,
                    image=photo,
                    width=thumb_w,
                    height=thumb_h,
                    background=theme.SUNKEN,
                    bd=0,
                )
            else:
                thumb = tk.Label(
                    frame,
                    text="No cover",
                    width=14,
                    height=9,
                    background=theme.SUNKEN,
                    foreground=theme.MUTED,
                    bd=0,
                )
                if key is not None and card.cover:
                    self._thumb_labels.setdefault(key, []).append(thumb)
                    if key not in missing and len(missing) < self._thumbs.capacity:
                        missing[key] = Path(card.cover)
            thumb.pack(pady=(0, theme.px(4)))

            title = tk.Label(
                frame,
                text=card.series,
                font=self.app.fonts["bold"],
                background=theme.SURFACE,
                foreground=theme.INK,
                anchor="w",
                width=16,
            )
            title.pack(fill="x")
            sub = tk.Label(
                frame,
                text=f"Ch. {card.chapter} · {card.pages}p",
                font=self.app.fonts["small"],
                background=theme.SURFACE,
                foreground=theme.MUTED,
                anchor="w",
            )
            sub.pack(fill="x")
            status = tk.Label(
                frame,
                text=card.status_text,
                font=self.app.fonts["small"],
                background=theme.SURFACE,
                foreground=STATUS_COLORS.get(card.status, theme.MUTED),
                anchor="w",
                wraplength=card_w,
                justify="left",
            )
            status.pack(fill="x")

            for widget in (frame, thumb, title, sub, status):
                widget.bind(
                    "<Button-1>",
                    lambda _e, s=card.series, c=card.chapter: self.select_card(s, c),
                )
                widget.bind(
                    "<Double-Button-1>",
                    lambda _e, item=card: self._open_default(item),
                )
                self._bind_wheel(widget)
        self._update_strip_scroll()
        if missing:
            self._load_missing_thumbs(missing)
        else:
            self._thumb_token += 1
            self._thumbs_loading = False

    def _render_table(self) -> None:
        rows = [
            (c.series, c.chapter, c.pages, c.status_text, c.translator, c.run_time)
            for c in self.filtered_cards
        ]
        self._syncing_selection = True
        try:
            fill_table(self.table, rows)
        finally:
            self._syncing_selection = False

    def _sync_selection_widgets(self) -> None:
        for pair, frame in self._card_frames.items():
            selected = pair == self._selected_key
            frame.configure(highlightbackground=theme.ACCENT if selected else theme.LINE)
        self._syncing_selection = True
        try:
            current = self.table.selection()
            if self._selected_key is None:
                if current:
                    self.table.selection_remove(*current)
            else:
                for idx, card in enumerate(self.filtered_cards):
                    if (card.series, card.chapter) == self._selected_key:
                        iid = str(idx)
                        if current != (iid,):
                            self.table.selection_set(iid)
                            self.table.see(iid)
                        break
        finally:
            self._syncing_selection = False

    # ---- selection & buttons
    def selected_card(self) -> ChapterCard | None:
        if self._selected_key is None:
            return None
        for card in self.filtered_cards:
            if (card.series, card.chapter) == self._selected_key:
                return card
        return None

    def select_card(self, series: str, chapter: str) -> None:
        if not any(c.series == series and c.chapter == chapter for c in self.filtered_cards):
            return
        self._selected_key = (series, chapter)
        self._sync_selection_widgets()
        self._update_buttons()

    def _table_selected(self) -> None:
        if self._syncing_selection:
            return
        selected = self.table.selection()
        if not selected:
            if self._selected_key is None:
                return
            self._selected_key = None
            self._sync_selection_widgets()
            self._update_buttons()
            return
        idx = int(selected[0])
        if 0 <= idx < len(self.filtered_cards):
            card = self.filtered_cards[idx]
            if (card.series, card.chapter) != self._selected_key:
                self.select_card(card.series, card.chapter)

    def _table_double_clicked(self) -> None:
        card = self.selected_card()
        if card is not None:
            self._open_default(card)

    def _update_buttons(self) -> None:
        card = self.selected_card()
        has_card = card is not None
        active = card is not None and self.app.jobs.is_active(card.series, card.chapter)
        exporting = card is not None and (slug(card.series), slug(card.chapter)) in self._exporting
        can_export = has_card and not active and not self._untargeted_busy() and not exporting
        can_continue = card is not None and card.status == "stopped" and not self.app.jobs.busy
        self.read_btn.configure(state="normal" if has_card else "disabled")
        self.review_btn.configure(state="normal" if has_card else "disabled")
        self.open_folder_btn.configure(state="normal" if has_card else "disabled")
        self.continue_btn.configure(state="normal" if can_continue else "disabled")
        for btn in (self.export_cbz_btn, self.export_draft_btn, self.export_folder_btn):
            btn.configure(state="normal" if can_export else "disabled")

    # ---- actions
    def _reader_tab(self) -> str:
        return "reader" if "reader" in self.app.tabs else "review"

    def _open_default(self, card: ChapterCard) -> None:
        tab = self._reader_tab() if card.status in ("done", "exported") else "review"
        self.app.open_chapter(card.series, card.chapter, tab=tab)

    def _open_read(self) -> None:
        card = self.selected_card()
        if card is not None:
            self.app.open_chapter(card.series, card.chapter, tab=self._reader_tab())

    def _open_review(self) -> None:
        card = self.selected_card()
        if card is not None:
            self.app.open_chapter(card.series, card.chapter, tab="review")

    def _continue_selected(self) -> None:
        card = self.selected_card()
        if card is not None:
            self.app.load_into_run(card.series, card.chapter)

    def _open_folder(self) -> None:
        card = self.selected_card()
        cfg = self.app.try_config()
        if card is None or cfg is None:
            return
        folder = Workspace(cfg.work_dir, card.series, card.chapter).root
        if folder.is_dir():
            services.open_path(folder)
        else:
            self.app.set_status(f"Folder not found: {folder}", "error")

    def export_selected(self, kind: str) -> None:
        """Export the selected chapter as ``"cbz"``, ``"draft"``, or ``"folder"``."""
        if kind not in ("cbz", "draft", "folder"):
            raise ValueError(f"Unknown export kind: {kind!r}")
        card = self.selected_card()
        if card is None:
            return
        if self._untargeted_busy() or self.app.jobs.is_active(card.series, card.chapter):
            self.app.set_status(
                f"Cannot export {card.series}, chapter {card.chapter}: run in progress.", "error"
            )
            return
        key = (slug(card.series), slug(card.chapter))
        if key in self._exporting:
            self.app.set_status(
                f"Export already in progress for {card.series}, chapter {card.chapter}.", "error"
            )
            return
        config_path = self.app.config_var.get()
        fake = self.app.fake_var.get()
        out_dir = ""
        if kind == "folder":
            cfg = self.app.try_config()
            if cfg is None:
                return
            default_dir = Path(cfg.work_dir) / slug(card.series) / "export"
            initial = (
                default_dir
                if default_dir.is_dir()
                else default_dir.parent
                if default_dir.parent.is_dir()
                else Path(cfg.work_dir)
            )
            out_dir = filedialog.askdirectory(
                parent=self,
                title=f"Export {card.series} ch. {card.chapter} images",
                initialdir=str(initial) if initial.is_dir() else None,
            )
            if not out_dir or key in self._exporting:
                return

        series, chapter = card.series, card.chapter
        self._exporting.add(key)
        self._update_buttons()
        self.app.set_status(f"Exporting {series}, chapter {chapter}…")

        def work() -> str:
            chapter_cfg = services.chapter_config(config_path, fake, series, chapter)
            if kind == "folder":
                return library.export_folder_msg(
                    chapter_cfg, series, chapter, draft=False, out_dir=out_dir
                )
            return library.export_cbz(chapter_cfg, series, chapter, draft=kind == "draft")

        def done(msg: str) -> None:
            self._exporting.discard(key)
            if not self.winfo_exists():
                return
            self._update_buttons()
            level = "error" if msg.startswith("Not exported:") else "ok"
            self.app.set_status(msg, level)
            self.reload_library()

        def failed(exc: BaseException) -> None:
            self._exporting.discard(key)
            if not self.winfo_exists():
                return
            self._update_buttons()
            self.app.set_status(f"Export failed: {type(exc).__name__}: {exc}", "error")

        self.app.jobs.side(work, done, failed)
