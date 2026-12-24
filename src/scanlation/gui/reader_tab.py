"""Native Tk Canvas reader tab: single page, two-page spread, and lazy vertical scroll."""

from __future__ import annotations

import contextlib
import sys
import tkinter as tk
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from tkinter import ttk
from typing import TYPE_CHECKING, Any, Generic, TypeVar

from PIL import Image, ImageTk

from ..web.reader import (
    LAYOUTS,
    ReaderPage,
    default_layout,
    key_turn,
    position_text,
    reader_pages,
    right_to_left,
    shown_indices,
    spread_of,
    turn,
)
from . import theme
from .library_tab import ThumbCache, ThumbKey
from .services import ChapterView
from .widgets import wheel_steps

if TYPE_CHECKING:
    from .app import App

T = TypeVar("T")
ReaderCacheKey = tuple[str, int, int, int]

TYPING_WIDGET_CLASSES = frozenset(
    {"Entry", "TEntry", "Text", "Combobox", "TCombobox", "Spinbox", "TSpinbox"}
)
_POPDOWN_FOCUS = object()


def safe_focus_get(widget: tk.Misc, *, fallback: Any = None) -> Any:
    """Return widget.focus_get(), or `fallback` if focus is in an unmapped/popdown widget."""
    try:
        return widget.focus_get()
    except (KeyError, tk.TclError):
        return fallback


def is_typing_widget(widget: Any) -> bool:
    """Return True when focus is inside a text-entry or combo/spinbox widget."""
    if widget is None:
        return False
    try:
        return widget.winfo_class() in TYPING_WIDGET_CLASSES
    except (AttributeError, tk.TclError):
        return False


def visible_scroll_window(
    offsets: Sequence[tuple[int, int]],
    view_top: float,
    view_bottom: float,
    buffer_pages: int = 2,
) -> set[int]:
    """Return page indices intersecting [view_top, view_bottom] plus buffer_pages."""
    if not offsets:
        return set()
    eff_bottom = max(view_bottom, view_top + 1.0)
    visible = [
        i for i, (top, bottom) in enumerate(offsets) if bottom > view_top and top < eff_bottom
    ]
    if not visible:
        if view_top >= offsets[-1][1]:
            anchor = len(offsets) - 1
        elif eff_bottom <= offsets[0][0]:
            anchor = 0
        else:
            anchor = min(
                range(len(offsets)),
                key=lambda i: min(abs(offsets[i][0] - view_top), abs(offsets[i][1] - view_top)),
            )
        lo = max(0, anchor - buffer_pages)
        hi = min(len(offsets) - 1, anchor + buffer_pages)
        return set(range(lo, hi + 1))
    lo = max(0, visible[0] - buffer_pages)
    hi = min(len(offsets) - 1, visible[-1] + buffer_pages)
    return set(range(lo, hi + 1))


class ReaderCache(Generic[T]):
    """Bounded LRU cache keyed by ``(str(path), mtime_ns, target_w, target_h)``."""

    def __init__(self, capacity: int = 12) -> None:
        self.capacity = max(1, capacity)
        self._items: OrderedDict[ReaderCacheKey, T] = OrderedDict()

    def __len__(self) -> int:
        return len(self._items)

    @staticmethod
    def key_for(path: Path | str, target_w: int, target_h: int) -> ReaderCacheKey | None:
        target = Path(path)
        try:
            st = target.stat()
        except OSError:
            return None
        return (str(target), st.st_mtime_ns, target_w, target_h)

    def get(self, key: ReaderCacheKey) -> T | None:
        if key not in self._items:
            return None
        self._items.move_to_end(key)
        return self._items[key]

    def put(self, key: ReaderCacheKey, value: T) -> None:
        self._items[key] = value
        self._items.move_to_end(key)
        while len(self._items) > self.capacity:
            self._items.popitem(last=False)

    def get_or_load(
        self,
        path: Path | str,
        target_w: int,
        target_h: int,
        loader: Callable[[Path, int, int], T],
    ) -> T | None:
        target = Path(path)
        key = self.key_for(target, target_w, target_h)
        if key is None:
            return None
        cached = self.get(key)
        if cached is not None:
            return cached
        value = loader(target, target_w, target_h)
        self.put(key, value)
        return value

    def clear(self) -> None:
        self._items.clear()


@dataclass
class _DisplayedSlot:
    """Retains strong references to both shown and raw PhotoImages for a Canvas item."""

    page_index: int
    page: ReaderPage
    item_id: int
    target_w: int
    target_h: int
    shown_photo: ImageTk.PhotoImage
    raw_photo: ImageTk.PhotoImage | None = None


def _decode_resized(path: Path, target_w: int, target_h: int) -> Image.Image:
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        if rgb.size == (target_w, target_h):
            return rgb
        method = (
            Image.Resampling.LANCZOS
            if target_w < rgb.width or target_h < rgb.height
            else Image.Resampling.BICUBIC
        )
        return rgb.resize((target_w, target_h), method)


def _unbind_one(widget: tk.Misc, sequence: str, funcid: str) -> None:
    with contextlib.suppress(tk.TclError):
        current = widget.bind(sequence)
        if current:
            kept = "\n".join(line for line in current.splitlines() if funcid not in line)
            widget.bind(sequence, kept)
        widget.deletecommand(funcid)


class ReaderTab(ttk.Frame):
    """Read a finished or in-progress chapter directly inside a native Tk Canvas."""

    ZOOM_STEPS = (0.25, 0.33, 0.5, 0.67, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)

    def __init__(self, master: tk.Misc, app: App):
        super().__init__(master, padding=(12, 8, 12, 8))
        self.app = app
        self.view: ChapterView | None = None
        self.pages: list[ReaderPage] = []
        self.page_index = 0
        self.rtl = False
        self.layout = LAYOUTS[0]
        self.showing_raw = False

        self._chapter_key: tuple[str, str] | None = None
        self._zoom: float | None = None
        self._scale = 1.0
        self._load_token = 0
        self._thumb_token = 0
        self._resize_after: str | None = None
        self._updating_scroll = False
        self._pin_page_index = False
        self._pinned_scroll_lo: float | None = None

        self._cache: ReaderCache[ImageTk.PhotoImage] = ReaderCache(capacity=12)
        self._thumbs: ThumbCache[ImageTk.PhotoImage] = ThumbCache(capacity=128)
        self._size_cache: dict[tuple[str, int], tuple[int, int]] = {}
        self._page_sizes: list[tuple[int, int]] = []
        self._displayed_slots: list[_DisplayedSlot] = []
        self._scroll_items: dict[int, _DisplayedSlot] = {}
        self._scroll_offsets: list[tuple[int, int]] = []
        self._scroll_targets: list[tuple[int, int]] = []
        self._scroll_total_w = 1
        self._scroll_total_h = 1

        self._thumb_size = (theme.px(60), theme.px(86))
        self._thumb_photos: list[ImageTk.PhotoImage] = []
        self._thumb_frames: list[tk.Frame] = []
        self._thumb_labels: dict[ThumbKey, list[tk.Label]] = {}

        self.layout_var = tk.StringVar(value=self.layout)
        self.pos_var = tk.StringVar(value="")

        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        self._build_toolbar().grid(row=0, column=0, sticky="ew", pady=(0, 6))
        self._build_canvas().grid(row=1, column=0, sticky="nsew")
        self._build_thumb_strip().grid(row=2, column=0, sticky="ew", pady=(6, 0))

        self._app_binds: list[tuple[str, str]] = []
        for seq, pressed in (
            ("<KeyPress-Left>", True),
            ("<KeyPress-Right>", True),
            ("<KeyPress-r>", True),
            ("<KeyPress-R>", True),
            ("<KeyRelease-r>", False),
            ("<KeyRelease-R>", False),
        ):
            funcid = self.app.bind(
                seq, lambda e, p=pressed: self._on_app_key(e, pressed=p), add="+"
            )
            if funcid:
                self._app_binds.append((seq, funcid))

        for seq in self._wheel_events(with_modifiers=True):
            funcid = self.app.bind(seq, self._on_app_wheel, add="+")
            if funcid:
                self._app_binds.append((seq, funcid))

        self._nb_bind_id = self.app.notebook.bind(
            "<<NotebookTabChanged>>", lambda _e: self._on_tab_changed(), add="+"
        )

    def destroy(self) -> None:
        self._load_token += 1
        self._thumb_token += 1
        if self._resize_after is not None:
            with contextlib.suppress(tk.TclError):
                self.after_cancel(self._resize_after)
            self._resize_after = None
        for seq, funcid in self._app_binds:
            _unbind_one(self.app, seq, funcid)
        self._app_binds.clear()
        if self._nb_bind_id:
            _unbind_one(self.app.notebook, "<<NotebookTabChanged>>", self._nb_bind_id)
            self._nb_bind_id = ""
        self._displayed_slots.clear()
        self._scroll_items.clear()
        self._thumb_photos.clear()
        self._thumb_labels.clear()
        self._cache.clear()
        super().destroy()

    # ---- layout construction
    def _build_toolbar(self) -> ttk.Frame:
        bar = ttk.Frame(self)
        left = ttk.Frame(bar)
        left.pack(side="left")
        for layout in LAYOUTS:
            ttk.Radiobutton(
                left,
                text=layout,
                value=layout,
                variable=self.layout_var,
                style="Toolbutton",
                command=lambda mode=layout: self.set_layout(mode),
            ).pack(side="left", padx=(0, 3))

        nav = ttk.Frame(bar)
        nav.pack(side="left", padx=(14, 0))
        self.prev_btn = ttk.Button(nav, text="Prev", command=lambda: self._step(-1), width=5)
        self.prev_btn.pack(side="left")
        ttk.Label(
            nav, textvariable=self.pos_var, style="Muted.TLabel", width=16, anchor="center"
        ).pack(side="left", padx=4)
        self.next_btn = ttk.Button(nav, text="Next", command=lambda: self._step(1), width=5)
        self.next_btn.pack(side="left")

        right = ttk.Frame(bar)
        right.pack(side="right")
        self.review_btn = ttk.Button(
            right,
            text="Open this page in Review",
            style="Accent.TButton",
            command=self.open_in_review,
        )
        self.review_btn.pack(side="right", padx=(10, 0))

        for text, cmd in (
            ("Fit", self.zoom_fit),
            ("+", lambda: self.zoom_step(1)),
            ("−", lambda: self.zoom_step(-1)),
        ):
            ttk.Button(right, text=text, command=cmd, width=len(text) + 1, padding=(6, 4)).pack(
                side="right", padx=(3, 0)
            )

        ttk.Label(right, text="Hold R to peek raw", style="Small.TLabel").pack(
            side="right", padx=(0, 10)
        )
        return bar

    def _build_canvas(self) -> ttk.Frame:
        frame = ttk.Frame(self)
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(
            frame,
            background=theme.CANVAS_BG,
            highlightthickness=0,
            bd=0,
        )
        self._ybar = ttk.Scrollbar(frame, orient="vertical", command=self._yview_cmd)
        self._xbar = ttk.Scrollbar(frame, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(
            yscrollcommand=self._on_yscroll,
            xscrollcommand=lambda lo, hi: self._scrolled(self._xbar, lo, hi, always_scroll=False),
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self._ybar.grid(row=0, column=1, sticky="ns")
        self._xbar.grid(row=1, column=0, sticky="ew")
        self._ybar.grid_remove()
        self._xbar.grid_remove()

        self.canvas.bind("<Configure>", lambda _e: self._schedule_resize(), add="+")
        self.canvas.bind("<Button-1>", lambda _e: self.canvas.focus_set(), add="+")
        return frame

    def _build_thumb_strip(self) -> ttk.Frame:
        frame = ttk.Frame(self)
        frame.columnconfigure(0, weight=1)
        self.thumb_canvas = tk.Canvas(
            frame,
            height=self._thumb_size[1] + theme.px(28),
            background=theme.BG,
            highlightthickness=1,
            highlightbackground=theme.LINE,
            bd=0,
        )
        self.thumb_xbar = ttk.Scrollbar(frame, orient="horizontal", command=self.thumb_canvas.xview)
        self.thumb_canvas.configure(xscrollcommand=self.thumb_xbar.set)
        self.thumb_canvas.grid(row=0, column=0, sticky="ew")
        self.thumb_xbar.grid(row=1, column=0, sticky="ew")

        self.thumb_inner = ttk.Frame(self.thumb_canvas, padding=(6, 4))
        self.thumb_canvas.create_window(0, 0, window=self.thumb_inner, anchor="nw")
        self.thumb_inner.bind("<Configure>", lambda _e: self._update_thumb_scroll(), add="+")
        self.thumb_canvas.bind("<Configure>", lambda _e: self._update_thumb_scroll(), add="+")
        return frame

    @staticmethod
    def _wheel_events(*, with_modifiers: bool = False) -> tuple[str, ...]:
        events: list[str] = ["<MouseWheel>"]
        if with_modifiers:
            events.extend(("<Shift-MouseWheel>", "<Control-MouseWheel>"))
        if sys.platform.startswith("linux"):
            events.extend(("<Button-4>", "<Button-5>"))
        return tuple(events)

    def _on_thumb_wheel(self, event: tk.Event) -> str:
        self.thumb_canvas.xview_scroll(wheel_steps(event) * 3, "units")
        return "break"

    def _update_thumb_scroll(self) -> None:
        w = max(self.thumb_inner.winfo_reqwidth(), self.thumb_canvas.winfo_width())
        h = max(self.thumb_inner.winfo_reqheight(), self.thumb_canvas.winfo_height())
        self.thumb_canvas.configure(scrollregion=(0, 0, w, h))

    # ---- app hooks
    def refresh(self, view: ChapterView) -> None:
        self.view = view
        new_key = (view.series, view.chapter)
        new_pages = reader_pages(view)
        same_chapter = new_key == self._chapter_key and bool(self.pages)
        self._chapter_key = new_key
        self.pages = new_pages
        self.rtl = right_to_left(view)
        self.showing_raw = False
        self._load_token += 1
        self._page_sizes = [self._read_page_size(p.shown) for p in self.pages]

        if not same_chapter:
            self.page_index = 0
            self._zoom = None
            self.layout = default_layout(view)
            self.layout_var.set(self.layout)
        elif self.pages:
            self.page_index = max(0, min(self.page_index, len(self.pages) - 1))
        else:
            self.page_index = 0

        self._rebuild_thumbs()
        self._render()
        self._update_controls()

    def set_busy(self, busy: bool) -> None:
        del busy
        self._update_controls()

    # ---- public navigation & controls
    def go_to(self, index: int) -> None:
        if not self.pages:
            self.page_index = 0
            return
        clamped = max(0, min(index, len(self.pages) - 1))
        if self.layout == LAYOUTS[2]:
            self.page_index = clamped
            if self._scroll_offsets and self._scroll_total_h > 0:
                top = self._scroll_offsets[clamped][0]
                self._pin_page_index = True
                self._pinned_scroll_lo = None
                self.canvas.yview_moveto(top / self._scroll_total_h)
                self._pinned_scroll_lo = float(self.canvas.yview()[0])
                self._update_scroll_visible(update_page_index=False)
            self._highlight_thumbs()
            self._update_controls()
            return
        self.page_index = clamped
        self._render()
        self._highlight_thumbs()
        self._update_controls()

    def set_layout(self, layout: str) -> None:
        if layout not in LAYOUTS:
            return
        if layout != self.layout:
            self.layout = layout
            self.layout_var.set(layout)
            self._render()
            self._highlight_thumbs()
            self._update_controls()

    def set_raw_peek(self, on: bool) -> bool:
        """Toggle Hold-R raw image peek. Returns False on no-op or Windows auto-repeat."""
        if not self.pages or on == self.showing_raw:
            return False
        self.showing_raw = on
        for slot in self._active_slots():
            if on:
                if slot.raw_photo is None:
                    slot.raw_photo = self._get_or_load_photo(
                        slot.page.raw, slot.target_w, slot.target_h
                    )
                if slot.raw_photo is not None:
                    self.canvas.itemconfigure(slot.item_id, image=slot.raw_photo)
            else:
                self.canvas.itemconfigure(slot.item_id, image=slot.shown_photo)
        return True

    def handle_key(self, keysym: str, *, pressed: bool, focus_widget: Any = None) -> bool:
        """Handle Reader keyboard shortcuts, respecting typing focus and Hold-R auto-repeat."""
        if is_typing_widget(focus_widget) or not self.pages:
            return False
        if keysym.lower() == "r":
            return self.set_raw_peek(pressed)
        if not pressed:
            return False
        if keysym in ("Left", "Right"):
            arrow = "ArrowLeft" if keysym == "Left" else "ArrowRight"
            target = key_turn(self.page_index, len(self.pages), self.layout, arrow, self.rtl)
            self.go_to(target)
            return True
        return False

    def open_in_review(self) -> None:
        if self.view is None or not self.view.series:
            return
        self.app.open_chapter(
            self.view.series,
            self.view.chapter,
            tab="review",
            page_index=self.page_index,
        )

    def zoom_fit(self) -> None:
        self._zoom = None
        self._render()

    def zoom_to(self, zoom: float) -> None:
        self._zoom = zoom
        self._render()

    def zoom_step(self, direction: int) -> None:
        current = self._scale
        if direction > 0:
            target = next((z for z in self.ZOOM_STEPS if z > current * 1.01), self.ZOOM_STEPS[-1])
        else:
            target = next(
                (z for z in reversed(self.ZOOM_STEPS) if z < current * 0.99), self.ZOOM_STEPS[0]
            )
        self.zoom_to(target)

    # ---- internal helpers
    def _step(self, direction: int) -> None:
        if not self.pages:
            return
        self.go_to(turn(self.page_index, len(self.pages), self.layout, direction > 0))

    def _active_slots(self) -> Iterable[_DisplayedSlot]:
        if self.layout == LAYOUTS[2]:
            return self._scroll_items.values()
        return self._displayed_slots

    def _on_app_key(self, event: tk.Event, *, pressed: bool) -> str | None:
        if not self.winfo_exists():
            return None
        if self.app.current_tab() != "reader":
            if not pressed and event.keysym.lower() == "r" and self.showing_raw:
                self.set_raw_peek(False)
            return None
        focus = safe_focus_get(self.app, fallback=_POPDOWN_FOCUS)
        if focus is _POPDOWN_FOCUS:
            return None
        handled = self.handle_key(event.keysym, pressed=pressed, focus_widget=focus)
        return "break" if handled else None

    @staticmethod
    def _is_descendant(widget: Any, container: tk.Misc) -> bool:
        if widget is None:
            return False
        if widget is container:
            return True
        try:
            w_path, c_path = str(widget), str(container)
        except tk.TclError:
            return False
        return w_path == c_path or w_path.startswith(c_path + ".")

    @staticmethod
    def _widget_contains(container: tk.Misc, x_root: int, y_root: int) -> bool:
        try:
            if not container.winfo_ismapped():
                return False
            cx, cy = container.winfo_rootx(), container.winfo_rooty()
            cw, ch = container.winfo_width(), container.winfo_height()
        except tk.TclError:
            return False
        return cx <= x_root < cx + cw and cy <= y_root < cy + ch

    def _on_app_wheel(self, event: tk.Event) -> str | None:
        if not self.winfo_exists() or self.app.current_tab() != "reader":
            return None
        x_root = getattr(event, "x_root", None)
        y_root = getattr(event, "y_root", None)
        hit: tk.Misc | None = None
        if isinstance(x_root, int) and isinstance(y_root, int):
            with contextlib.suppress(KeyError, tk.TclError):
                hit = self.winfo_containing(x_root, y_root)

        if self._is_descendant(hit, self.canvas):
            return self._on_canvas_wheel(event)
        if self._is_descendant(hit, self.thumb_canvas):
            return self._on_thumb_wheel(event)
        if hit is None and isinstance(x_root, int) and isinstance(y_root, int):
            if self._widget_contains(self.canvas, x_root, y_root):
                return self._on_canvas_wheel(event)
            if self._widget_contains(self.thumb_canvas, x_root, y_root):
                return self._on_thumb_wheel(event)
        if self._is_descendant(getattr(event, "widget", None), self.canvas):
            return self._on_canvas_wheel(event)
        if self._is_descendant(getattr(event, "widget", None), self.thumb_canvas):
            return self._on_thumb_wheel(event)
        return None

    def _on_tab_changed(self) -> None:
        if self.showing_raw and self.app.current_tab() != "reader":
            self.set_raw_peek(False)

    def _update_controls(self) -> None:
        count = len(self.pages)
        text = position_text(self.page_index, count, self.layout) if count else "No pages"
        self.pos_var.set(text)
        has_pages = count > 0
        self.prev_btn.configure(state="normal" if has_pages and self.page_index > 0 else "disabled")
        if self.layout == LAYOUTS[1] and has_pages:
            shown = spread_of(self.page_index, count)
            at_end = shown[-1] >= count - 1
            at_start = shown[0] <= 0
            self.prev_btn.configure(state="disabled" if at_start else "normal")
            self.next_btn.configure(state="disabled" if at_end else "normal")
        else:
            self.next_btn.configure(
                state="normal" if has_pages and self.page_index < count - 1 else "disabled"
            )
        self.review_btn.configure(
            state="normal" if self.view is not None and bool(self.view.series) else "disabled"
        )

    def _canvas_size(self) -> tuple[int, int]:
        w = self.canvas.winfo_width()
        h = self.canvas.winfo_height()
        if w <= 1:
            w = max(self.canvas.winfo_reqwidth(), theme.px(760))
        if h <= 1:
            h = max(self.canvas.winfo_reqheight(), theme.px(520))
        return (max(w, 40), max(h, 40))

    def _read_page_size(self, path: str) -> tuple[int, int]:
        target = Path(path)
        try:
            st = target.stat()
        except OSError:
            return (800, 1100)
        key = (str(target), st.st_mtime_ns)
        cached = self._size_cache.get(key)
        if cached is not None:
            return cached
        try:
            with Image.open(target) as img:
                size = img.size
        except (OSError, ValueError):
            size = (800, 1100)
        self._size_cache[key] = size
        return size

    def _target_size_for(
        self, natural_w: int, natural_h: int, cw: int, ch: int, *, cols: int = 1
    ) -> tuple[int, int, float]:
        nw = max(1, natural_w)
        nh = max(1, natural_h)
        if self._zoom is not None:
            scale = self._zoom
        elif self.layout == LAYOUTS[2]:
            fit_w = min(max(cw - 24, 120), theme.px(860))
            scale = fit_w / nw
        else:
            margin = 16
            gap = theme.px(8) if cols > 1 else 0
            avail_w = max((cw - margin - gap) // cols, 40)
            avail_h = max(ch - margin, 40)
            scale = max(min(avail_w / nw, avail_h / nh, 2.0), 0.02)
        return (max(1, round(nw * scale)), max(1, round(nh * scale)), scale)

    def _get_or_load_photo(
        self, path: str, target_w: int, target_h: int
    ) -> ImageTk.PhotoImage | None:
        try:
            return self._cache.get_or_load(
                Path(path),
                target_w,
                target_h,
                lambda p, w, h: ImageTk.PhotoImage(_decode_resized(p, w, h)),
            )
        except (OSError, ValueError):
            return None

    # ---- canvas rendering
    def _schedule_resize(self) -> None:
        if self._resize_after is not None:
            self.after_cancel(self._resize_after)
        self._resize_after = self.after(50, self._render)

    def _scrolled(
        self, bar: ttk.Scrollbar, lo: float | str, hi: float | str, *, always_scroll: bool
    ) -> None:
        bar.set(lo, hi)
        needed = always_scroll or (float(lo) > 0.0 or float(hi) < 1.0)
        if needed and not bar.winfo_ismapped():
            bar.grid()
        elif not needed and bar.winfo_ismapped():
            bar.grid_remove()

    def _yview_cmd(self, *args: Any) -> None:
        self._pin_page_index = False
        self.canvas.yview(*args)
        if self.layout == LAYOUTS[2]:
            self._update_scroll_visible(update_page_index=True)

    def _on_yscroll(self, lo: float | str, hi: float | str) -> None:
        self._scrolled(self._ybar, lo, hi, always_scroll=self.layout == LAYOUTS[2])
        if self.layout == LAYOUTS[2] and not self._updating_scroll:
            lo_f = float(lo)
            update_idx = True
            if self._pin_page_index and (
                self._pinned_scroll_lo is None or abs(lo_f - self._pinned_scroll_lo) < 1e-4
            ):
                update_idx = False
            else:
                self._pin_page_index = False
            self._update_scroll_visible(lo=lo_f, hi=float(hi), update_page_index=update_idx)

    def _on_canvas_wheel(self, event: tk.Event) -> str:
        steps = wheel_steps(event)
        state = int(event.state) if isinstance(event.state, int) else 0
        if state & 0x4:
            self.zoom_step(-steps)
        elif state & 0x1:
            self.canvas.xview_scroll(steps * 3, "units")
        else:
            self._pin_page_index = False
            self.canvas.yview_scroll(steps * 3, "units")
            if self.layout == LAYOUTS[2]:
                self._update_scroll_visible(update_page_index=True)
        return "break"

    def _render(self) -> None:
        self._resize_after = None
        self._load_token += 1
        self.canvas.delete("all")
        self._displayed_slots.clear()
        self._scroll_items.clear()
        self._scroll_offsets = []
        self._scroll_targets = []

        cw, ch = self._canvas_size()
        if not self.pages:
            self.canvas.configure(scrollregion=(0, 0, cw, ch))
            self.canvas.create_text(
                cw // 2,
                ch // 2,
                text="No pages to read yet.",
                fill="#C9CCD1",
                justify="center",
            )
            return

        if self.layout == LAYOUTS[2]:
            self._render_vertical_scroll(cw, ch)
        else:
            self._render_paged(cw, ch)
        self._schedule_preload(cw, ch)

    def _render_paged(self, cw: int, ch: int) -> None:
        indices = shown_indices(self.page_index, len(self.pages), self.layout)
        order = list(indices)
        if self.layout == LAYOUTS[1] and self.rtl:
            order.reverse()
        cols = max(1, len(order))
        gap = theme.px(8) if cols > 1 else 0

        targets: list[tuple[int, int, int]] = []
        for idx in order:
            nw, nh = self._page_sizes[idx]
            tw, th, scale = self._target_size_for(nw, nh, cw, ch, cols=cols)
            self._scale = scale
            targets.append((idx, tw, th))

        total_w = sum(tw for _, tw, _ in targets) + gap * (cols - 1)
        max_h = max(th for _, _, th in targets)
        x = max((cw - total_w) // 2, 0)
        for idx, tw, th in targets:
            page = self.pages[idx]
            shown_photo = self._get_or_load_photo(page.shown, tw, th)
            if shown_photo is not None:
                raw_photo = self._get_or_load_photo(page.raw, tw, th) if self.showing_raw else None
                active = raw_photo if (self.showing_raw and raw_photo is not None) else shown_photo
                y = max((ch - th) // 2, 0)
                item_id = self.canvas.create_image(x, y, image=active, anchor="nw")
                self._displayed_slots.append(
                    _DisplayedSlot(
                        page_index=idx,
                        page=page,
                        item_id=item_id,
                        target_w=tw,
                        target_h=th,
                        shown_photo=shown_photo,
                        raw_photo=raw_photo,
                    )
                )
            x += tw + gap
        self.canvas.configure(scrollregion=(0, 0, max(total_w, cw), max(max_h, ch)))
        self.canvas.xview_moveto(0.0)
        self.canvas.yview_moveto(0.0)

    def _render_vertical_scroll(self, cw: int, ch: int) -> None:
        y = 0
        offsets: list[tuple[int, int]] = []
        targets: list[tuple[int, int]] = []
        max_w = 0
        for nw, nh in self._page_sizes:
            tw, th, scale = self._target_size_for(nw, nh, cw, ch, cols=1)
            self._scale = scale
            offsets.append((y, y + th))
            targets.append((tw, th))
            y += th
            max_w = max(max_w, tw)

        self._scroll_offsets = offsets
        self._scroll_targets = targets
        self._scroll_total_w = max(cw, max_w)
        self._scroll_total_h = max(y, ch)
        self.canvas.configure(scrollregion=(0, 0, self._scroll_total_w, self._scroll_total_h))
        if offsets and 0 <= self.page_index < len(offsets) and self._scroll_total_h > 0:
            self._pin_page_index = True
            self._pinned_scroll_lo = None
            self.canvas.yview_moveto(offsets[self.page_index][0] / self._scroll_total_h)
            self._pinned_scroll_lo = float(self.canvas.yview()[0])
        self._update_scroll_visible(update_page_index=False)

    def _update_scroll_visible(
        self,
        *,
        lo: float | None = None,
        hi: float | None = None,
        update_page_index: bool = True,
    ) -> None:
        if self.layout != LAYOUTS[2] or not self._scroll_offsets or self._updating_scroll:
            return
        self._updating_scroll = True
        try:
            if lo is None or hi is None:
                lo, hi = self.canvas.yview()
            _, ch = self._canvas_size()
            total_h = max(self._scroll_total_h, 1)
            view_top = lo * total_h
            view_bottom = hi * total_h if hi > lo else view_top + ch
            needed = visible_scroll_window(
                self._scroll_offsets, view_top, view_bottom, buffer_pages=2
            )

            for idx in list(self._scroll_items):
                if idx not in needed:
                    slot = self._scroll_items.pop(idx)
                    self.canvas.delete(slot.item_id)

            for idx in sorted(needed):
                if idx in self._scroll_items:
                    continue
                page = self.pages[idx]
                tw, th = self._scroll_targets[idx]
                shown_photo = self._get_or_load_photo(page.shown, tw, th)
                if shown_photo is None:
                    continue
                raw_photo = self._get_or_load_photo(page.raw, tw, th) if self.showing_raw else None
                active = raw_photo if (self.showing_raw and raw_photo is not None) else shown_photo
                x = max((self._scroll_total_w - tw) // 2, 0)
                y = self._scroll_offsets[idx][0]
                item_id = self.canvas.create_image(x, y, image=active, anchor="nw")
                self._scroll_items[idx] = _DisplayedSlot(
                    page_index=idx,
                    page=page,
                    item_id=item_id,
                    target_w=tw,
                    target_h=th,
                    shown_photo=shown_photo,
                    raw_photo=raw_photo,
                )

            if update_page_index:
                visible_now = visible_scroll_window(
                    self._scroll_offsets, view_top, view_bottom, buffer_pages=0
                )
                if visible_now:
                    top_page = min(visible_now)
                    if top_page != self.page_index:
                        self.page_index = top_page
                        self._highlight_thumbs()
                        self._update_controls()
        finally:
            self._updating_scroll = False

    # ---- background preloading
    def _schedule_preload(self, cw: int, ch: int) -> None:
        if not self.pages:
            return
        requests: dict[ReaderCacheKey, tuple[Path, int, int]] = {}

        def enqueue(path_str: str, tw: int, th: int) -> None:
            key = ReaderCache.key_for(path_str, tw, th)
            if key is not None and self._cache.get(key) is None and key not in requests:
                requests[key] = (Path(path_str), tw, th)

        for slot in self._active_slots():
            enqueue(slot.page.raw, slot.target_w, slot.target_h)

        if self.layout != LAYOUTS[2]:
            neighbors: set[int] = set()
            for forward in (True, False):
                target = turn(self.page_index, len(self.pages), self.layout, forward)
                neighbors.update(shown_indices(target, len(self.pages), self.layout))
            cols = 2 if self.layout == LAYOUTS[1] else 1
            for idx in neighbors:
                nw, nh = self._page_sizes[idx]
                c = cols if (cols == 1 or len(spread_of(idx, len(self.pages))) == 2) else 1
                tw, th, _ = self._target_size_for(nw, nh, cw, ch, cols=c)
                enqueue(self.pages[idx].shown, tw, th)
                enqueue(self.pages[idx].raw, tw, th)

        if not requests:
            return

        token = self._load_token

        def work() -> tuple[int, list[tuple[ReaderCacheKey, Image.Image]]]:
            decoded: list[tuple[ReaderCacheKey, Image.Image]] = []
            for key, (path, tw, th) in requests.items():
                try:
                    decoded.append((key, _decode_resized(path, tw, th)))
                except (OSError, ValueError):
                    continue
            return token, decoded

        def done(result: tuple[int, list[tuple[ReaderCacheKey, Image.Image]]]) -> None:
            got_token, decoded = result
            if not self.winfo_exists() or got_token != self._load_token:
                return
            for key, img in decoded:
                photo = ImageTk.PhotoImage(img)
                self._cache.put(key, photo)
                for slot in self._active_slots():
                    if ReaderCache.key_for(slot.page.raw, slot.target_w, slot.target_h) == key:
                        slot.raw_photo = photo
                        if self.showing_raw:
                            self.canvas.itemconfigure(slot.item_id, image=photo)

        def failed(_exc: BaseException) -> None:
            return

        self.app.jobs.side(work, done, failed)

    # ---- bottom thumbnail strip
    def _rebuild_thumbs(self) -> None:
        self._thumb_token += 1
        for child in self.thumb_inner.winfo_children():
            child.destroy()
        self._thumb_photos.clear()
        self._thumb_frames.clear()
        self._thumb_labels.clear()

        if not self.pages:
            self._update_thumb_scroll()
            return

        tw, th = self._thumb_size
        missing: dict[ThumbKey, Path] = {}
        for idx, page in enumerate(self.pages):
            frame = tk.Frame(
                self.thumb_inner,
                background=theme.SURFACE,
                highlightthickness=2,
                highlightbackground=theme.LINE,
                padx=2,
                pady=2,
                cursor="hand2",
            )
            frame.pack(side="left", padx=(0, theme.px(6)))
            self._thumb_frames.append(frame)

            path = Path(page.shown)
            key = ThumbCache.key_for(path)
            photo = self._thumbs.get(key) if key is not None else None
            if photo is not None:
                self._thumb_photos.append(photo)
                img_lbl = tk.Label(
                    frame, image=photo, width=tw, height=th, background=theme.SUNKEN, bd=0
                )
            else:
                img_lbl = tk.Label(
                    frame,
                    text=str(idx + 1),
                    width=7,
                    height=4,
                    background=theme.SUNKEN,
                    foreground=theme.MUTED,
                    bd=0,
                )
                if key is not None:
                    self._thumb_labels.setdefault(key, []).append(img_lbl)
                    if key not in missing and len(missing) < self._thumbs.capacity:
                        missing[key] = path
            img_lbl.pack()

            num_lbl = tk.Label(
                frame,
                text=str(idx + 1),
                font=self.app.fonts["small"],
                background=theme.SURFACE,
                foreground=theme.MUTED,
            )
            num_lbl.pack()

            for w in (frame, img_lbl, num_lbl):
                w.bind("<Button-1>", lambda _e, i=idx: self.go_to(i))

        self._highlight_thumbs()
        self._update_thumb_scroll()
        if missing:
            self._load_thumbs_bg(missing)

    def _highlight_thumbs(self) -> None:
        if not self._thumb_frames:
            return
        active = set(shown_indices(self.page_index, len(self.pages), self.layout))
        if self.layout == LAYOUTS[2]:
            active = {self.page_index}
        for idx, frame in enumerate(self._thumb_frames):
            frame.configure(highlightbackground=theme.ACCENT if idx in active else theme.LINE)
        if 0 <= self.page_index < len(self._thumb_frames) and len(self._thumb_frames) > 1:
            self.thumb_canvas.xview_moveto(
                max(0.0, (self.page_index - 1) / len(self._thumb_frames))
            )

    def _load_thumbs_bg(self, missing: dict[ThumbKey, Path]) -> None:
        token = self._thumb_token
        thumb_size = self._thumb_size

        def work() -> tuple[int, dict[ThumbKey, Image.Image]]:
            loaded: dict[ThumbKey, Image.Image] = {}
            for key, path in missing.items():
                try:
                    with Image.open(path) as img:
                        rgb = img.convert("RGB")
                        rgb.thumbnail(thumb_size, Image.Resampling.LANCZOS)
                        loaded[key] = rgb
                except (OSError, ValueError):
                    continue
            return token, loaded

        def done(result: tuple[int, dict[ThumbKey, Image.Image]]) -> None:
            got_token, loaded = result
            if not self.winfo_exists() or got_token != self._thumb_token:
                return
            tw, th = self._thumb_size
            for key, img in loaded.items():
                photo = ImageTk.PhotoImage(img)
                self._thumbs.put(key, photo)
                for lbl in self._thumb_labels.get(key, ()):
                    if lbl.winfo_exists():
                        self._thumb_photos.append(photo)
                        lbl.configure(image=photo, text="", width=tw, height=th)

        def failed(_exc: BaseException) -> None:
            return

        self.app.jobs.side(work, done, failed)
