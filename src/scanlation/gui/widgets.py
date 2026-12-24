"""Reusable widgets: a zoomable page view with clickable text boxes, tables, small helpers."""

from __future__ import annotations

import sys
import tkinter as tk
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, ttk

from PIL import Image, ImageTk

from ..schema import BBox
from . import theme

IMAGE_TYPES = [("Images", "*.png *.jpg *.jpeg *.webp *.bmp"), ("All files", "*.*")]


@dataclass
class Box:
    """A rectangle drawn over the page, in image pixel coordinates."""

    key: str
    x1: int
    y1: int
    x2: int
    y2: int
    label: str = ""
    color: str = theme.ACCENT
    dashed: bool = False


def canvas_to_bbox(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    origin: tuple[int, int],
    scale: float,
    width: int,
    height: int,
    min_box: int = 8,
) -> BBox | None:
    """Convert canvas coordinates to a clamped image-pixel BBox, or None if too small."""
    if scale <= 0 or width <= 0 or height <= 0:
        return None
    ox, oy = origin
    ix0 = (min(x0, x1) - ox) / scale
    iy0 = (min(y0, y1) - oy) / scale
    ix1 = (max(x0, x1) - ox) / scale
    iy1 = (max(y0, y1) - oy) / scale
    box = BBox(
        x1=max(0, min(width, int(round(ix0)))),
        y1=max(0, min(height, int(round(iy0)))),
        x2=max(0, min(width, int(round(ix1)))),
        y2=max(0, min(height, int(round(iy1)))),
    )
    if box.w < min_box or box.h < min_box:
        return None
    return box


class ImageView(ttk.Frame):
    """Shows one image, fitted to the frame or at a zoom level, with optional boxes."""

    ZOOM_STEPS = (0.25, 0.33, 0.5, 0.67, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)

    def __init__(
        self,
        master: tk.Misc,
        on_box: Callable[[str], None] | None = None,
        on_draw: Callable[[BBox], None] | None = None,
    ):
        super().__init__(master)
        self.on_box = on_box
        self.on_draw = on_draw
        self.canvas = tk.Canvas(
            self,
            width=theme.px(520),
            height=theme.px(400),
            background=theme.CANVAS_BG,
            highlightthickness=0,
            bd=0,
        )
        self._ybar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self._xbar = ttk.Scrollbar(self, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(
            yscrollcommand=lambda lo, hi: self._scrolled(self._ybar, lo, hi),
            xscrollcommand=lambda lo, hi: self._scrolled(self._xbar, lo, hi),
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self._ybar.grid(row=0, column=1, sticky="ns")
        self._xbar.grid(row=1, column=0, sticky="ew")
        self._ybar.grid_remove()
        self._xbar.grid_remove()
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

        self._image: Image.Image | None = None
        self._photo: ImageTk.PhotoImage | None = None
        self._boxes: list[Box] = []
        self._selected: str | None = None
        self._placeholder = ""
        self._zoom: float | None = None  # None = fit to the frame
        self._scale = 1.0
        self._origin = (0, 0)
        self._pending: str | None = None
        self._tool = "pick"
        self._drag_start: tuple[float, float] | None = None
        self._rubber_id: int | None = None

        self.canvas.bind("<Configure>", lambda _e: self._schedule())
        self.canvas.bind("<Button-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._drag)
        self.canvas.bind("<ButtonRelease-1>", self._release)
        self.canvas.bind("<Enter>", lambda _e: self._bind_wheel(True))
        self.canvas.bind("<Leave>", lambda _e: self._bind_wheel(False))

    def destroy(self) -> None:
        if self._pending is not None:
            self.after_cancel(self._pending)
            self._pending = None
        self._bind_wheel(False)
        super().destroy()

    # ---- public
    def show(
        self,
        image: Image.Image | None,
        boxes: Sequence[Box] = (),
        selected: str | None = None,
        placeholder: str = "",
    ) -> None:
        self._image = image
        self._boxes = list(boxes)
        self._selected = selected
        self._placeholder = placeholder
        self._render()

    def select(self, key: str | None) -> None:
        if key != self._selected:
            self._selected = key
            self._draw_boxes()

    def set_tool(self, tool: str) -> None:
        """Switch canvas interaction between 'pick' (click boxes) and 'draw' (rubber-band)."""
        self._tool = "draw" if tool == "draw" else "pick"
        self._clear_rubber()
        self.canvas.configure(cursor="crosshair" if self._tool == "draw" else "")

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

    @property
    def scale(self) -> float:
        return self._scale

    # ---- drawing
    def _scrolled(self, bar: ttk.Scrollbar, lo: float | str, hi: float | str) -> None:
        """Scrollbars only appear while zoomed in past the frame."""
        bar.set(lo, hi)
        needed = self._zoom is not None and (float(lo) > 0.0 or float(hi) < 1.0)
        if needed and not bar.winfo_ismapped():
            bar.grid()
        elif not needed and bar.winfo_ismapped():
            bar.grid_remove()

    def _schedule(self) -> None:
        if self._pending is not None:
            self.after_cancel(self._pending)
        self._pending = self.after(50, self._render)

    def _render(self) -> None:
        self._pending = None
        self._drag_start = None
        self._rubber_id = None
        canvas = self.canvas
        canvas.delete("all")
        width, height = max(canvas.winfo_width(), 2), max(canvas.winfo_height(), 2)
        if self._image is None:
            self._photo = None
            canvas.configure(scrollregion=(0, 0, width, height))
            if self._placeholder:
                canvas.create_text(
                    width // 2,
                    height // 2,
                    text=self._placeholder,
                    fill="#C9CCD1",
                    width=max(width - 60, 100),
                    justify="center",
                )
            return
        image = self._image
        if self._zoom is None:
            margin = 16
            scale = min((width - margin) / image.width, (height - margin) / image.height)
            scale = max(min(scale, 2.0), 0.02)
        else:
            scale = self._zoom
        self._scale = scale
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        if size != image.size:
            method = Image.Resampling.LANCZOS if scale < 1 else Image.Resampling.BICUBIC
            image = image.resize(size, method)
        self._photo = ImageTk.PhotoImage(image)
        self._origin = (max((width - size[0]) // 2, 0), max((height - size[1]) // 2, 0))
        canvas.create_image(*self._origin, image=self._photo, anchor="nw")
        canvas.configure(scrollregion=(0, 0, max(size[0], width), max(size[1], height)))
        self._draw_boxes()

    def _draw_boxes(self) -> None:
        canvas = self.canvas
        canvas.delete("box")
        if self._image is None:
            return
        ox, oy = self._origin
        s = self._scale
        ordered = sorted(self._boxes, key=lambda b: b.key == self._selected)  # selected on top
        for box in ordered:
            chosen = box.key == self._selected
            x1, y1, x2, y2 = (ox + box.x1 * s, oy + box.y1 * s, ox + box.x2 * s, oy + box.y2 * s)
            canvas.create_rectangle(
                x1,
                y1,
                x2,
                y2,
                outline=box.color,
                width=3 if chosen else 1.5,
                dash=(4, 3) if box.dashed and not chosen else (),
                tags="box",
            )
            if box.label:
                # The number sits on top of the box like a tab, so it does not cover the
                # lettering. At the very top of the page there is no room: put it inside.
                text = canvas.create_text(
                    x1 + 4, y1 - 2, text=box.label, anchor="sw", fill="#FFFFFF", tags="box"
                )
                if canvas.bbox(text)[1] < oy:
                    canvas.itemconfigure(text, anchor="nw")
                    canvas.coords(text, x1 + 5, y1 + 2)
                tx1, ty1, tx2, ty2 = canvas.bbox(text)
                tag = canvas.create_rectangle(
                    tx1 - 4,
                    ty1 - 1,
                    tx2 + 4,
                    ty2 + 1,
                    fill=box.color,
                    outline=box.color,
                    tags="box",
                )
                canvas.tag_lower(tag, text)

    # ---- events
    def _clear_rubber(self) -> None:
        self._drag_start = None
        self._rubber_id = None
        self.canvas.delete("rubber")

    def _press(self, event: tk.Event) -> None:
        if self._tool == "draw":
            if self._image is None:
                return
            cx, cy = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
            self._clear_rubber()
            self._drag_start = (cx, cy)
            self._rubber_id = self.canvas.create_rectangle(
                cx,
                cy,
                cx,
                cy,
                outline=theme.ACCENT,
                width=2,
                dash=(4, 3),
                tags="rubber",
            )
            return
        self._click(event)

    def _drag(self, event: tk.Event) -> None:
        if self._tool != "draw" or self._drag_start is None or self._rubber_id is None:
            return
        cx, cy = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        x0, y0 = self._drag_start
        self.canvas.coords(self._rubber_id, x0, y0, cx, cy)

    def _release(self, event: tk.Event) -> None:
        if self._tool != "draw" or self._drag_start is None:
            return
        x0, y0 = self._drag_start
        x1, y1 = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        self._clear_rubber()
        if self._image is None or self.on_draw is None:
            return
        box = canvas_to_bbox(
            x0,
            y0,
            x1,
            y1,
            self._origin,
            self._scale,
            self._image.width,
            self._image.height,
        )
        if box is not None:
            self.on_draw(box)

    def _click(self, event: tk.Event) -> None:
        if self.on_box is None or self._image is None:
            return
        x = (self.canvas.canvasx(event.x) - self._origin[0]) / self._scale
        y = (self.canvas.canvasy(event.y) - self._origin[1]) / self._scale
        hits = [b for b in self._boxes if b.x1 <= x <= b.x2 and b.y1 <= y <= b.y2]
        if hits:
            smallest = min(hits, key=lambda b: (b.x2 - b.x1) * (b.y2 - b.y1))
            self.on_box(smallest.key)

    def _bind_wheel(self, on: bool) -> None:
        events = ("<MouseWheel>", "<Shift-MouseWheel>", "<Control-MouseWheel>")
        if sys.platform.startswith("linux"):
            events += ("<Button-4>", "<Button-5>")
        for name in events:
            if on:
                self.canvas.bind_all(name, self._wheel)
            else:
                self.canvas.unbind_all(name)

    def _wheel(self, event: tk.Event) -> None:
        steps = wheel_steps(event)
        state = int(event.state) if isinstance(event.state, int) else 0
        if state & 0x4:  # Ctrl: zoom
            self.zoom_step(-steps)
        elif state & 0x1:  # Shift: sideways
            self.canvas.xview_scroll(steps * 3, "units")
        else:
            self.canvas.yview_scroll(steps * 3, "units")


# ---- a form that scrolls -------------------------------------------------------------------


def wheel_steps(event: tk.Event) -> int:
    """-1 for a wheel turn up, 1 for down (Windows and macOS deltas, Linux buttons 4 and 5)."""
    if getattr(event, "num", 0) in (4, 5):
        return -1 if event.num == 4 else 1
    return -1 if event.delta > 0 else 1


class ScrollFrame(ttk.Frame):
    """A column of widgets that scrolls up and down when the window is too short for it (D41).

    Put the widgets in `inner`. The frame is as wide as its contents; the scrollbar shows only
    while the contents are taller than the space, and the wheel scrolls them anywhere over the
    frame. Over a dropdown the wheel scrolls the form instead of changing the dropdown's value.
    """

    def __init__(self, master: tk.Misc):
        super().__init__(master)
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(
            self, background=theme.BG, highlightthickness=0, borderwidth=0, height=1
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.bar.set)
        self.inner = ttk.Frame(self.canvas)
        self._window = self.canvas.create_window(0, 0, window=self.inner, anchor="nw")
        # contents that shrink to above the scrolled view are unmapped, not resized: <Unmap>
        for name in ("<Configure>", "<Unmap>"):
            self.inner.bind(name, lambda _e: self.refresh(), add="+")
        self.canvas.bind("<Configure>", lambda _e: self.refresh(), add="+")
        for name in self._wheel_events():
            self.winfo_toplevel().bind(name, self._wheel, add="+")

    @property
    def scrolls(self) -> bool:
        """Whether the contents are taller than the space, so the scrollbar is showing."""
        return bool(self.bar.winfo_manager())

    def refresh(self) -> None:
        """Fit the canvas to the contents' width, and show the scrollbar only when needed."""
        width, height = self.inner.winfo_reqwidth(), self.inner.winfo_reqheight()
        self.canvas.configure(width=width, scrollregion=(0, 0, width, height))
        self.canvas.itemconfigure(self._window, width=max(width, self.canvas.winfo_width()))
        space = self.canvas.winfo_height()
        if space > 1 and height > space:
            if not self.scrolls:
                self.bar.grid(row=0, column=1, sticky="ns", padx=(4, 0))
        elif self.scrolls:
            self.bar.grid_remove()
            self.canvas.yview_moveto(0)

    def hold_wheel(self, widget: tk.Widget) -> None:
        """Make the wheel over `widget` scroll the form, not the widget (dropdowns)."""
        for name in self._wheel_events():
            widget.bind(name, self._held_wheel)

    def _wheel_events(self) -> tuple[str, ...]:
        events = ("<MouseWheel>",)
        if sys.platform.startswith("linux"):
            events += ("<Button-4>", "<Button-5>")
        return events

    def _held_wheel(self, event: tk.Event) -> str:
        self._wheel(event)
        return "break"  # the dropdown's own wheel binding never runs

    def _wheel(self, event: tk.Event) -> None:
        if not self.winfo_exists() or not self.scrolls:
            return
        me, widget = str(self), str(event.widget)
        if widget == me or widget.startswith(me + "."):
            self.canvas.yview_scroll(wheel_steps(event) * 3, "units")


# ---- tables --------------------------------------------------------------------------------


def make_table(
    parent: tk.Misc,
    columns: Sequence[tuple[str, str, int, bool]],
    height: int = 8,
    selectmode: str = "browse",
) -> tuple[ttk.Frame, ttk.Treeview]:
    """A Treeview with a scrollbar. columns: (id, heading, width in px at 100% display
    scaling, stretches)."""
    frame = ttk.Frame(parent)
    tree = ttk.Treeview(
        frame,
        columns=[c[0] for c in columns],
        show="headings",
        height=height,
        selectmode=selectmode,  # type: ignore[arg-type]
    )
    for key, heading, width, stretch in columns:
        width = theme.px(width)
        tree.heading(key, text=heading, anchor="w")
        tree.column(key, width=width, minwidth=min(width, 40), stretch=stretch, anchor="w")
    bar = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=bar.set)
    tree.grid(row=0, column=0, sticky="nsew")
    bar.grid(row=0, column=1, sticky="ns")
    frame.rowconfigure(0, weight=1)
    frame.columnconfigure(0, weight=1)
    return frame, tree


def fill_table(tree: ttk.Treeview, rows: Sequence[Sequence[object]], tags=None) -> None:
    """Replace a table's rows. Row ids are the row numbers ("0", "1", ...)."""
    tree.delete(*tree.get_children())
    for index, row in enumerate(rows):
        values = [one_line(v) for v in row]
        tree.insert("", "end", iid=str(index), values=values, tags=tags[index] if tags else ())


def one_line(value: object) -> str:
    return " ".join(str(value).split()) if isinstance(value, str) else str(value)


# ---- form helpers --------------------------------------------------------------------------


def auto_wrap(label: ttk.Label, margin: int = 6) -> ttk.Label:
    """Keep a label's text wrapped to the label's own width. The label must be laid out
    so that it stretches (grid sticky "ew" or pack fill "x")."""
    label.bind(
        "<Configure>", lambda e: label.configure(wraplength=max(e.width - margin, 80)), add="+"
    )
    return label


def path_row(
    parent: tk.Misc,
    variable: tk.StringVar,
    kind: str = "folder",
    title: str = "",
    filetypes: Sequence[tuple[str, str]] | None = None,
    on_pick: Callable[[], None] | None = None,
    button: str = "Browse…",
) -> ttk.Frame:
    """An entry with a Browse button. kind: folder | file | save."""
    frame = ttk.Frame(parent)
    entry = ttk.Entry(frame, textvariable=variable)
    entry.grid(row=0, column=0, sticky="ew")
    frame.columnconfigure(0, weight=1)

    def browse() -> None:
        start = variable.get().strip()
        initial = start if Path(start).is_dir() else str(Path(start).parent) if start else ""
        types = list(filetypes or [("All files", "*.*")])
        if kind == "folder":
            chosen = filedialog.askdirectory(parent=frame, title=title, initialdir=initial or None)
        elif kind == "save":
            chosen = filedialog.asksaveasfilename(
                parent=frame,
                title=title,
                initialdir=initial or None,
                initialfile=Path(start).name if start else "",
                filetypes=types,
            )
        else:
            chosen = filedialog.askopenfilename(
                parent=frame, title=title, initialdir=initial or None, filetypes=types
            )
        if chosen:
            variable.set(chosen)
            if on_pick:
                on_pick()

    ttk.Button(frame, text=button, command=browse).grid(row=0, column=1, padx=(6, 0))
    return frame


def readonly_text(
    parent: tk.Misc, height: int = 8, wrap: str = "word"
) -> tuple[ttk.Frame, tk.Text]:
    """A scrollable text box the user can select and copy from but not edit."""
    frame = ttk.Frame(parent)
    text = tk.Text(
        frame,
        height=height,
        wrap=wrap,  # type: ignore[arg-type]
        background=theme.SURFACE,
        foreground=theme.INK,
        relief="flat",
        highlightthickness=1,
        highlightbackground=theme.LINE,
        highlightcolor=theme.LINE,
        padx=10,
        pady=8,
        spacing1=2,
        font="TkDefaultFont",
        state="disabled",
        cursor="arrow",
    )
    bar = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
    text.configure(yscrollcommand=bar.set)
    text.grid(row=0, column=0, sticky="nsew")
    bar.grid(row=0, column=1, sticky="ns")
    frame.rowconfigure(0, weight=1)
    frame.columnconfigure(0, weight=1)
    return frame, text


def set_text(widget: tk.Text, content: str) -> None:
    widget.configure(state="normal")
    widget.delete("1.0", "end")
    widget.insert("1.0", content)
    widget.configure(state="disabled")


def load_image(path: Path | None) -> Image.Image | None:
    if path is None:
        return None
    try:
        with Image.open(path) as image:
            return image.convert("RGB")
    except (OSError, ValueError):
        return None
