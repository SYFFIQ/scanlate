"""Colours, fonts and ttk styles for the desktop app. One place to change the look."""

from __future__ import annotations

import sys
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

BG = "#F4F2EE"  # window background (warm paper)
SURFACE = "#FFFFFF"  # tables, editors, cards
SUNKEN = "#E9E6E0"  # image backdrop, pressed buttons
LINE = "#D5D1C8"  # borders
INK = "#20242A"  # main text
MUTED = "#69707A"  # secondary text
ACCENT = "#3451B2"  # primary actions, selection, the running stage
ACCENT_DARK = "#27408F"
ACCENT_SOFT = "#E3E8F8"
OK = "#2F7D50"
WARN = "#A86A12"
DANGER = "#B93A2E"
CANVAS_BG = "#3A3D42"  # behind page images, so white pages stand out

FONT_FAMILIES = ("Segoe UI", "SF Pro Text", "Helvetica Neue", "Noto Sans", "DejaVu Sans")

# Display scaling (1.0 at 96 dpi, 1.5 on a Windows display set to 150%). Fonts scale on
# their own; sizes given in pixels go through px() so tables and icons keep up with them.
SCALE = 1.0


def px(pixels: float) -> int:
    return round(pixels * SCALE)


def enable_high_dpi() -> None:
    """Sharp text on scaled Windows displays. Must run before the Tk window is created."""
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass


def apply(root: tk.Tk) -> dict[str, tkfont.Font]:
    """Configure the named fonts and ttk styles. Returns the extra fonts the app uses."""
    global SCALE
    SCALE = max(root.winfo_fpixels("1i") / 96.0, 0.75)
    available = set(tkfont.families(root))
    family = next((f for f in FONT_FAMILIES if f in available), None)
    base = tkfont.nametofont("TkDefaultFont")
    size = 10
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
        named = tkfont.nametofont(name)
        named.configure(size=size, weight="normal")
        if family:
            named.configure(family=family)
    family = base.actual("family")
    fonts = {
        "base": base,
        "bold": tkfont.Font(root, family=family, size=size, weight="bold"),
        "small": tkfont.Font(root, family=family, size=size - 1),
        "title": tkfont.Font(root, family=family, size=size + 4, weight="bold"),
        "heading": tkfont.Font(root, family=family, size=size + 1, weight="bold"),
        "heading_plain": tkfont.Font(root, family=family, size=size + 1),
        "source": tkfont.Font(root, family=family, size=size + 3),
        "stat": tkfont.Font(root, family=family, size=size + 6, weight="bold"),
    }

    root.configure(background=BG)
    root.option_add("*TCombobox*Listbox.background", SURFACE)
    root.option_add("*TCombobox*Listbox.foreground", INK)
    root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
    root.option_add("*TCombobox*Listbox.selectForeground", "#FFFFFF")

    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=BG, foreground=INK, bordercolor=LINE, focuscolor=ACCENT)
    style.configure("TFrame", background=BG)
    style.configure("Card.TFrame", background=SURFACE, bordercolor=LINE, relief="solid")
    style.configure("TLabel", background=BG, foreground=INK)
    style.configure("Muted.TLabel", foreground=MUTED)
    style.configure("Small.TLabel", foreground=MUTED, font=fonts["small"])
    style.configure("Title.TLabel", font=fonts["title"])
    style.configure("Heading.TLabel", font=fonts["heading"])
    style.configure("Bold.TLabel", font=fonts["bold"])
    style.configure("Error.TLabel", foreground=DANGER)
    style.configure("Ok.TLabel", foreground=OK)
    style.configure("Warn.TLabel", foreground=WARN)
    style.configure("Card.TLabel", background=SURFACE)
    style.configure("CardMuted.TLabel", background=SURFACE, foreground=MUTED)
    style.configure("CardSmall.TLabel", background=SURFACE, foreground=MUTED, font=fonts["small"])
    style.configure("CardBold.TLabel", background=SURFACE, font=fonts["bold"])
    style.configure("CardStat.TLabel", background=SURFACE, font=fonts["stat"])
    style.configure("Source.TLabel", background=SURFACE, font=fonts["source"])

    style.configure(
        "TButton",
        background=SURFACE,
        foreground=INK,
        bordercolor=LINE,
        lightcolor=SURFACE,
        darkcolor=SURFACE,
        padding=(px(12), px(5)),
        relief="flat",
        borderwidth=1,
        width=-7,  # minimum width in characters; clam's default of 11 wastes toolbar space
    )
    style.map(
        "TButton",
        background=[("disabled", BG), ("pressed", SUNKEN), ("active", "#F9F8F6")],
        foreground=[("disabled", "#A4A8AE")],
        bordercolor=[("focus", ACCENT), ("active", "#B9B4A9")],
    )
    style.configure(
        "Accent.TButton",
        background=ACCENT,
        foreground="#FFFFFF",
        bordercolor=ACCENT,
        lightcolor=ACCENT,
        darkcolor=ACCENT,
        font=fonts["bold"],
        padding=(px(14), px(6)),
    )
    style.map(
        "Accent.TButton",
        background=[("disabled", "#B8BFD6"), ("pressed", ACCENT_DARK), ("active", ACCENT_DARK)],
        foreground=[("disabled", "#F1F2F6")],
        bordercolor=[("disabled", "#B8BFD6"), ("focus", ACCENT_DARK)],
        lightcolor=[("disabled", "#B8BFD6"), ("active", ACCENT_DARK)],
        darkcolor=[("disabled", "#B8BFD6"), ("active", ACCENT_DARK)],
    )
    # Toolbar toggles (view switch above the page image)
    style.configure(
        "Toolbutton",
        background=BG,
        foreground=INK,
        padding=(10, 4),
        relief="flat",
        borderwidth=1,
        bordercolor=BG,
    )
    style.map(
        "Toolbutton",
        background=[("selected", ACCENT_SOFT), ("active", SUNKEN)],
        foreground=[("selected", ACCENT_DARK)],
        bordercolor=[("selected", ACCENT)],
    )

    for widget in ("TEntry", "TCombobox", "TSpinbox"):
        style.configure(
            widget,
            fieldbackground=SURFACE,
            foreground=INK,
            bordercolor=LINE,
            lightcolor=SURFACE,
            darkcolor=SURFACE,
            padding=4,
            insertcolor=INK,
            arrowcolor=MUTED,
        )
        style.map(
            widget,
            bordercolor=[("focus", ACCENT)],
            lightcolor=[("focus", ACCENT)],
            fieldbackground=[("disabled", BG), ("readonly", SURFACE)],
            foreground=[("disabled", "#A4A8AE")],
            selectbackground=[("readonly", SURFACE)],
            selectforeground=[("readonly", INK)],
        )
    style.configure(
        "TCheckbutton",
        background=BG,
        foreground=INK,
        indicatorbackground=SURFACE,
        indicatorforeground="#FFFFFF",
        upperbordercolor=LINE,
        lowerbordercolor=LINE,
        indicatormargin=(2, 2, 6, 2),
    )
    style.map(
        "TCheckbutton",
        indicatorbackground=[("selected", ACCENT)],
        upperbordercolor=[("selected", ACCENT)],
        lowerbordercolor=[("selected", ACCENT)],
        background=[("active", BG)],
        foreground=[("disabled", "#A4A8AE")],
    )
    style.configure("TLabelframe", background=BG, bordercolor=LINE, relief="solid", padding=10)
    style.configure("TLabelframe.Label", background=BG, foreground=MUTED, font=fonts["bold"])
    style.configure("TSeparator", background=LINE)
    style.configure("TPanedwindow", background=BG)
    style.configure("Sash", sashthickness=7, gripcount=0, background=BG)

    style.configure("TNotebook", background=BG, bordercolor=LINE, tabmargins=(8, 6, 8, 0))
    style.configure(
        "TNotebook.Tab",
        background=BG,
        foreground=MUTED,
        padding=(px(16), px(7)),
        bordercolor=LINE,
        lightcolor=BG,
        font=fonts["bold"],
    )
    style.map(
        "TNotebook.Tab",
        background=[("selected", SURFACE), ("active", "#ECE9E3")],
        foreground=[("selected", INK)],
        lightcolor=[("selected", SURFACE)],
    )

    row = fonts["base"].metrics("linespace") + px(9)
    style.configure(
        "Treeview",
        background=SURFACE,
        fieldbackground=SURFACE,
        foreground=INK,
        bordercolor=LINE,
        lightcolor=LINE,
        darkcolor=LINE,
        rowheight=row,
        relief="flat",
    )
    style.map(
        "Treeview",
        background=[("selected", ACCENT)],
        foreground=[("selected", "#FFFFFF")],
    )
    style.configure(
        "Treeview.Heading",
        background=BG,
        foreground=MUTED,
        font=fonts["small"],
        relief="flat",
        padding=(6, 4),
        bordercolor=LINE,
    )
    style.map("Treeview.Heading", background=[("active", SUNKEN)])
    style.configure(
        "TProgressbar",
        background=ACCENT,
        troughcolor=SUNKEN,
        bordercolor=SUNKEN,
        lightcolor=ACCENT,
        darkcolor=ACCENT,
        thickness=6,
    )
    for orient in ("Vertical", "Horizontal"):
        style.configure(
            f"{orient}.TScrollbar",
            background="#C9C5BC",
            troughcolor=BG,
            bordercolor=BG,
            lightcolor="#C9C5BC",
            darkcolor="#C9C5BC",
            arrowcolor=MUTED,
            relief="flat",
        )
    return fonts
