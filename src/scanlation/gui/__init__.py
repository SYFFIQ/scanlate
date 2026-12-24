"""Desktop app (Tkinter) for the scanlation pipeline. Start it with `scanlate gui`.

Tkinter ships with Python on Windows and macOS, so the app needs no extra packages
beyond the pipeline's own. The Gradio app in `scanlation.ui` stays as the browser option.
"""

from __future__ import annotations


def launch(config_path: str | None = None) -> None:
    """Open the main window and run until it is closed."""
    try:
        import tkinter  # noqa: F401
    except ImportError as exc:  # a Linux Python without the tk package
        raise SystemExit(
            f"The desktop app needs Tkinter, which this Python does not have ({exc}). "
            "On Debian/Ubuntu: sudo apt install python3-tk. On Windows it comes with the "
            "python.org and conda installers."
        ) from exc
    from .app import launch as _launch

    _launch(config_path)
