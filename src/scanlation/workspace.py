"""Where a chapter's files live on disk.

work/<series>/memory.sqlite              series memory
work/<series>/checkpoints.sqlite         LangGraph checkpoints (crash resume)
work/<series>/snapshots/after_<ch>.sqlite
work/<series>/<chapter>/raw|mask|clean|typeset/<page>.png
work/<series>/<chapter>/overlay/<page>.png     the page with line ids drawn on it (D10)
work/<series>/<chapter>/scripts/<page>.json
work/<series>/<chapter>/calls.jsonl      one line per LLM call (time and tokens)
work/<series>/<chapter>/history/         call logs of earlier runs of the chapter
"""

from __future__ import annotations

import contextlib
import json
import re
import time
from pathlib import Path

from .schema import PageScript

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def slug(name: str) -> str:
    cleaned = re.sub(r"[^\w\-]+", "_", name.strip(), flags=re.UNICODE).strip("_")
    return cleaned or "untitled"


def natural_key(path: Path) -> list[int | str]:
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", path.name)]


class Workspace:
    def __init__(self, work_dir: str | Path, series: str, chapter: str):
        self.series = series
        self.chapter = chapter
        self.series_dir = Path(work_dir) / slug(series)
        self.root = self.series_dir / slug(chapter)

    # ---- series level
    @property
    def memory_db(self) -> Path:
        return self.series_dir / "memory.sqlite"

    @property
    def checkpoint_db(self) -> Path:
        return self.series_dir / "checkpoints.sqlite"

    @property
    def snapshot_path(self) -> Path:
        return self.series_dir / "snapshots" / f"after_{slug(self.chapter)}.sqlite"

    # ---- chapter level
    @property
    def calls_log(self) -> Path:
        return self.root / "calls.jsonl"

    @property
    def edit_log(self) -> Path:
        """Every change a person made to this chapter's text (edit_log.py)."""
        return self.root / "edit_log.jsonl"

    @property
    def pinned_memory_db(self) -> Path:
        """A copy of a memory snapshot this chapter is pinned to (see `--memory-db`)."""
        return self.root / "memory_pinned.sqlite"

    @property
    def report_path(self) -> Path:
        return self.root / "chapter_report.json"

    @property
    def run_settings_path(self) -> Path:
        return self.root / "run_settings.json"

    def save_run_settings(self, **settings: str | None) -> None:
        """How this chapter was started (preset, mode, translator, review), so a resume after
        a restart uses the same choices (D12). Values that are None are left as they were."""
        data = self.load_run_settings()
        data.update({k: v for k, v in settings.items() if v is not None})
        with contextlib.suppress(OSError):
            self.root.mkdir(parents=True, exist_ok=True)
            self.run_settings_path.write_text(json.dumps(data), encoding="utf-8")

    def forget_run_settings(self, *keys: str) -> None:
        """Remove these settings (an earlier run's run options, see run_options.py)."""
        data = self.load_run_settings()
        if not any(k in data for k in keys):
            return
        for key in keys:
            data.pop(key, None)
        with contextlib.suppress(OSError):
            self.run_settings_path.write_text(json.dumps(data), encoding="utf-8")

    def load_run_settings(self) -> dict[str, str]:
        try:
            data = json.loads(self.run_settings_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def ensure(self) -> None:
        for sub in ("raw", "mask", "clean", "typeset", "scripts"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    def image_path(self, kind: str, page_id: str) -> Path:
        return self.root / kind / f"{page_id}.png"

    def rel(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def script_path(self, page_id: str) -> Path:
        return self.root / "scripts" / f"{page_id}.json"

    def load(self, page_id: str) -> PageScript:
        return PageScript.load(self.script_path(page_id))

    def save(self, page: PageScript) -> None:
        page.save(self.script_path(page.page_id))

    def page_ids(self) -> list[str]:
        scripts = self.root / "scripts"
        if not scripts.exists():
            return []
        return sorted(p.stem for p in scripts.glob("*.json"))

    def pages(self) -> list[PageScript]:
        return [self.load(pid) for pid in self.page_ids()]

    def reset_pages(self, keep: Path | None = None) -> list[str]:
        """Clear what an earlier run of this chapter left, before a run from scratch (D6):
        page scripts, page images, the chapter report, and the call log and edit log (moved
        to `history/`, so the new report counts only the new run's calls, and the
        post-editing measure only edits of the new run's text). Run settings, a pinned
        memory copy and evaluation files stay. `keep`: a folder never emptied (the
        input folder, if it lies inside this chapter). Returns the page ids removed."""
        removed = self.page_ids()
        keep_dir = keep.resolve() if keep is not None else None
        for sub in ("scripts", "raw", "mask", "clean", "typeset", "overlay"):
            folder = self.root / sub
            if not folder.is_dir() or (keep_dir is not None and folder.resolve() == keep_dir):
                continue
            for item in folder.iterdir():
                if item.is_file():
                    item.unlink()
        if self.report_path.exists():
            self.report_path.unlink()
        for log in (self.calls_log, self.edit_log):
            if log.exists() and log.stat().st_size:
                self._to_history(log)
        return removed

    def _to_history(self, log: Path) -> None:
        history = self.root / "history"
        history.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(log.stat().st_mtime))
        dest = history / f"{log.stem}_{stamp}{log.suffix}"
        n = 1
        while dest.exists():
            n += 1
            dest = history / f"{log.stem}_{stamp}_{n}{log.suffix}"
        log.replace(dest)
