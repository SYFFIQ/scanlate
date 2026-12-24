"""Edit log (phase 6): every change a person makes to a chapter's text, with the old text,
the new text and the time, one JSONL file per chapter (`<chapter>/edit_log.jsonl`).

Two kinds of event, one per line:

    {"event": "edit", "time": "2026-12-04 10:15:03", "ts": 1796379303.2, "page_id": "p001",
     "block_id": "b02", "field": "translation", "old": "...", "new": "...", "where": "pause"}
    {"event": "approve", "time": ..., "ts": ..., "paused_at": 1796378100.0, "edits": 3}

`field` is translation or source_text (a corrected OCR read), or one of the light
editor's changes (the Gradio app): box (a box drawn round a missed bubble, or deleted),
kind (the line's kind) and lettering (a person's font size or line breaks). The
post-editing measure counts only translation and source_text. `where` is pause (edits sent
with the answer to the review pause), after (edits to a chapter outside a run, before or
after it closed), review (a source correction in the app) or editor (the light editor's
changes, written by web/editor.py). An approve event closes a
review pause; `paused_at` is when the run paused, so the time a chapter waited for its
reviewer can be measured.

The log is written where the edits are applied (graph.py), so the app, `scanlate resume
--edits` and the Gradio app log the same way; gui/services.py gives the app's
view of it. It feeds the post-editing measure (eval/postedit.py). The edits themselves
still reach series memory as before (D5). A rerun from scratch moves the log to
`history/`, since its edits were made to the old run's text.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Literal

from .workspace import Workspace

Field = Literal["translation", "source_text", "box", "kind", "lettering"]
Where = Literal["pause", "after", "review", "editor"]


@dataclass(frozen=True)
class Change:
    page_id: str
    block_id: str
    old: str
    new: str
    field: Field = "translation"


def _stamp(now: float | None) -> dict[str, Any]:
    ts = time.time() if now is None else now
    return {"time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts)), "ts": round(ts, 3)}


def _append(ws: Workspace, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    ws.edit_log.parent.mkdir(parents=True, exist_ok=True)
    with ws.edit_log.open("a", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def log_changes(
    ws: Workspace, changes: list[Change], where: Where, *, now: float | None = None
) -> int:
    """Append the changes that really change something. Returns how many were logged."""
    stamp = _stamp(now)
    records = [
        {
            "event": "edit",
            **stamp,
            "page_id": c.page_id,
            "block_id": c.block_id,
            "field": c.field,
            "old": c.old,
            "new": c.new,
            "where": where,
        }
        for c in changes
        if c.old != c.new
    ]
    _append(ws, records)
    return len(records)


def log_approval(
    ws: Workspace, paused_at: float | None, edits: int, *, now: float | None = None
) -> None:
    """A review pause answered: approved, with `edits` lines changed."""
    paused = round(paused_at, 3) if paused_at else None
    _append(ws, [{"event": "approve", **_stamp(now), "paused_at": paused, "edits": edits}])


def read_log(ws: Workspace) -> list[dict[str, Any]]:
    """The chapter's events in order. A line that does not parse is skipped."""
    if not ws.edit_log.exists():
        return []
    events = []
    for line in ws.edit_log.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def line_history(ws: Workspace, page_id: str, block_id: str) -> list[dict[str, Any]]:
    """Every logged change to one line, oldest first."""
    return [
        e
        for e in read_log(ws)
        if e.get("event") == "edit" and (e.get("page_id"), e.get("block_id")) == (page_id, block_id)
    ]
