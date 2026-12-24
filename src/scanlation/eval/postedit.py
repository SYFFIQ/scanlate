"""Post-editing measure (evaluation): how much a person had to change a chapter, from its
edit log (edit_log.py). Written into the chapter report as `post_editing`, when the chapter
closes and again after each later edit.

- `lines_touched` / `touched_share`: lines a person edited at least once, of all typeset
  lines. `lines_changed`: of those, the ones whose final text differs from the machine's
  (an edit can be undone).
- `char_edit_distance`: Levenshtein distance, in characters, from each line's machine text
  (the `old` of its first logged edit) to its final text, summed. `char_edit_rate`: that sum
  over the characters of every line's final text, a character-level HTER (0: nothing
  changed).
- `source_corrections`: OCR reads a person corrected.
- Minutes, two bounds. `review_wait_minutes`: from each review pause to its approval, idle
  time included (an upper bound). `active_minutes`: the gaps between consecutive edits, each
  counted up to 5 minutes (a lower bound; edits sent together, as the Tkinter Review tab
  and `scanlate resume --edits` send them, count as one moment).
"""

from __future__ import annotations

import json
from typing import Any

from ..edit_log import read_log
from ..workspace import Workspace

IDLE_CAP_S = 300.0  # a longer gap between two edits counts as this much work


def levenshtein(a: str, b: str) -> int:
    """Character edit distance (insert, delete, substitute)."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def post_editing(ws: Workspace) -> dict[str, Any]:
    """The measure for one chapter, from its page scripts and edit log."""
    finals: dict[tuple[str, str], str] = {}
    for page_id in ws.page_ids():
        for block in ws.load(page_id).blocks:
            if not block.skip:
                finals[(page_id, block.id)] = block.translation
    events = read_log(ws)
    edits = [e for e in events if e.get("event") == "edit"]
    machine: dict[tuple[str, str], str] = {}
    for e in edits:
        key = (str(e.get("page_id")), str(e.get("block_id")))
        if e.get("field", "translation") == "translation" and key in finals:
            machine.setdefault(key, str(e.get("old", "")))
    distance = {key: levenshtein(old, finals[key]) for key, old in machine.items()}
    total_chars = sum(len(text) for text in finals.values())
    times = sorted(float(e.get("ts", 0)) for e in edits)
    active = sum(min(b - a, IDLE_CAP_S) for a, b in zip(times, times[1:], strict=False))
    waits = [
        float(e["ts"]) - float(e["paused_at"])
        for e in events
        if e.get("event") == "approve" and e.get("paused_at") and e.get("ts")
    ]
    lines = len(finals)
    return {
        "lines": lines,
        "lines_touched": len(machine),
        "touched_share": round(len(machine) / lines, 4) if lines else 0.0,
        "lines_changed": sum(1 for d in distance.values() if d),
        "char_edit_distance": sum(distance.values()),
        "char_edit_rate": round(sum(distance.values()) / total_chars, 4) if total_chars else 0.0,
        "source_corrections": sum(1 for e in edits if e.get("field") == "source_text"),
        "review_pauses": len(waits),
        "review_wait_minutes": round(sum(waits) / 60, 1),
        "active_minutes": round(active / 60, 1),
    }


def refresh_report(ws: Workspace) -> dict[str, Any] | None:
    """Write the measure into the chapter report, if the chapter has closed."""
    if not ws.report_path.exists():
        return None
    try:
        report = json.loads(ws.report_path.read_text(encoding="utf-8"))
    except ValueError:
        return None
    report["post_editing"] = post_editing(ws)
    ws.report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf-8")
    return report["post_editing"]
