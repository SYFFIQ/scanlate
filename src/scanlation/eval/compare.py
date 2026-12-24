"""Compare two runs of one chapter: `scanlate compare OLD NEW`.

Made for the Test 3 rerun (CHECKLIST.md, phase 4): the first run of Gachiakuta ch. 1 is kept
in `work/Gachia_test3/1`, the rerun with the fixes goes to `work/Gachia/1`, and this tells
what changed without reading 20 page scripts by hand:

- the run: pages, typeset lines, lines left in the art, LLM calls and time;
- QC: tickets per round, by category, source and severity, and what is still open;
- reading: panels per page and the OCR flags (D1, D3, D23);
- every typeset line whose translation changed, matched across the runs by its box (block
  ids move when blocks are merged or dropped), with the open tickets on it;
- `--watch p005,p012/b03`: the lines to look at whatever happened (the meaning errors from
  the manual check), printed in full from both runs.

Works on paused runs too: everything is read from the page scripts and the call log, not
from chapter_report.json (Test 3 never wrote one).
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..schema import BBox, PageScript, TextBlock


@dataclass
class RunView:
    root: Path
    pages: dict[str, PageScript] = field(default_factory=dict)
    calls: list[dict[str, Any]] = field(default_factory=list)
    report: dict[str, Any] | None = None

    @classmethod
    def load(cls, root: str | Path) -> RunView:
        root = Path(root)
        scripts = root / "scripts"
        if not scripts.is_dir():
            raise FileNotFoundError(f"No page scripts in {root} (expected {scripts})")
        view = cls(root)
        for path in sorted(scripts.glob("*.json")):
            view.pages[path.stem] = PageScript.load(path)
        calls = root / "calls.jsonl"
        if calls.exists():
            view.calls = [
                json.loads(line)
                for line in calls.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        report = root / "chapter_report.json"
        if report.exists():
            view.report = json.loads(report.read_text(encoding="utf-8"))
        return view

    def blocks(self) -> list[TextBlock]:
        return [b for p in self.pages.values() for b in p.blocks]

    def summary(self) -> dict[str, Any]:
        blocks = self.blocks()
        tickets = [t for p in self.pages.values() for t in p.tickets]
        typeset = [b for b in blocks if not b.skip]
        open_tickets = [t for t in tickets if t.status in ("open", "escalated")]
        return {
            "pages": len(self.pages),
            "typeset_lines": len(typeset),
            "left_in_art": len(blocks) - len(typeset),
            "merged_blocks": sum(1 for b in blocks if len(b.regions) > 1),
            "single_panel_pages": sum(1 for p in self.pages.values() if len(p.panels) <= 1),
            "unread_bubbles": sum(1 for b in typeset if not b.source_text.strip()),
            "ocr_flagged": sum(1 for b in typeset if b.read_flags),
            "overflows": sum(1 for b in typeset if b.render and b.render.overflow),
            "qc_rounds": max((t.round for t in tickets), default=0),
            "tickets": len(tickets),
            "tickets_by_round": dict(sorted(Counter(t.round for t in tickets).items())),
            "tickets_by_category": dict(Counter(t.category for t in tickets).most_common()),
            "tickets_by_source": dict(Counter(t.source for t in tickets).most_common()),
            "tickets_by_severity": dict(Counter(t.severity for t in tickets).most_common()),
            "open_tickets": len(open_tickets),
            "closed": self.report is not None,
            "llm_calls": len(self.calls),
            "llm_seconds": round(sum(c.get("latency_s", 0) for c in self.calls), 1),
        }


def block_box(block: TextBlock) -> BBox:
    return block.bubble or block.bbox


def match_blocks(
    old: PageScript, new: PageScript
) -> list[tuple[TextBlock | None, TextBlock | None]]:
    """Pairs of (old block, new block) on one page, matched by the overlap of their bubbles
    (or text boxes). Unmatched blocks are paired with None. In the new page's order."""
    pairs: list[tuple[TextBlock | None, TextBlock | None]] = []
    used: set[str] = set()
    for nb in new.ordered():
        box = block_box(nb)
        best, score = None, 0.0
        for ob in old.blocks:
            if ob.id in used:
                continue
            other = block_box(ob)
            share = box.intersection(other) / max(1, min(box.area, other.area))
            if share > score:
                best, score = ob, share
        if best is not None and score >= 0.3:
            used.add(best.id)
            pairs.append((best, nb))
        else:
            pairs.append((None, nb))
    pairs.extend((ob, None) for ob in old.ordered() if ob.id not in used)
    return pairs


def _open(page: PageScript, block: TextBlock | None) -> list[str]:
    if block is None:
        return []
    return [
        f"[{t.severity}] {t.category}: {t.message}"
        for t in page.tickets
        if t.block_id == block.id and t.status in ("open", "escalated")
    ]


def _line(block: TextBlock | None) -> str:
    if block is None:
        return "(no block)"
    if block.skip:
        return f"(left in the art: {block.note or block.kind})"
    return block.translation or "(no translation)"


def _wanted(watch: list[str], page_id: str, blocks: list[TextBlock | None]) -> bool:
    for item in watch:
        page, _, block = item.partition("/")
        if page != page_id:
            continue
        if not block or any(b is not None and b.id == block for b in blocks):
            return True
    return False


def compare_runs(old_dir: str | Path, new_dir: str | Path, watch: list[str] | None = None) -> dict:
    old, new = RunView.load(old_dir), RunView.load(new_dir)
    watch = watch or []
    changed: list[dict[str, Any]] = []
    watched: list[dict[str, Any]] = []
    for page_id in sorted(set(old.pages) | set(new.pages)):
        op, np_ = old.pages.get(page_id), new.pages.get(page_id)
        if op is None or np_ is None:
            continue
        for ob, nb in match_blocks(op, np_):
            row = {
                "page": page_id,
                "old_id": ob.id if ob else None,
                "new_id": nb.id if nb else None,
                "source": (nb or ob).source_text if (nb or ob) else "",  # type: ignore[union-attr]
                "old": _line(ob),
                "new": _line(nb),
                "old_open": _open(op, ob),
                "new_open": _open(np_, nb),
            }
            if row["old"] != row["new"]:
                changed.append(row)
            if _wanted(watch, page_id, [ob, nb]):
                watched.append(row)
    return {
        "old": str(old.root),
        "new": str(new.root),
        "summary": {"old": old.summary(), "new": new.summary()},
        "changed": changed,
        "watched": watched,
    }


def _fmt(value: Any) -> str:
    if isinstance(value, dict):
        return ", ".join(f"{k} {v}" for k, v in value.items()) or "-"
    return str(value)


def to_markdown(result: dict) -> str:
    old, new = result["summary"]["old"], result["summary"]["new"]
    out = [
        "# Run comparison",
        "",
        f"- old: `{result['old']}`",
        f"- new: `{result['new']}`",
        "",
        "| | old | new |",
        "| --- | --- | --- |",
    ]
    for key in old:
        out.append(f"| {key.replace('_', ' ')} | {_fmt(old[key])} | {_fmt(new[key])} |")

    def rows(items: list[dict], title: str) -> None:
        out.extend(["", f"## {title} ({len(items)})", ""])
        for r in items:
            ids = f"{r['old_id'] or '-'} -> {r['new_id'] or '-'}"
            out.append(f"### {r['page']} {ids}: {r['source']}")
            out.append(f"- old: {r['old']}")
            out.extend(f"  - open: {t}" for t in r["old_open"])
            out.append(f"- new: {r['new']}")
            out.extend(f"  - open: {t}" for t in r["new_open"])

    if result["watched"]:
        rows(result["watched"], "Watched lines")
    rows(result["changed"], "Lines that changed")
    return "\n".join(out) + "\n"
