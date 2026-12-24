"""Context test: does series memory keep a run of chapters consistent? (Evaluation, G2)

The same 3 to 5 consecutive chapters run under each condition, in chapter order, through
the chapter queue (`chapter_queue.py`). Each condition is its own series, so their memories
never mix: `<series> [context memory]`, `[context no_memory]`, `[context seeded]`.

- memory: series memory on, starting empty, building up chapter by chapter
- no_memory: every chapter starts with an empty memory (the `no_memory` preset)
- seeded: like memory, but the glossary is seeded from a CSV before chapter 1
  (`--seed glossary.csv`), against run 5's cold start

Runs never pause for review (`human_review: never`), as in the ablation table: the numbers
are the pipeline's alone. A condition that finished is kept, so a stopped test picks up
where it was; `force` starts the conditions again from an empty memory.

Measured per chapter: tickets, terminology tickets, unresolved tickets, QC rounds, LLM
time and prompt tokens (the memory slice is part of the prompt), and term consistency. A
term is a glossary entry of any condition (or the seed). Each line whose source has the
term counts as one use; its wording is whichever known translation of the term the line
contains. Consistency is the share of uses, among those with a known wording, that use
the condition's most common wording for that term across all its chapters. Uses with no
known wording are counted apart, since an unknown wording may be a paraphrase.

Output: `work/<series>/context_test.json` and `.md`. Judge and xCOMET scores come from
`scanlate judge` and `scanlate neural` on each condition's chapters.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .chapter_queue import QueueItem, Runner, run_queue
from .chapters import ChapterSource
from .config import Config, apply_preset
from .memory import SeriesMemory, uses_term
from .workspace import Workspace

CONDITIONS = ("memory", "no_memory", "seeded")


def condition_series(series: str, condition: str) -> str:
    return f"{series} [context {condition}]"


@dataclass
class ChapterNumbers:
    chapter: str
    status: str
    tickets: int | None = None
    terminology: int | None = None
    unresolved: int | None = None
    qc_rounds: int | None = None
    llm_seconds: float | None = None
    prompt_tokens: int | None = None
    consistent: int = 0
    known: int = 0
    uses: int = 0

    @property
    def consistency(self) -> float | None:
        return round(self.consistent / self.known, 3) if self.known else None


@dataclass
class ConditionResult:
    condition: str
    series: str
    chapters: list[ChapterNumbers] = field(default_factory=list)

    def total(self, key: str) -> int:
        return sum(getattr(c, key) or 0 for c in self.chapters)


def condition_config(cfg: Config, condition: str) -> Config:
    run_cfg = (
        apply_preset(cfg, "no_memory") if condition == "no_memory" else cfg.model_copy(deep=True)
    )
    run_cfg.pipeline.human_review = "never"
    run_cfg.sfx.mode = "off"  # SFX subtitles stay out of every evaluation run
    return run_cfg


def run_context_test(
    cfg: Config,
    series: str,
    chapters: list[ChapterSource],
    *,
    seed_csv: str | Path | None = None,
    conditions: list[str] | None = None,
    force: bool = False,
    log: Callable[[str], None] = print,
    runner: Runner | None = None,
) -> list[ConditionResult]:
    """Run every condition, measure it, write context_test.json and .md, return results."""
    chosen = list(conditions or (CONDITIONS if seed_csv else CONDITIONS[:2]))
    unknown = [c for c in chosen if c not in CONDITIONS]
    if unknown:
        raise ValueError(f"Unknown condition(s): {', '.join(unknown)}. Choose from {CONDITIONS}")
    if "seeded" in chosen and not seed_csv:
        raise ValueError("The seeded condition needs a glossary CSV (--seed)")
    if len(chapters) < 2:
        raise ValueError("A context test needs at least two consecutive chapters")
    runs: dict[str, list[QueueItem]] = {}
    for condition in chosen:
        name = condition_series(series, condition)
        ws = Workspace(cfg.work_dir, name, "_")
        if force and ws.series_dir.exists():
            shutil.rmtree(ws.series_dir)
        if condition == "seeded" and not ws.memory_db.exists():
            memory = SeriesMemory(ws.memory_db)
            try:
                result = memory.import_glossary_csv(str(seed_csv))
            finally:
                memory.close()
            log(f"[{condition}] seeded {len(result['locked'])} term(s) from {seed_csv}")
        log(f"[{condition}] {len(chapters)} chapter(s) as series '{name}'")
        runs[condition] = run_queue(
            condition_config(cfg, condition),
            name,
            chapters,
            preset="no_memory" if condition == "no_memory" else "full",
            log=lambda text, c=condition: log(f"[{c}] {text}"),
            runner=runner,
        )
    results = measure(cfg, series, runs, seed_csv)
    write_results(cfg, series, results)
    return results


def _wordings(cfg: Config, series: str, conditions: list[str], seed_csv: str | Path | None):
    """term -> every translation any condition's glossary (or the seed) has for it."""
    known: dict[str, set[str]] = defaultdict(set)
    sources = [
        Workspace(cfg.work_dir, condition_series(series, c), "_").memory_db for c in conditions
    ]
    for path in sources:
        if not path.exists():
            continue
        memory = SeriesMemory(path)
        try:
            for entry in memory.glossary():
                known[entry.term].add(entry.translation)
        finally:
            memory.close()
    if seed_csv:
        seed = SeriesMemory()
        try:
            seed.import_glossary_csv(str(seed_csv))
            for entry in seed.glossary():
                known[entry.term].add(entry.translation)
        finally:
            seed.close()
    return known


def _uses(ws: Workspace, known: dict[str, set[str]]) -> list[tuple[str, str | None]]:
    """(term, wording or None) for each typeset line whose source has the term. Longer
    terms first, so ゴミ場荒らし is not also counted as ゴミ."""
    found: list[tuple[str, str | None]] = []
    terms = sorted(known, key=len, reverse=True)
    for page in ws.pages():
        for block in page.ordered():
            if block.skip or not block.source_text or not block.translation:
                continue
            source = block.source_text
            for term in terms:
                if term not in source:
                    continue
                source = source.replace(term, "□" * len(term))
                wording = next(
                    (
                        w
                        for w in sorted(known[term], key=len, reverse=True)
                        if uses_term(block.translation, w)
                    ),
                    None,
                )
                found.append((term, wording))
    return found


def measure(
    cfg: Config,
    series: str,
    runs: dict[str, list[QueueItem]],
    seed_csv: str | Path | None = None,
) -> list[ConditionResult]:
    known = _wordings(cfg, series, list(runs), seed_csv)
    results = []
    for condition, items in runs.items():
        name = condition_series(series, condition)
        uses_by_chapter = {
            i.source.chapter: _uses(Workspace(cfg.work_dir, name, i.source.chapter), known)
            for i in items
            if i.status in ("closed", "kept")
        }
        majority: dict[str, str] = {}
        counts: dict[str, Counter[str]] = defaultdict(Counter)
        for uses in uses_by_chapter.values():
            for term, wording in uses:
                if wording:
                    counts[term][wording] += 1
        for term, counter in counts.items():
            majority[term] = counter.most_common(1)[0][0]
        result = ConditionResult(condition, name)
        for item in items:
            report = item.report
            numbers = ChapterNumbers(item.source.chapter, item.status)
            if report:
                numbers.tickets = sum((report.get("tickets_by_category") or {}).values())
                numbers.terminology = (report.get("tickets_by_category") or {}).get(
                    "terminology", 0
                )
                numbers.unresolved = report.get("unresolved_tickets")
                numbers.qc_rounds = report.get("qc_rounds")
                numbers.llm_seconds = report.get("llm_seconds")
                numbers.prompt_tokens = report.get("prompt_tokens")
            for term, wording in uses_by_chapter.get(item.source.chapter, []):
                numbers.uses += 1
                if wording:
                    numbers.known += 1
                    numbers.consistent += wording == majority.get(term)
            result.chapters.append(numbers)
        results.append(result)
    return results


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".") if value % 1 else str(int(value))
    return str(value)


def markdown(results: list[ConditionResult]) -> str:
    lines = [
        "| Condition | Chapter | Status | Tickets | Terminology | Unresolved | QC rounds "
        "| Term consistency | Uses (known / all) | Prompt tokens | LLM s |",
        "|" + " --- |" * 11,
    ]
    for result in results:
        for c in result.chapters:
            values = [
                result.condition,
                c.chapter,
                c.status,
                c.tickets,
                c.terminology,
                c.unresolved,
                c.qc_rounds,
                c.consistency,
                f"{c.known} / {c.uses}",
                c.prompt_tokens,
                c.llm_seconds,
            ]
            lines.append("| " + " | ".join(_fmt(v) for v in values) + " |")
    lines += ["", "| Condition | Tickets | Terminology | Term consistency | Prompt tokens |"]
    lines.append("|" + " --- |" * 5)
    for result in results:
        known = result.total("known")
        share = round(result.total("consistent") / known, 3) if known else None
        values = [
            result.condition,
            result.total("tickets"),
            result.total("terminology"),
            share,
            result.total("prompt_tokens"),
        ]
        lines.append("| " + " | ".join(_fmt(v) for v in values) + " |")
    return "\n".join(lines)


def write_results(cfg: Config, series: str, results: list[ConditionResult]) -> Path:
    series_dir = Workspace(cfg.work_dir, series, "_").series_dir
    series_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "series": series,
        "conditions": [
            {
                "condition": r.condition,
                "series": r.series,
                "chapters": [{**c.__dict__, "consistency": c.consistency} for c in r.chapters],
            }
            for r in results
        ],
    }
    (series_dir / "context_test.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    notes = [
        f"# Context test: {series}",
        "",
        "Each condition is its own series, chapters in order, review off. Term consistency:",
        "share of a term's uses (with a known wording) in the condition's most common wording.",
        "",
        markdown(results),
        "",
        "Judge and xCOMET per chapter: `scanlate judge` / `scanlate neural` with the",
        "condition's series name, e.g. " + (f'`--series "{results[0].series}"`' if results else ""),
    ]
    path = series_dir / "context_test.md"
    path.write_text("\n".join(notes) + "\n", encoding="utf-8")
    return path
