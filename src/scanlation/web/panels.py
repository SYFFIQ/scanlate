"""The smaller tabs of the Gradio app as plain functions: Series memory (with the
glossary CSV buttons), Evaluation, the blind A/B summary and Setup."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any

from ..config import Config
from ..doctor import run_checks
from ..eval import ab_summary, score_files
from ..gui import services
from ..memory import SeriesMemory
from ..mode_hint import advice, suggest_for_input
from ..modes import ModeProfile
from ..workspace import Workspace, slug

GLOSSARY_HEADERS = ["Term", "Translation", "Type", "Status", "Seen", "Note"]
CHARACTER_HEADERS = ["Name", "Source name", "Speech style", "Notes"]
SUMMARY_HEADERS = ["Chapter", "Summary"]
STAT_HEADERS = ["Measure", "Value"]
BREAKDOWN_HEADERS = ["Grouped by", "Value", "Tickets"]
CHECK_HEADERS = ["Section", "Result", "Check"]
CONFIG_HEADERS = ["Setting", "Value"]

# report key -> caption, as on the desktop app's Evaluation tab
STATS = (
    ("pages", "Pages"),
    ("blocks", "Lines"),
    ("qc_rounds", "QC fix rounds"),
    ("unresolved_tickets", "Unresolved tickets"),
    ("overflow_rate", "Overflow rate"),
    ("leftover_text_rate", "Leftover-text rate"),
    ("llm_calls", "LLM calls"),
    ("llm_seconds", "LLM time"),
    ("prompt_tokens", "Prompt tokens"),
    ("completion_tokens", "Completion tokens"),
)


# ---- Series memory ---------------------------------------------------------------------


def memory_tables(
    cfg: Config, series: str
) -> tuple[str, list[list[str]], list[list[str]], list[list[str]]]:
    """(headline, glossary rows, character rows, summary rows)."""
    memory = services.load_memory(cfg, series)
    if not memory.exists:
        return (
            ("No series memory yet: run a chapter first." if series.strip() else "Pick a series."),
            [],
            [],
            [],
        )
    glossary = [
        [e.term, e.translation, e.type, e.status, str(e.seen_count), e.note]
        for e in memory.glossary
    ]
    characters = [[c.name, c.source_name, c.speech_style, c.notes] for c in memory.characters]
    summaries = [[chapter, text] for chapter, text in reversed(memory.summaries)]
    hits, total = memory.consistency
    headline = (
        f"{len(glossary)} term(s), {len(characters)} character(s), "
        f"{memory.approved_lines} approved line(s)."
    )
    if total:
        headline += f" Name consistency: {hits}/{total} ({hits / total:.0%})."
    return headline, glossary, characters, summaries


def lock(cfg: Config, series: str, term: str, translation: str) -> str:
    try:
        return services.lock_term(cfg, series, term, translation)
    except ValueError as exc:
        return str(exc)


def export_glossary(cfg: Config, series: str, folder: str | None = None) -> tuple[str, str | None]:
    """Write the glossary CSV for download. Returns (message, path or None)."""
    db = services.memory_db(cfg, series)
    if not series.strip() or not db.exists():
        return "This series has no memory yet.", None
    out = Path(folder or tempfile.mkdtemp(prefix="glossary_")) / f"{slug(series)}_glossary.csv"
    memory = SeriesMemory(db)
    try:
        count = memory.export_glossary_csv(out)
    finally:
        memory.close()
    return f"Exported {count} term(s).", str(out)


def import_glossary(cfg: Config, series: str, csv_path: str | None) -> str:
    """Seed or update the glossary from a CSV (term, translation; type, note and status
    optional). A series with no memory yet gets one, so names can be set before chapter 1."""
    if not series.strip():
        return "Pick a series first."
    if not csv_path:
        return "Choose a CSV file first."
    db = services.memory_db(cfg, series)
    db.parent.mkdir(parents=True, exist_ok=True)
    memory = SeriesMemory(db)
    try:
        memory.ensure_series(series, cfg.pipeline.source_lang, cfg.pipeline.target_lang, cfg.mode)
        outcome = memory.import_glossary_csv(csv_path)
    finally:
        memory.close()
    parts = [f"{len(v)} {k}" for k, v in outcome.items() if v and k != "problems"]
    text = "Imported: " + (", ".join(parts) or "nothing") + "."
    if outcome.get("problems"):
        text += " Problems: " + "; ".join(outcome["problems"])
    return text


# ---- Evaluation -------------------------------------------------------------------------


def _format(key: str, value: Any) -> str:
    if value is None:
        return "–"
    if key.endswith("_rate"):
        return f"{float(value):.1%}"
    if key == "llm_seconds":
        return services.format_duration(float(value))
    return str(value)


def report_tables(view: services.ChapterView) -> tuple[str, list[list[str]], list[list[str]], str]:
    """(headline, stat rows, ticket breakdown rows, notes on terms)."""
    report = view.report
    if not report:
        text = (
            "No report yet. It is written when the chapter closes."
            if view.series
            else "Pick a chapter."
        )
        return text, [], [], ""
    stats = [[caption, _format(key, report.get(key))] for key, caption in STATS]
    post = report.get("post_editing") or {}
    if post:
        stats.append(["Lines a person touched", str(post.get("lines_touched", 0))])
        stats.append(["Character edit rate", _format("edit_rate", post.get("char_edit_rate"))])
    rows = []
    for group, key in (
        ("Category", "tickets_by_category"),
        ("Found by", "tickets_by_source"),
        ("QC round", "tickets_by_round"),
    ):
        for name, count in (report.get(key) or {}).items():
            rows.append([group, str(name).replace("_", " "), str(count)])
    notes = []
    if report.get("newly_locked_terms"):
        notes.append("Terms locked at chapter close: " + "; ".join(report["newly_locked_terms"]))
    if report.get("lock_candidates"):
        notes.append(
            "Ready to lock by hand (Series memory tab): " + "; ".join(report["lock_candidates"])
        )
    headline = f"{view.series}, chapter {view.chapter}, closed {report.get('finished_at', '')}."
    return headline, stats, rows, "\n\n".join(notes)


def export_lines(view: services.ChapterView, folder: str | None = None) -> tuple[str, str | None]:
    if not view.pages:
        return "Pick a chapter that has run.", None
    out = (
        Path(folder or tempfile.mkdtemp(prefix="lines_"))
        / f"{slug(view.series)}_{slug(view.chapter)}.jsonl"
    )
    count = services.export_chapter(view.ws, out)
    return f"Exported {count} line(s).", str(out)


def score(hyp: str | None, ref: str | None) -> str:
    if not hyp or not ref:
        return "Choose both files first."
    try:
        value, segments = score_files(hyp, ref)
    except (OSError, ValueError) as exc:
        return f"Could not score: {exc}"
    return f"chrF++ {value:.2f} over {segments} segments"


def ab_text(votes_csv: str) -> str:
    try:
        summary = ab_summary(votes_csv.strip())
    except (OSError, KeyError, ValueError) as exc:
        return f"Could not read the votes: {exc}"
    if not summary["votes"]:
        return "The file has no votes yet."
    wins = summary["win_rate"]
    alpha = summary["krippendorff_alpha"]
    return "\n\n".join(
        [
            f"{summary['votes']} vote(s) on {summary['items']} page(s) by "
            f"{len(summary['raters'])} rater(s): {', '.join(summary['raters'])}",
            "  ·  ".join(
                f"{label} {wins.get(key, 0):.0%}"
                for key, label in (("A", "System A"), ("B", "System B"), ("tie", "No difference"))
            ),
            "Krippendorff's alpha: "
            + (
                "needs at least two raters on the same pages"
                if math.isnan(alpha)
                else f"{alpha:.3f}"
            ),
        ]
    )


# ---- Run tab helpers ---------------------------------------------------------------------


def mode_choices(profiles: list[ModeProfile]) -> list[tuple[str, str]]:
    """(label, name) for the mode radio; planned modes say so."""
    choices: list[tuple[str, str]] = []
    for p in profiles:
        label = p.display() if hasattr(p, "display") else (p.label or p.name)
        if not p.ready:
            label = f"{label} (planned)"
        choices.append((label, p.name))
    return choices


def lang_pair_state(
    cfg: Config,
    profiles: list[ModeProfile],
    mode: str,
    series: str = "",
    current: str = "",
) -> tuple[list[str], str, bool, bool]:
    """Return ``(choices, value, visible, interactive)`` for the Run tab language-pair selector.

    Hidden for single-direction modes (Manga, Manhwa); shown for multi-direction modes
    (Comic `en <-> ms`, General image) and locked when an existing series already has a
    stored language pair in its memory database.
    """
    profile = next((p for p in profiles if p.name == mode), None)
    if profile is None or len(profile.allowed_pairs()) <= 1:
        return [], "", False, True
    pairs = [f"{p.source} -> {p.target}" for p in profile.allowed_pairs()]
    stored: tuple[str, str] | None = None
    if series.strip():
        db = Workspace(cfg.work_dir, series.strip(), "_").memory_db
        if db.exists():
            memory = SeriesMemory(db)
            try:
                stored = memory.series_languages()
            finally:
                memory.close()
    if stored is not None:
        locked = f"{stored[0]} -> {stored[1]}"
        if locked in pairs:
            return pairs, locked, True, False
    value = current if current in pairs else pairs[0]
    return pairs, value, True, True


def parse_lang_pair(value: str | None) -> tuple[str | None, str | None]:
    raw = (value or "").strip()
    if "->" not in raw:
        return None, None
    src, tgt = [part.strip() for part in raw.split("->", 1)]
    return src or None, tgt or None


def mode_suggestion(source: str, mode: str, profiles: list[ModeProfile]) -> str:
    """Advice from the page shapes of a folder or CBZ, before the run."""
    path = source.strip().strip('"')
    if not path or not Path(path).exists():
        return ""
    try:
        hint = suggest_for_input(path)
    except (OSError, ValueError):
        return ""
    ready = {p.name: p.ready for p in profiles}
    return advice(hint, mode, ready=ready.get(hint.mode, False) if hint else True)


# ---- Setup -------------------------------------------------------------------------------


def config_table(cfg: Config, config_path: str, fake: bool) -> list[list[str]]:
    return [list(row) for row in services.config_rows(cfg, config_path, fake)]


def check_rows(cfg: Config) -> tuple[str, list[list[str]]]:
    checks = run_checks(cfg)
    mark = {"ok": "ok", "fail": "FAIL", "note": "note"}
    rows = [[c.section, mark[c.level], c.text] for c in checks]
    failed = sum(1 for c in checks if c.level == "fail")
    return (f"{failed} problem(s) found." if failed else "Everything checked is ready."), rows
