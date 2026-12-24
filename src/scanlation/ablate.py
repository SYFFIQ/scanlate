"""Ablation runner: one chapter under every preset, all from the same memory state.

Each preset runs as its own chapter (`<chapter>-<preset>`, for example `4-no_qc`) pinned to
one memory snapshot, so every run sees exactly what the full system saw and none of them
changes the live series memory. Runs never pause for review (`human_review: never`):
tickets that QC could not fix are released as escalated and counted in the table.

A finished run is kept: running the command again only does the presets that have no
chapter report yet (`--force` redoes them), so a crash or a long night on the GPU can be
picked up where it stopped.

`b0` (manga-image-translator, see `b0.py`) can be added as one more row with
`--presets full,b0,...`. It is not in the default set because it needs its own install;
its row fills only the judge columns (its wall time is in its own chapter_report.json).
`bmt` (TranslateGemma 12B, one line at a time, see `bmt.py`) is added the same way, once its
model is set up as the `bmt` role.

Output: `work/<series>/ablation_<chapter>.json` and `.md`, one row per preset with the
chapter-report numbers and, with `--judge`, the judge's scores and pairwise wins against
the full system, and with `--neural`, reference-free xCOMET and MetricX-24 means.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .b0 import run_b0
from .config import PRESETS, Config, apply_preset
from .graph import run_chapter
from .memory import SeriesMemory
from .workspace import Workspace, slug

ORDER = (
    "full",
    "b0",
    "b1",
    "bmt",
    "no_memory",
    "no_image",
    "no_proofreader",
    "no_qc",
    "same_family_qc",
)
# b0 needs manga-image-translator installed, bmt the TranslateGemma model (bmt.py)
DEFAULT = tuple(p for p in ORDER if p not in ("b0", "bmt"))
EXTERNAL = {"b0"}  # rows that are not pipeline presets
COLUMNS = (
    ("preset", "Preset"),
    ("qc_rounds", "QC rounds"),
    ("tickets", "Tickets"),
    ("unresolved_tickets", "Unresolved"),
    ("overflow_rate", "Overflow"),
    ("leftover_text_rate", "Leftover text"),
    ("llm_calls", "LLM calls"),
    ("llm_seconds", "LLM s"),
    ("tokens", "Tokens"),
    ("adequacy", "Adequacy"),
    ("fluency", "Fluency"),
    ("vs_full", "Wins / ties / losses vs full"),
    ("xcomet", "xCOMET (QE)"),
    ("metricx", "MetricX (QE, lower better)"),
)


@dataclass
class Row:
    preset: str
    chapter: str
    status: str  # "ran" | "kept" | "failed"
    report: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    judge: dict[str, Any] = field(default_factory=dict)
    neural: dict[str, Any] = field(default_factory=dict)

    def cells(self) -> dict[str, Any]:
        r = self.report
        cells: dict[str, Any] = {
            "preset": self.preset,
            "qc_rounds": r.get("qc_rounds"),
            "tickets": sum((r.get("tickets_by_category") or {}).values()) if r else None,
            "unresolved_tickets": r.get("unresolved_tickets"),
            "overflow_rate": r.get("overflow_rate"),
            "leftover_text_rate": r.get("leftover_text_rate"),
            "llm_calls": r.get("llm_calls"),
            "llm_seconds": r.get("llm_seconds"),
            "tokens": (r.get("prompt_tokens", 0) + r.get("completion_tokens", 0)) if r else None,
            "adequacy": self.judge.get("adequacy"),
            "fluency": self.judge.get("fluency"),
            "vs_full": self.judge.get("vs_full"),
            "xcomet": self.neural.get("xcomet"),
            "metricx": self.neural.get("metricx"),
        }
        return cells


def ordered_presets(names: list[str] | None) -> list[str]:
    """The presets to run, in table order; the full system first so others compare to it."""
    chosen = list(names or DEFAULT)
    unknown = [p for p in chosen if p not in PRESETS and p not in EXTERNAL]
    if unknown:
        known = ", ".join([*PRESETS, *sorted(EXTERNAL)])
        raise ValueError(f"Unknown preset(s): {', '.join(unknown)}. Choose from {known}")
    return sorted(dict.fromkeys(chosen), key=lambda p: ORDER.index(p) if p in ORDER else len(ORDER))


def prepare_snapshot(cfg: Config, series: str, chapter: str, snapshot: str | None) -> Path:
    """The memory state every run is pinned to. Without one given, the live series memory
    is copied now to snapshots/before_<chapter>.sqlite (an empty one for a new series)."""
    if snapshot:
        path = Path(snapshot)
        if not path.exists():
            raise FileNotFoundError(f"Snapshot not found: {path}")
        return path
    ws = Workspace(cfg.work_dir, series, chapter)
    dest = ws.series_dir / "snapshots" / f"before_{slug(chapter)}.sqlite"
    if dest.exists():
        return dest  # made by an earlier, interrupted ablation: keep the same state
    if ws.memory_db.exists():
        live = SeriesMemory(ws.memory_db)
        try:
            live.snapshot(dest)
        finally:
            live.close()
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        empty = SeriesMemory(dest)
        empty.ensure_series(series, cfg.pipeline.source_lang, cfg.pipeline.target_lang)
        empty.close()
    return dest


def _forget_run(cfg: Config, series: str, run_chapter_name: str) -> None:
    """Delete a run's files and checkpoints so it starts again from raw prep."""
    ws = Workspace(cfg.work_dir, series, run_chapter_name)
    if ws.root.exists():
        shutil.rmtree(ws.root)
    if ws.checkpoint_db.exists():
        thread = f"{slug(series)}/{slug(run_chapter_name)}"
        with sqlite3.connect(ws.checkpoint_db) as conn:
            tables = {
                r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            for table in ("checkpoints", "writes"):
                if table in tables:
                    conn.execute(f"DELETE FROM {table} WHERE thread_id = ?", (thread,))


def run_ablation(
    cfg: Config,
    series: str,
    chapter: str,
    input_dir: str,
    *,
    presets: list[str] | None = None,
    snapshot: str | None = None,
    judge: bool = False,
    neural: bool = False,
    force: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    names = ordered_presets(presets)
    pinned = prepare_snapshot(cfg, series, chapter, snapshot)
    log(f"Memory pinned to {pinned}")
    rows: list[Row] = []
    for preset in names:
        name = f"{chapter}-{preset}"
        ws = Workspace(cfg.work_dir, series, name)
        if ws.report_path.exists() and not force:
            log(f"{preset}: kept the finished run in {ws.root}")
            rows.append(Row(preset, name, "kept", json.loads(ws.report_path.read_text("utf-8"))))
            continue
        _forget_run(cfg, series, name)
        log(f"{preset}: running chapter '{name}'")
        try:
            if preset == "b0":
                report = run_b0(cfg, series, name, input_dir, force=True, log=log)
                rows.append(Row(preset, name, "ran", report))
                continue
            run_cfg = apply_preset(cfg, preset)
            run_cfg.pipeline.human_review = "never"
            run_cfg.sfx.mode = "off"  # SFX subtitles stay out of every evaluation run
            result = run_chapter(run_cfg, series, name, input_dir, memory_db=str(pinned))
            rows.append(Row(preset, name, "ran", result.report or {}))
        except Exception as exc:  # keep going: one broken preset should not lose the night
            log(f"{preset}: FAILED ({type(exc).__name__}: {exc})")
            rows.append(Row(preset, name, "failed", error=f"{type(exc).__name__}: {exc}"))
    if judge:
        _judge_rows(cfg, series, rows, log)
    else:
        _saved_judgements(cfg, series, rows)
    if neural:
        _neural_rows(cfg, series, chapter, rows, log)
    else:
        _saved_neural(cfg, series, rows)
    return write_summary(cfg, series, chapter, str(pinned), rows)


def _saved_judgements(cfg: Config, series: str, rows: list[Row]) -> None:
    """Judge scores from an earlier `--judge` run, read back for runs that were kept."""
    full = next((r for r in rows if r.preset == "full"), None)
    for row in rows:
        if row.status != "kept":
            continue
        root = Workspace(cfg.work_dir, series, row.chapter).root
        scores = root / "judge.json"
        if scores.exists():
            data = json.loads(scores.read_text("utf-8"))
            row.judge = {"adequacy": data.get("adequacy"), "fluency": data.get("fluency")}
        pair = root / f"judge_vs_{slug(full.chapter)}.json" if full and row is not full else None
        if pair is not None and pair.exists():
            wins = json.loads(pair.read_text("utf-8"))["wins"]
            row.judge["vs_full"] = f"{wins['a']} / {wins['tie']} / {wins['b']}"


def _saved_neural(cfg: Config, series: str, rows: list[Row]) -> None:
    from .eval.neural import saved_scores

    for row in rows:
        if row.status != "failed":
            row.neural = saved_scores(Workspace(cfg.work_dir, series, row.chapter))


def _neural_rows(
    cfg: Config, series: str, chapter: str, rows: list[Row], log: Callable[[str], None]
) -> None:
    """Reference-free xCOMET and MetricX on every finished run, each model loaded once."""
    from .eval.neural import NeuralError, score_runs

    done = [r for r in rows if r.status != "failed"]
    workspaces = [Workspace(cfg.work_dir, series, r.chapter) for r in done]
    work_dir = Workspace(cfg.work_dir, series, chapter).series_dir / f"neural_{slug(chapter)}"
    try:
        reports = score_runs(cfg, workspaces, work_dir=work_dir, log=log)
    except NeuralError as exc:  # the runs are done: report the metric problem, keep the table
        log(f"neural metrics: FAILED ({exc})")
        _saved_neural(cfg, series, rows)
        return
    for row in done:
        report = reports.get(row.chapter, {})
        row.neural = {k: report.get(k) for k in ("xcomet", "metricx")}


def _judge_rows(cfg: Config, series: str, rows: list[Row], log: Callable[[str], None]) -> None:
    from .eval.judge import build_judge_router, compare_chapters, judge_chapter, judge_warnings

    for warning in judge_warnings(cfg):
        log(f"Warning: {warning}")
    done = [r for r in rows if r.status != "failed"]
    full = next((r for r in done if r.preset == "full"), None)
    for row in done:
        ws = Workspace(cfg.work_dir, series, row.chapter)
        router = build_judge_router(cfg, ws)
        try:
            log(f"{row.preset}: judging")
            scores = judge_chapter(router, ws)
            row.judge = {"adequacy": scores["adequacy"], "fluency": scores["fluency"]}
            if full is not None and row is not full:
                full_ws = Workspace(cfg.work_dir, series, full.chapter)
                pair = compare_chapters(router, ws, full_ws)  # a = this preset, b = full
                wins = pair["wins"]
                row.judge["vs_full"] = f"{wins['a']} / {wins['tie']} / {wins['b']}"
        finally:
            router.unload_all()


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".") if value % 1 else str(int(value))
    return str(value)


def markdown_table(rows: list[Row]) -> str:
    show = [key for key, _ in COLUMNS if any(r.cells().get(key) is not None for r in rows)]
    show = show or ["preset"]
    titles = dict(COLUMNS)
    lines = [
        "| " + " | ".join(titles[k] for k in show) + " |",
        "|" + "|".join(" --- " for _ in show) + "|",
    ]
    for row in rows:
        cells = row.cells()
        values = [_fmt(cells.get(k)) for k in show]
        if row.status == "failed":
            values = [row.preset] + ["failed" if i == 0 else "-" for i in range(len(show) - 1)]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_summary(
    cfg: Config, series: str, chapter: str, snapshot: str, rows: list[Row]
) -> dict[str, Any]:
    series_dir = Workspace(cfg.work_dir, series, chapter).series_dir
    summary = {
        "series": series,
        "chapter": chapter,
        "snapshot": snapshot,
        "runs": [
            {
                "preset": r.preset,
                "chapter": r.chapter,
                "status": r.status,
                "error": r.error,
                **{k: v for k, v in r.cells().items() if k != "preset"},
            }
            for r in rows
        ],
    }
    base = series_dir / f"ablation_{slug(chapter)}"
    base.with_suffix(".json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), "utf-8")
    failed = [r for r in rows if r.status == "failed"]
    notes = "".join(f"\n- {r.preset} failed: {r.error}" for r in failed)
    text = (
        f"# Ablation: {series}, chapter {chapter}\n\n"
        f"Every run pinned to `{snapshot}`; review off, so unfixed tickets are released as "
        f"escalated (Unresolved).\n\n{markdown_table(rows)}\n{notes}\n"
    )
    base.with_suffix(".md").write_text(text, "utf-8")
    summary["markdown"] = text
    summary["paths"] = [str(base.with_suffix(".json")), str(base.with_suffix(".md"))]
    return summary
