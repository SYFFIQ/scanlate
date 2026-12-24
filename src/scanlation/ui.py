"""The Gradio app (phase 6): library, runs, review with a light editor, reader, series
memory, evaluation, blind A/B votes and setup. Start it with `scanlate ui` (this computer)
or `scanlate ui --lan` (the local network, behind a login).

The logic lives in `web/` as plain functions tested without a browser; `build_app` only
wires it to Gradio components. The older handlers below (run_handler, review_handler,
glossary_handler, ab_*) are kept: the blind A/B tab and the desktop app use them.
"""

from __future__ import annotations

import csv
import random
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from .config import PRESETS, Config, apply_preset, fake_config, load_config
from .deps import build_deps
from .graph import apply_edits, pending_review, resume_chapter, run_chapter
from .memory import SeriesMemory
from .workspace import IMAGE_EXTS, Workspace, natural_key, slug

SCRIPT_HEADERS = ["page", "block", "source", "translation", "fits"]
TICKET_HEADERS = ["page", "block", "round", "severity", "category", "status", "message"]
GLOSSARY_HEADERS = ["status", "seen", "term", "translation", "type"]


def get_config(config_path: str | None, fake: bool, preset: str | None = None) -> Config:
    if fake:
        cfg = fake_config()
        if config_path and Path(config_path).exists():
            cfg.work_dir = load_config(config_path).work_dir
    else:
        cfg = load_config(config_path or None)
    return apply_preset(cfg, preset) if preset and preset != "full" else cfg


def chapter_view(
    cfg: Config, series: str, chapter: str
) -> tuple[list[str], list[list], list[list]]:
    """(typeset image paths, script rows, ticket rows) for a chapter."""
    ws = Workspace(cfg.work_dir, series, chapter)
    images: list[str] = []
    script: list[list] = []
    tickets: list[list] = []
    for page in ws.pages():
        shown = page.images.get("typeset") or page.images.get("clean") or page.images.get("raw")
        if shown:
            images.append(str(ws.root / shown))
        for block in page.ordered():
            fits = "" if block.render is None else ("NO" if block.render.overflow else "yes")
            script.append([page.page_id, block.id, block.source_text, block.translation, fits])
        for t in page.tickets:
            tickets.append(
                [t.page_id, t.block_id or "", t.round, t.severity, t.category, t.status, t.message]
            )
    return images, script, tickets


def run_handler(
    config_path: str,
    series: str,
    chapter: str,
    files: list[str] | None,
    folder: str,
    preset: str,
    fake: bool,
) -> tuple[str, list[str], list[list], list[list]]:
    series, chapter = series.strip(), chapter.strip()
    if not series or not chapter:
        return "Enter a series name and a chapter.", [], [], []
    try:
        cfg = get_config(config_path, fake, preset)
        input_dir = folder.strip()
        if files:
            upload_dir = Path(cfg.work_dir) / "_uploads" / slug(series) / slug(chapter)
            if upload_dir.exists():
                shutil.rmtree(upload_dir)
            upload_dir.mkdir(parents=True)
            for item in sorted((Path(f) for f in files), key=natural_key):
                shutil.copy(item, upload_dir / item.name)
            input_dir = str(upload_dir)
        if not input_dir:
            return "Upload page images or give a folder path.", [], [], []
        started = time.perf_counter()
        result = run_chapter(cfg, series, chapter, input_dir)
        elapsed = time.perf_counter() - started
    except Exception as exc:  # shown to the user instead of a stack trace in the browser
        return f"Run failed: {type(exc).__name__}: {exc}", [], [], []
    images, script, tickets = chapter_view(cfg, series, chapter)
    if result.waiting:
        count = len((result.interrupt or {}).get("tickets", []))
        status = (
            f"Paused for human review after {elapsed:.0f} s: {count} open ticket(s). "
            "Edit the translations in the Review tab, then press Approve."
        )
    else:
        report = result.report or {}
        status = (
            f"Done in {elapsed:.0f} s. {report.get('pages')} pages, {report.get('blocks')} lines, "
            f"{report.get('qc_rounds')} QC fix round(s), "
            f"{report.get('unresolved_tickets')} unresolved ticket(s)."
        )
    return status, images, script, tickets


def review_handler(
    config_path: str, series: str, chapter: str, fake: bool, rows: list[list] | None
) -> tuple[str, list[str], list[list], list[list]]:
    """Apply edited translations, then approve the paused run (or just re-typeset)."""
    series, chapter = series.strip(), chapter.strip()
    try:
        cfg = get_config(config_path, fake)
        ws = Workspace(cfg.work_dir, series, chapter)
        current = {(p.page_id, b.id): b.translation for p in ws.pages() for b in p.blocks}
        if not current:
            return "Nothing to review: run the chapter first.", [], [], []
        edits: dict[str, dict[str, str]] = {}
        for row in rows or []:
            page_id, block_id, text = str(row[0]), str(row[1]), str(row[3])
            if (page_id, block_id) in current and current[(page_id, block_id)] != text:
                edits.setdefault(page_id, {})[block_id] = text
        deps = build_deps(cfg, series, chapter)
        try:
            if pending_review(deps):
                decision: dict[str, Any] = {
                    "action": "edit" if edits else "approve",
                    "edits": edits,
                }
                resume_chapter(cfg, series, chapter, decision, deps=deps)
                status = f"Approved with {sum(map(len, edits.values()))} edit(s). Chapter closed."
            else:
                touched = apply_edits(deps, edits)
                status = f"Re-typeset {len(touched)} page(s)." if touched else "No changes."
        finally:
            deps.close()
    except Exception as exc:
        return f"Review failed: {type(exc).__name__}: {exc}", [], [], []
    images, script, tickets = chapter_view(cfg, series, chapter)
    return status, images, script, tickets


def glossary_handler(config_path: str, series: str, fake: bool, lock: str = "") -> tuple[str, list]:
    cfg = get_config(config_path, fake)
    db = Workspace(cfg.work_dir, series.strip(), "_").memory_db
    if not db.exists():
        return "No memory database for this series yet.", []
    memory = SeriesMemory(db)
    try:
        message = ""
        if lock.strip():
            term, sep, translation = lock.partition("=")
            if not sep or not term.strip() or not translation.strip():
                message = "Use TERM=TRANSLATION."
            else:
                stale = memory.change_locked_term(term.strip(), translation.strip())
                message = f"Locked {term.strip()} => {translation.strip()}."
                if stale:
                    where = ", ".join(f"ch {c} {p}/{b}" for c, p, b in stale)
                    message += f" Lines still using the old form: {where}"
        rows = [[e.status, e.seen_count, e.term, e.translation, e.type] for e in memory.glossary()]
        hits, total = memory.name_consistency()
        if total:
            message += f" Name consistency: {hits}/{total} ({hits / total:.0%})."
        return message.strip() or f"{len(rows)} term(s).", rows
    finally:
        memory.close()


# ---- blind A/B study ---------------------------------------------------------------------


def ab_start(dir_a: str, dir_b: str, rater: str, votes_csv: str) -> dict[str, Any]:
    """Pair images with the same file name from two systems and shuffle sides per item."""
    a, b = Path(dir_a.strip()), Path(dir_b.strip())
    if not rater.strip():
        raise ValueError("Enter a rater name.")
    if not a.is_dir() or not b.is_dir():
        raise ValueError("Both folders must exist.")
    names = sorted(
        (p.name for p in a.iterdir() if p.suffix.lower() in IMAGE_EXTS and (b / p.name).exists()),
        key=lambda n: natural_key(Path(n)),
    )
    if not names:
        raise ValueError("No image file names in common between the two folders.")
    rng = random.Random(f"{rater}:{len(names)}")
    order = names[:]
    rng.shuffle(order)
    items = [
        {"item": n, "a": str(a / n), "b": str(b / n), "a_left": rng.random() < 0.5} for n in order
    ]
    return {"items": items, "index": 0, "rater": rater.strip(), "csv": votes_csv.strip()}


def ab_current(state: dict[str, Any]) -> tuple[str | None, str | None, str]:
    items, index = state.get("items", []), state.get("index", 0)
    if index >= len(items):
        return None, None, f"Finished: {len(items)} of {len(items)} rated. Thank you."
    item = items[index]
    left, right = (item["a"], item["b"]) if item["a_left"] else (item["b"], item["a"])
    return left, right, f"Page {index + 1} of {len(items)}"


def ab_vote(state: dict[str, Any], choice: str) -> dict[str, Any]:
    """choice: left | right | tie. The CSV records which system won, not which side."""
    items, index = state.get("items", []), state.get("index", 0)
    if index >= len(items):
        return state
    item = items[index]
    a_won = (choice == "left") == item["a_left"]
    winner = "tie" if choice == "tie" else ("A" if a_won else "B")
    path = Path(state["csv"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with _VOTES_LOCK:  # raters vote from their own devices at the same time
        new = not path.exists()
        with path.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            if new:
                writer.writerow(["item", "rater", "winner", "a_was_left", "timestamp"])
            writer.writerow(
                [item["item"], state["rater"], winner, item["a_left"], int(time.time())]
            )
    return {**state, "index": index + 1}


_VOTES_LOCK = threading.Lock()


# ---- layout ------------------------------------------------------------------------------
# The phase 6 app. The logic lives in web/ as plain functions; what follows only wires it
# to Gradio components. One JobManager per server owns the runs, so a run goes on when the
# tab closes and every device sees the same job.

TAB_IDS = ("library", "run", "review", "reader", "memory", "evaluation", "ab", "setup")


def build_app(
    config_path: str | None = None,
    *,
    manager: Any = None,
    settings: Any = None,
    lan: bool = False,
):
    import gradio as gr

    from .gui import services
    from .schema import BBox
    from .web import editor, library, panels, reader, review, runs
    from .web.jobs import JobManager, queue_rows, view_job

    settings = settings or runs.AppSettings(config_path or services.default_config_path(), False)
    manager = manager or JobManager()

    def cfg() -> Config:
        return settings.config()

    def series_choices() -> list[str]:
        try:
            return services.series_names(cfg().work_dir)
        except Exception:  # noqa: BLE001 - a broken config is shown on the Setup tab
            return []

    def chapter_choices(series: str) -> list[str]:
        try:
            return services.chapter_names(cfg().work_dir, series or "")
        except Exception:  # noqa: BLE001
            return []

    def load_view(series: str, chapter: str) -> services.ChapterView | None:
        series, chapter = (series or "").strip(), (chapter or "").strip()
        if not series or not chapter:
            return None
        busy = manager.busy_with(series, chapter) is not None
        return services.load_chapter(
            runs.chapter_config(settings, series, chapter), series, chapter, check_pending=not busy
        )

    def target_can_continue(name: str, number: str) -> bool:
        target_s, target_c = (name or "").strip(), (number or "").strip()
        if not target_s or not target_c or target_c == "(from folder)":
            return False
        if manager.busy_with(target_s, target_c) is not None:
            return False
        try:
            work_dir = cfg().work_dir
            ws = Workspace(work_dir, target_s, target_c)
            ckpt = ws.checkpoint_db
            wal = Path(f"{ckpt}-wal")
            mtime = ckpt.stat().st_mtime_ns if ckpt.exists() else None
            wal_mtime = wal.stat().st_mtime_ns if wal.exists() else None
            key = (
                target_s,
                target_c,
                str(work_dir),
                settings.config_path,
                settings.fake,
                mtime,
                wal_mtime,
            )
            cached = continue_cache["entry"]
            if cached is not None and cached[0] == key:
                return cached[1]
            value = (
                False if mtime is None else runs.can_continue_target(settings, target_s, target_c)
            )
            continue_cache["entry"] = (key, value)
            return value
        except Exception:  # noqa: BLE001
            return False

    continue_cache: dict[str, tuple[Any, bool] | None] = {"entry": None}

    def on_select(fn: Any) -> Any:
        """Gradio finds the event argument by its type, and this module's annotations are
        strings (gradio is imported here, not at the top), so set it as a real type."""
        fn.__annotations__["evt"] = gr.SelectData
        return fn

    def problem(exc: Exception) -> str:
        return f"⚠️ {exc}" if isinstance(exc, ValueError) else f"⚠️ {type(exc).__name__}: {exc}"

    with gr.Blocks(title="Scanlation pipeline") as app:
        with gr.Row(equal_height=True):
            gr.Markdown("## Scanlation pipeline")
            series = gr.Dropdown(
                series_choices(),
                value=None,
                label="Series",
                allow_custom_value=True,
                scale=3,
            )
            chapter = gr.Dropdown([], label="Chapter", allow_custom_value=True, scale=1)
            open_btn = gr.Button("Open", scale=0, min_width=80)
        job_line = gr.Markdown(elem_id="job-line")
        timer = gr.Timer(1.0)

        with gr.Tabs(selected="library") as tabs:
            # ---- Library
            with gr.Tab("Library", id="library"):
                with gr.Row():
                    lib_refresh = gr.Button("Refresh", scale=0)
                    lib_read = gr.Button("Read", scale=0)
                    lib_review = gr.Button("Review", scale=0)
                    lib_continue = gr.Button("Continue", scale=0)
                    lib_export = gr.Button("Export CBZ", scale=0)
                    lib_draft = gr.Button("Export a draft", scale=0)
                    lib_export_folder = gr.Button("Export image folder", scale=0)
                lib_message = gr.Markdown()
                lib_gallery = gr.Gallery(
                    label="Chapters",
                    columns=8,
                    height=300,
                    allow_preview=False,
                    fit_columns=False,
                    object_fit="contain",
                )
                lib_table = gr.Dataframe(
                    headers=library.LIBRARY_HEADERS, interactive=False, wrap=True
                )
                lib_cards = gr.State([])

            # ---- Run
            with gr.Tab("Run", id="run"):
                with gr.Row():
                    with gr.Column(scale=2):
                        profiles = services.mode_profiles(settings.config_path)
                        with gr.Row():
                            run_series = gr.Textbox(
                                value="",
                                label="Target series (type a new name or pick existing)",
                                placeholder="e.g. My Manga",
                                scale=3,
                            )
                            run_chapter = gr.Textbox(value="1", label="Target chapter", scale=1)
                        with gr.Row():
                            run_existing = gr.Dropdown(
                                choices=[""] + series_choices(),
                                value="",
                                label="Or pick an existing series",
                                scale=3,
                            )
                            run_new_btn = gr.Button("+ New series", scale=0)
                        run_mode = gr.Radio(
                            panels.mode_choices(profiles), value="manga", label="Mode"
                        )
                        run_lang_pair = gr.Dropdown(
                            choices=[],
                            value=None,
                            label="Language pair",
                            visible=False,
                        )
                        mode_advice = gr.Markdown()
                        run_translator = gr.Dropdown(
                            [(label, name) for name, label in services.translator_options(cfg())],
                            value="",
                            label="Translator (speed on the 3080)",
                        )
                        qc_note = gr.Markdown(services.qc_line(cfg()))
                        with gr.Row():
                            run_preset = gr.Dropdown(sorted(PRESETS), value="full", label="Preset")
                            run_review = gr.Dropdown(
                                list(services.REVIEW_MODES),
                                value=next(iter(services.REVIEW_MODES)),
                                label="Human review",
                            )
                        preset_help = gr.Markdown(services.PRESET_HELP["full"])
                        run_pin = gr.Dropdown(
                            [("Live series memory", "")],
                            value="",
                            label="Series memory (pin to a snapshot)",
                        )
                        run_source = gr.Textbox(
                            label="Raw input path (series folder, chapter folder, or .cbz)",
                            placeholder=(
                                r"C:\raws\Series  or  C:\raws\Series\Chapter 12  "
                                r"or  ...\Series c012.cbz"
                            ),
                        )
                        run_uploads = gr.File(
                            label="...or upload page images or one CBZ",
                            file_count="multiple",
                            file_types=["image", ".cbz", ".zip"],
                            type="filepath",
                        )
                        run_plan_summary = gr.Markdown()
                        run_plan_table = gr.Dataframe(
                            headers=["Chapter", "Source", "Pages", "Status"],
                            interactive=False,
                            wrap=True,
                            visible=False,
                        )
                        queue_pause = gr.Checkbox(
                            False,
                            label="Stop the queue when a chapter pauses for review",
                            visible=False,
                        )
                        run_rerun = gr.Checkbox(
                            False, label="Run it again (replaces earlier results)"
                        )
                        run_sfx = gr.Checkbox(
                            False,
                            label="SFX subtitles: a small English word beside each sound effect",
                        )
                        with gr.Row():
                            run_btn = gr.Button("Run chapter", variant="primary")
                            continue_btn = gr.Button("Continue", interactive=False)
                            stop_btn = gr.Button("Stop after this stage", interactive=False)
                            demo_btn = gr.Button("Run the demo")
                        run_message = gr.Markdown()
                    with gr.Column(scale=3):
                        run_headline = gr.Markdown("No job yet.")
                        run_stages = gr.Dataframe(
                            headers=["", "Stage", "Progress", "Time"],
                            interactive=False,
                            wrap=True,
                        )
                        run_log = gr.Textbox(
                            label="Activity and LLM calls", lines=16, max_lines=16, autoscroll=True
                        )
                        run_queue = gr.Dataframe(
                            headers=["#", "Job", "Chapter", "State", "Time"],
                            interactive=False,
                            label="Jobs (one uses the GPU at a time)",
                        )
                shown_job = gr.State(None)
                run_seen = gr.State("")
                run_auto_series = gr.State("")
                run_auto_chapter = gr.State("1")

            # ---- Review
            with gr.Tab("Review", id="review", elem_id="review-tab"):
                review_banner = gr.Markdown()
                with gr.Row():
                    with gr.Column(scale=3):
                        with gr.Row():
                            r_view = gr.Radio(list(review.VIEWS), value="Typeset", label="View")
                            r_tool = gr.Radio(
                                ["Pick a line", "Draw a box"], value="Pick a line", label="Click to"
                            )
                        with gr.Row():
                            r_boxes = gr.Checkbox(True, label="Line boxes")
                            r_panels = gr.Checkbox(False, label="Panels")
                            r_new_kind = gr.Dropdown(
                                list(editor.KINDS), value="dialogue", label="Kind of a drawn box"
                            )
                        r_image = gr.Image(
                            type="pil",
                            interactive=False,
                            label="Page",
                            height=760,
                            buttons=["fullscreen"],
                        )
                        with gr.Row():
                            r_prev = gr.Button("◀ Previous page")
                            r_next = gr.Button("Next page ▶")
                        r_page_label = gr.Markdown()
                        r_click_note = gr.Markdown()
                    with gr.Column(scale=2):
                        r_lines = gr.Dataframe(
                            headers=review.LINE_HEADERS, interactive=False, wrap=True, label="Lines"
                        )
                        r_about = gr.Markdown()
                        r_source = gr.Textbox(label="Source text (correct the OCR here)", lines=2)
                        r_translation = gr.Textbox(label="Translation", lines=3)
                        with gr.Row():
                            r_retranslate = gr.Button("Re-translate this line")
                            r_revert = gr.Button("Undo my edit")
                        with gr.Accordion("Light editor", open=False):
                            with gr.Row():
                                r_kind = gr.Dropdown(list(editor.KINDS), label="Kind")
                                r_set_kind = gr.Button("Set kind")
                            with gr.Row():
                                r_size = gr.Number(
                                    label="Font size (px, empty: largest that fits)", precision=0
                                )
                                r_breaks = gr.Textbox(
                                    label="Line breaks (one line per row; empty: wrap as usual)",
                                    lines=3,
                                )
                            r_set_lettering = gr.Button("Set lettering")
                            with gr.Row():
                                r_confirm = gr.Checkbox(False, label="Yes, this box is not text")
                                r_delete = gr.Button("Delete this box", variant="stop")
                            r_editor_note = gr.Markdown()
                        r_history = gr.Dataframe(
                            headers=["Time", "Old", "New"],
                            interactive=False,
                            wrap=True,
                            label="This line's history",
                        )
                        with gr.Row():
                            r_apply = gr.Button("Apply edits", variant="primary", interactive=False)
                            r_discard = gr.Button("Discard edits")
                        r_message = gr.Markdown()
                with gr.Accordion("Risky lines only (J next, K previous)", open=True):
                    with gr.Row():
                        r_risky_prev = gr.Button("◀ Previous risky line", elem_id="risky-prev")
                        r_risky_next = gr.Button("Next risky line ▶", elem_id="risky-next")
                    r_risky_summary = gr.Markdown()
                    r_risky = gr.Dataframe(
                        headers=["Page", "Line", "Why"], interactive=False, wrap=True
                    )
                with gr.Accordion("QC tickets", open=False):
                    r_page_only = gr.Checkbox(False, label="This page only")
                    r_tickets = gr.Dataframe(
                        headers=review.TICKET_HEADERS, interactive=False, wrap=True
                    )
                with gr.Accordion("Edit log", open=False):
                    r_log = gr.Dataframe(headers=review.LOG_HEADERS, interactive=False, wrap=True)
                r_page = gr.State(0)
                r_block = gr.State(None)
                r_edits = gr.State({})
                r_corner = gr.State(None)
                r_stamp = gr.Number(0, visible=False)

            # ---- Reader
            with gr.Tab("Reader", id="reader", elem_id="reader-tab"):
                with gr.Row():
                    rd_layout = gr.Radio(
                        list(reader.LAYOUTS), value=reader.LAYOUTS[0], label="Layout"
                    )
                    rd_position = gr.Markdown()
                    rd_to_review = gr.Button("Open this page in Review", scale=0)
                with gr.Row():
                    rd_left = gr.Button("←", elem_id="reader-left", scale=0, min_width=60)
                    rd_pages = gr.HTML()
                    rd_right = gr.Button("→", elem_id="reader-right", scale=0, min_width=60)
                gr.Markdown(
                    "Arrow keys turn the page (← is the next page in a right-to-left book). "
                    "Hold **R** to see the raw page."
                )
                rd_thumbs = gr.Gallery(
                    label="Pages",
                    columns=12,
                    height=170,
                    allow_preview=False,
                    fit_columns=False,
                    object_fit="contain",
                )
                rd_index = gr.State(0)

            # ---- Series memory
            with gr.Tab("Series memory", id="memory") as mem_tab:
                mem_headline = gr.Markdown()
                mem_glossary = gr.Dataframe(
                    headers=panels.GLOSSARY_HEADERS, interactive=False, wrap=True
                )
                with gr.Row():
                    mem_term = gr.Textbox(label="Term (source)")
                    mem_translation = gr.Textbox(label="Translation")
                    mem_lock = gr.Button("Lock the term", scale=0)
                mem_message = gr.Markdown()
                with gr.Row():
                    mem_export = gr.Button("Export the glossary as CSV", scale=0)
                    mem_file = gr.File(label="Glossary CSV", interactive=False)
                    mem_upload = gr.File(
                        label="Import a glossary CSV", file_types=[".csv"], type="filepath"
                    )
                    mem_import = gr.Button("Import", scale=0)
                mem_characters = gr.Dataframe(
                    headers=panels.CHARACTER_HEADERS, interactive=False, wrap=True
                )
                mem_summaries = gr.Dataframe(
                    headers=panels.SUMMARY_HEADERS, interactive=False, wrap=True
                )

            # ---- Evaluation
            with gr.Tab("Evaluation", id="evaluation") as ev_tab:
                ev_headline = gr.Markdown()
                with gr.Row():
                    ev_stats = gr.Dataframe(headers=panels.STAT_HEADERS, interactive=False)
                    ev_breakdown = gr.Dataframe(headers=panels.BREAKDOWN_HEADERS, interactive=False)
                ev_notes = gr.Markdown()
                with gr.Row():
                    ev_export = gr.Button("Export the lines (JSONL)", scale=0)
                    ev_file = gr.File(label="Lines", interactive=False)
                with gr.Row():
                    ev_hyp = gr.File(label="Translations (one per line)", type="filepath")
                    ev_ref = gr.File(label="References", type="filepath")
                    ev_score = gr.Button("chrF++", scale=0)
                ev_score_text = gr.Markdown()
                with gr.Row():
                    ev_votes = gr.Textbox(
                        str(Path(cfg().work_dir) / "ab_votes.csv"), label="Votes CSV"
                    )
                    ev_summarise = gr.Button("Summarise the A/B votes", scale=0)
                ev_ab_text = gr.Markdown()

            # ---- Blind A/B (raters vote from their own devices: each browser has its state)
            with gr.Tab("Blind A/B", id="ab"):
                gr.Markdown(
                    "Two folders of typeset pages with matching file names (for example the "
                    "full pipeline and the B1 baseline). Sides are shuffled per page."
                )
                with gr.Row():
                    dir_a = gr.Textbox(label="System A folder")
                    dir_b = gr.Textbox(label="System B folder")
                    rater = gr.Textbox(label="Rater name")
                    votes = gr.Textbox(
                        str(Path(cfg().work_dir) / "ab_votes.csv"), label="Votes CSV"
                    )
                start_btn = gr.Button("Start")
                progress = gr.Markdown()
                with gr.Row():
                    left_img = gr.Image(
                        label="Left", type="filepath", height=720, interactive=False
                    )
                    right_img = gr.Image(
                        label="Right", type="filepath", height=720, interactive=False
                    )
                with gr.Row():
                    left_btn = gr.Button("Left is better")
                    tie_btn = gr.Button("No difference")
                    right_btn = gr.Button("Right is better")
                ab_state = gr.State({})

            # ---- Setup
            with gr.Tab("Setup", id="setup"):
                with gr.Row():
                    set_config = gr.Textbox(settings.config_path, label="Config file", scale=3)
                    set_fake = gr.Checkbox(settings.fake, label="Scripted models (no GPU)")
                    set_save = gr.Button("Use these", scale=0)
                set_table = gr.Dataframe(
                    headers=panels.CONFIG_HEADERS, interactive=False, wrap=True
                )
                set_checks_btn = gr.Button("Check the setup")
                set_checks_text = gr.Markdown()
                set_checks = gr.Dataframe(
                    headers=panels.CHECK_HEADERS, interactive=False, wrap=True
                )
                gr.Markdown(access_text(lan))

        # ================= wiring =================

        def pick_series(name: str, current: str):
            choices = chapter_choices(name)
            keep = current if current in choices else (choices[0] if choices else None)
            return gr.update(choices=choices, value=keep)

        series.change(pick_series, [series, chapter], [chapter], show_progress="hidden")

        # ---- Library
        def show_library(name: str, current: str):
            shelves = library.library(cfg(), manager)
            cards = [c for cards in shelves.values() for c in cards]
            names = series_choices()
            return (
                library.covers(shelves),
                library.library_rows(shelves),
                [(c.series, c.chapter) for c in cards if c.cover],
                gr.update(choices=names, value=name),
                # D47: the series set when the app opens never "changes", so its chapters
                # are listed here too
                pick_series(name, current),
                gr.update(choices=[""] + names),
            )

        lib_outputs = [lib_gallery, lib_table, lib_cards, series, chapter, run_existing]
        lib_refresh.click(show_library, [series, chapter], lib_outputs)
        app.load(show_library, [series, chapter], lib_outputs)

        @on_select
        def pick_row(evt: gr.SelectData, rows: Any):
            row = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
            data = rows.values.tolist() if hasattr(rows, "values") else rows
            name, number = data[row][0], data[row][1]
            return gr.update(choices=series_choices(), value=name), gr.update(
                choices=chapter_choices(name), value=number
            )

        lib_table.select(pick_row, [lib_table], [series, chapter])

        @on_select
        def pick_cover(evt: gr.SelectData, cards: list):
            name, number = cards[evt.index]
            return gr.update(value=name), gr.update(choices=chapter_choices(name), value=number)

        lib_gallery.select(pick_cover, [lib_cards], [series, chapter])

        def export(name: str, number: str, draft: bool):
            if not name or not number:
                return "Pick a chapter first."
            config = runs.chapter_config(settings, name, number)
            return library.export_cbz(config, name, number, draft=draft)

        def export_folder(name: str, number: str):
            if not name or not number:
                return "Pick a chapter first."
            config = runs.chapter_config(settings, name, number)
            return library.export_folder_msg(config, name, number)

        def open_continue_from_library(name: str, number: str):
            name, number = (name or "").strip(), (number or "").strip()
            if not name or not number:
                return (
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    "Pick a chapter first.",
                )
            resumable = target_can_continue(name, number)
            msg = (
                f"Ready to continue {name}, chapter {number}. Click Continue."
                if resumable
                else f"{name}, chapter {number} has no stopped run to continue."
            )
            return (
                name,
                gr.update(value=number, interactive=True),
                "",
                "",
                gr.Tabs(selected="run"),
                gr.update(interactive=resumable),
                msg,
                "",
            )

        lib_export.click(lambda s, c: export(s, c, False), [series, chapter], [lib_message])
        lib_draft.click(lambda s, c: export(s, c, True), [series, chapter], [lib_message])
        lib_export_folder.click(export_folder, [series, chapter], [lib_message])
        lib_continue.click(
            open_continue_from_library,
            [series, chapter],
            [
                run_series,
                run_chapter,
                run_auto_series,
                run_auto_chapter,
                tabs,
                continue_btn,
                run_message,
                lib_message,
            ],
        )

        # ---- Run: starting work
        def start(kind: str):
            def handler(
                name,
                number,
                source,
                uploads,
                mode,
                lang_pair,
                translator,
                preset,
                review_mode,
                pin,
                rerun,
                sfx_labels,
                pause,
            ):
                try:
                    if kind == "demo":
                        job = runs.run_demo(manager, settings)
                    elif kind == "continue":
                        job = runs.continue_run(manager, settings, name or "", number or "")
                    else:
                        src_lang, tgt_lang = panels.parse_lang_pair(lang_pair)
                        job = runs.dispatch_run(
                            manager,
                            settings,
                            name or "",
                            number or "",
                            source=source or "",
                            uploads=uploads or [],
                            preset=preset,
                            review=review_mode,
                            translator=translator or "",
                            mode=mode,
                            source_lang=src_lang,
                            target_lang=tgt_lang,
                            memory_pin=pin or "",
                            rerun=bool(rerun),
                            sfx=bool(sfx_labels),
                            stop_at_pause=bool(pause),
                        )
                except Exception as exc:  # noqa: BLE001 - shown under the buttons
                    return problem(exc), None
                return f"Queued: {job.title}.", job.id

            return handler

        run_inputs = [
            run_series,
            run_chapter,
            run_source,
            run_uploads,
            run_mode,
            run_lang_pair,
            run_translator,
            run_preset,
            run_review,
            run_pin,
            run_rerun,
            run_sfx,
            queue_pause,
        ]
        run_btn.click(start("run"), run_inputs, [run_message, shown_job])
        continue_btn.click(start("continue"), run_inputs, [run_message, shown_job])
        demo_btn.click(start("demo"), run_inputs, [run_message, shown_job])

        def pick_existing(picked: str):
            picked = (picked or "").strip()
            if not picked:
                return gr.skip(), gr.skip()
            return picked, ""

        run_existing.change(
            pick_existing,
            [run_existing],
            [run_series, run_auto_series],
            show_progress="hidden",
        )

        def reset_new_series():
            return (
                "",
                "",
                gr.update(value="1", interactive=True),
                "",
                "1",
                "",
                None,
                "",
                gr.update(value=[], visible=False),
                gr.update(value=False, visible=False),
                gr.update(value="Run chapter"),
                gr.update(interactive=False),
            )

        run_new_btn.click(
            reset_new_series,
            None,
            [
                run_series,
                run_existing,
                run_chapter,
                run_auto_series,
                run_auto_chapter,
                run_source,
                run_uploads,
                run_plan_summary,
                run_plan_table,
                queue_pause,
                run_btn,
                continue_btn,
            ],
            show_progress="hidden",
        )

        def stop(job_id):
            job = manager.get(job_id) if job_id else manager.latest()
            return manager.stop(job.id) if job else "No job is running."

        stop_btn.click(stop, [shown_job], [run_message])

        def _pin_choices(name: str) -> list[tuple[str, str]]:
            pins = [("Live series memory", "")]
            for path in services.snapshots(cfg().work_dir, name or ""):
                pins.append((f"As after chapter {path.stem.removeprefix('after_')}", str(path)))
            return pins

        def _with_bound_mode_note(name: str, mode: str, advice: str) -> str:
            bound = services.series_mode(cfg(), name or "") if name else None
            if bound and bound != mode:
                note = f"This series runs in {bound} mode; a new run keeps it."
                return f"{advice}\n\n{note}" if advice else note
            return advice

        def _active_job_view(job_id: Any):
            job = manager.get(job_id) if job_id else None
            latest = manager.latest()
            # follow the job this page started; once it has finished, any newer one
            if job is None or (job.finished and latest is not None and latest.id > job.id):
                job = latest
            return view_job(manager, job)

        def _lang_pair_update(mode: str, series_name: str, current: str):
            choices, val, visible, interactive = panels.lang_pair_state(
                cfg(), profiles, mode, series_name, current
            )
            return gr.update(
                choices=choices,
                value=val or None,
                visible=visible,
                interactive=interactive,
            )

        def update_input_preview(
            source: str,
            uploads: list[str] | None,
            current_series: str,
            auto_series: str,
            current_chapter: str,
            auto_chapter: str,
            mode: str,
            lang_pair: str,
            preset: str,
        ):
            preview, next_series, next_auto = runs.preview_input(
                cfg(),
                source or "",
                uploads or None,
                current_series=current_series or "",
                auto_series=auto_series or "",
                mode=mode,
                profiles=profiles,
            )
            cur_ch = (current_chapter or "").strip()
            auto_ch = (auto_chapter or "").strip()
            from_folder = "(from folder)"
            if preview.kind == "series_folder":
                chapter_update = (
                    gr.update(value=from_folder, interactive=False)
                    if cur_ch != from_folder
                    else gr.update(interactive=False)
                )
                next_auto_chapter = auto_ch
            elif preview.kind in ("single_chapter_folder", "single_archive"):
                is_auto_ch = not cur_ch or cur_ch in (from_folder, auto_ch)
                if is_auto_ch and preview.suggested_chapter:
                    next_ch = preview.suggested_chapter
                    next_auto_chapter = next_ch
                    chapter_update = (
                        gr.update(value=next_ch, interactive=True)
                        if next_ch != cur_ch
                        else gr.update(interactive=True)
                    )
                else:
                    next_auto_chapter = "" if (cur_ch and cur_ch != from_folder) else auto_ch
                    chapter_update = gr.update(interactive=True)
            elif cur_ch == from_folder:
                chapter_update = gr.update(value="1", interactive=True)
                next_auto_chapter = "1"
            else:
                chapter_update = gr.update(interactive=True)
                next_auto_chapter = auto_ch
            advice = _with_bound_mode_note(next_series or "", mode, preview.advice)
            show_plan = preview.kind == "series_folder" and bool(preview.rows)
            run_label = f"Queue {len(preview.rows)} chapters" if preview.is_multi else "Run chapter"
            return (
                next_series if next_series != (current_series or "") else gr.skip(),
                next_auto,
                chapter_update,
                next_auto_chapter,
                preview.summary,
                gr.update(value=preview.rows, visible=show_plan),
                gr.update(visible=preview.is_multi),
                gr.update(value=run_label),
                gr.update(choices=_pin_choices(next_series), value=""),
                _lang_pair_update(mode, next_series or "", lang_pair or ""),
                advice,
                services.PRESET_HELP.get(preset, ""),
            )

        for trigger in (run_source.change, run_uploads.change, run_mode.change):
            trigger(
                update_input_preview,
                [
                    run_source,
                    run_uploads,
                    run_series,
                    run_auto_series,
                    run_chapter,
                    run_auto_chapter,
                    run_mode,
                    run_lang_pair,
                    run_preset,
                ],
                [
                    run_series,
                    run_auto_series,
                    run_chapter,
                    run_auto_chapter,
                    run_plan_summary,
                    run_plan_table,
                    queue_pause,
                    run_btn,
                    run_pin,
                    run_lang_pair,
                    mode_advice,
                    preset_help,
                ],
                show_progress="hidden",
            )

        def run_form(
            name: str,
            number: str,
            source: str,
            uploads: list[str] | None,
            mode: str,
            lang_pair: str,
            preset: str,
            job_id: Any,
        ):
            preview, _, _ = runs.preview_input(
                cfg(),
                source or "",
                uploads or None,
                current_series=name or "",
                auto_series="",
                mode=mode,
                profiles=profiles,
            )
            advice = _with_bound_mode_note(name or "", mode, preview.advice)
            view = _active_job_view(job_id)
            can_cont = bool((view and view.can_continue) or target_can_continue(name, number))
            return (
                gr.update(choices=_pin_choices(name), value=""),
                _lang_pair_update(mode, name or "", lang_pair or ""),
                advice,
                services.PRESET_HELP.get(preset, ""),
                gr.update(interactive=can_cont),
            )

        for trigger in (run_series.change, run_chapter.change, run_preset.change):
            trigger(
                run_form,
                [
                    run_series,
                    run_chapter,
                    run_source,
                    run_uploads,
                    run_mode,
                    run_lang_pair,
                    run_preset,
                    shown_job,
                ],
                [run_pin, run_lang_pair, mode_advice, preset_help, continue_btn],
                show_progress="hidden",
            )

        def translator_note(translator: str):
            try:
                return services.qc_line(settings.config(translator=translator or None))
            except Exception as exc:  # noqa: BLE001
                return problem(exc)

        run_translator.change(translator_note, [run_translator], [qc_note])

        # ---- Run: the live view (polled)
        def poll(job_id, seen: str, target_s: str, target_c: str):
            view = _active_job_view(job_id)
            rows = queue_rows(manager)
            disk_continue = target_can_continue(target_s, target_c)
            can_cont = bool((view and view.can_continue) or disk_continue)
            signature = repr((view, rows, can_cont))
            if signature == seen:
                return (gr.skip(),) * 8
            if view is None:
                return (
                    "",
                    "No job yet.",
                    [],
                    "",
                    rows,
                    gr.update(interactive=False),
                    gr.update(interactive=can_cont),
                    signature,
                )
            top = f"**{view.headline}** · {view.title} · {view.elapsed}"
            if view.message and view.state in ("stopped", "failed", "waiting", "done"):
                top += f" · {view.message}"
            head = f"### {view.headline}\n{view.title} · {view.elapsed}\n\n{view.message}"
            return (
                top,
                head,
                view.stages,
                view.log,
                rows,
                gr.update(interactive=view.can_stop),
                gr.update(interactive=can_cont),
                signature,
            )

        timer.tick(
            poll,
            [shown_job, run_seen, run_series, run_chapter],
            [
                job_line,
                run_headline,
                run_stages,
                run_log,
                run_queue,
                stop_btn,
                continue_btn,
                run_seen,
            ],
            show_progress="hidden",
        )

        # ---- Review
        review_outputs = [
            review_banner,
            r_image,
            r_page_label,
            r_lines,
            r_about,
            r_source,
            r_translation,
            r_kind,
            r_size,
            r_breaks,
            r_history,
            r_apply,
            r_tickets,
            r_risky_summary,
            r_risky,
            r_log,
            r_page,
            r_block,
        ]

        def show_review(
            name, number, page_index, block_id, edits, view_label, boxes, panel, corner, page_only
        ):
            view = load_view(name, number)
            busy_job = manager.busy_with((name or "").strip(), (number or "").strip())
            busy = f"“{busy_job.title}” is {busy_job.state}." if busy_job else ""
            shown = review.banner(view, edits or {}, busy)
            title = f"### {shown.title}\n{shown.text}"
            empty = (
                title,
                None,
                "",
                [],
                "",
                "",
                "",
                None,
                None,
                "",
                [],
                gr.update(value=shown.apply_label, interactive=False),
                [],
                "",
                [],
                [],
                0,
                None,
            )
            if view is None or not view.pages:
                return empty
            pages = sorted(view.pages, key=lambda p: p.index)
            page_index = max(0, min(int(page_index or 0), len(pages) - 1))
            page = pages[page_index]
            ids = [b.id for b in page.ordered()]
            if block_id not in ids:
                block_id = ids[0] if ids else None
            picture = review.draw_page(
                view,
                page,
                review.VIEWS.get(view_label, "typeset"),
                block_id,
                boxes,
                panel,
                tuple(corner) if corner else None,
            )
            detail = review.line_detail(view, page, block_id, edits or {})
            summary, risky = review.risky_rows(view)
            return (
                title,
                picture,
                f"Page {page_index + 1} of {len(pages)} · {page.page_id}",
                review.line_rows(page, edits or {}),
                detail.about if detail else "",
                detail.source if detail else "",
                detail.translation if detail else "",
                detail.kind if detail else None,
                detail.font_size if detail else None,
                detail.breaks if detail else "",
                detail.history if detail else [],
                gr.update(value=shown.apply_label, interactive=shown.can_apply),
                review.ticket_rows(pages, page.page_id if page_only else None),
                summary,
                risky,
                review.edit_log_rows(view),
                page_index,
                block_id,
            )

        review_inputs = [
            series,
            chapter,
            r_page,
            r_block,
            r_edits,
            r_view,
            r_boxes,
            r_panels,
            r_corner,
            r_page_only,
        ]
        for trigger in (
            open_btn.click,
            r_view.change,
            r_boxes.change,
            r_panels.change,
            r_page_only.change,
            r_stamp.change,
        ):
            trigger(show_review, review_inputs, review_outputs, show_progress="hidden")

        def turn_page(step: int):
            def handler(page_index):
                return max(0, int(page_index or 0) + step), None

            return handler

        for button, step in ((r_prev, -1), (r_next, 1)):
            button.click(turn_page(step), [r_page], [r_page, r_block]).then(
                show_review, review_inputs, review_outputs, show_progress="hidden"
            )

        @on_select
        def pick_line(evt: gr.SelectData, rows: Any):
            row = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
            data = rows.values.tolist() if hasattr(rows, "values") else rows
            return data[row][1]

        r_lines.select(pick_line, [r_lines], [r_block]).then(
            show_review, review_inputs, review_outputs, show_progress="hidden"
        )

        @on_select
        def click_page(
            evt: gr.SelectData, name, number, page_index, tool, view_label, corner, new_kind
        ):
            view = load_view(name, number)
            if view is None or not view.pages:
                return gr.skip(), corner, ""
            page = sorted(view.pages, key=lambda p: p.index)[int(page_index or 0)]
            kind = review.VIEWS.get(view_label, "typeset")
            x, y = review.page_point(page, kind, *evt.index[:2])
            if tool != "Draw a box":
                return review.block_at(page, x, y) or gr.skip(), None, ""
            if not corner:
                return gr.skip(), [x, y], "Now click the opposite corner of the bubble."
            x0, y0 = corner
            box = BBox(x1=min(x0, x), y1=min(y0, y), x2=max(x0, x), y2=max(y0, y))
            try:
                job = editor.queue_add_box(
                    manager, settings, name, number, page.page_id, box, new_kind
                )
            except Exception as exc:  # noqa: BLE001
                return gr.skip(), None, problem(exc)
            return (
                gr.skip(),
                None,
                f"Queued: {job.title}. The page shows the new line when it is done.",
            )

        r_image.select(
            click_page,
            [series, chapter, r_page, r_tool, r_view, r_corner, r_new_kind],
            [r_block, r_corner, r_click_note],
        ).then(show_review, review_inputs, review_outputs, show_progress="hidden")

        def edit_line(name, number, page_index, block_id, edits, text):
            view = load_view(name, number)
            if view is None or not view.pages or not block_id:
                return edits
            page = sorted(view.pages, key=lambda p: p.index)[int(page_index or 0)]
            return review.set_edit(view.pages, edits or {}, page.page_id, block_id, text or "")

        # Typing fires `input`; a paste or an input method may not, so leaving the box
        # (`blur`) records the edit too, and Apply takes the box's text as it stands.
        def light(name, number, page_index, edits):
            return _review_light(load_view(name, number), page_index, edits)

        edit_inputs = [series, chapter, r_page, r_block, r_edits, r_translation]
        for trigger in (r_translation.input, r_translation.blur):
            trigger(
                edit_line,
                edit_inputs,
                [r_edits],
                trigger_mode="always_last",
                show_progress="hidden",
            ).then(
                light,
                [series, chapter, r_page, r_edits],
                [r_lines, r_apply, review_banner],
                show_progress="hidden",
            )

        def revert(name, number, page_index, block_id, edits):
            view = load_view(name, number)
            if view is None or not block_id:
                return edits
            page = sorted(view.pages, key=lambda p: p.index)[int(page_index or 0)]
            out = dict(edits or {})
            out.pop(review.key(page.page_id, block_id), None)
            return out

        r_revert.click(revert, [series, chapter, r_page, r_block, r_edits], [r_edits]).then(
            show_review, review_inputs, review_outputs, show_progress="hidden"
        )
        r_discard.click(lambda: {}, None, [r_edits]).then(
            show_review, review_inputs, review_outputs, show_progress="hidden"
        )

        def retranslate(name, number, page_index, block_id, edits, source):
            view = load_view(name, number)
            if view is None or not block_id:
                return edits, "Pick a line first."
            page = sorted(view.pages, key=lambda p: p.index)[int(page_index or 0)]
            try:
                text = review.retranslate(
                    manager, settings, name, number, page.page_id, block_id, source or ""
                )
            except Exception as exc:  # noqa: BLE001
                return edits, problem(exc)
            fresh = load_view(name, number)
            pages = fresh.pages if fresh else view.pages
            return review.set_edit(pages, edits or {}, page.page_id, block_id, text), (
                f"New translation held as an edit: {text}"
                if text
                else "The translator gave no text."
            )

        r_retranslate.click(
            retranslate, [series, chapter, r_page, r_block, r_edits, r_source], [r_edits, r_message]
        ).then(show_review, review_inputs, review_outputs, show_progress="hidden")

        def apply(name, number, page_index, block_id, edits, text):
            edits = edit_line(name, number, page_index, block_id, edits, text)
            try:
                job = runs.approve(
                    manager, settings, name or "", number or "", review.edits_by_page(edits or {})
                )
            except Exception as exc:  # noqa: BLE001
                return edits, problem(exc)
            return {}, f"Queued: {job.title}. The page updates when it is done."

        r_apply.click(apply, edit_inputs, [r_edits, r_message]).then(
            show_review, review_inputs, review_outputs, show_progress="hidden"
        )

        def risky_step(step: int):
            def handler(name, number, page_index, block_id):
                view = load_view(name, number)
                if view is None or not view.pages:
                    return page_index, block_id
                pages = sorted(view.pages, key=lambda p: p.index)
                page = pages[max(0, min(int(page_index or 0), len(pages) - 1))]
                found = review.step_risky(view, page.page_id, block_id, step)
                if found is None:
                    return page_index, block_id
                index = next(i for i, p in enumerate(pages) if p.page_id == found[0])
                return index, found[1]

            return handler

        for button, step in ((r_risky_prev, -1), (r_risky_next, 1)):
            button.click(
                risky_step(step), [series, chapter, r_page, r_block], [r_page, r_block]
            ).then(show_review, review_inputs, review_outputs, show_progress="hidden")

        @on_select
        def pick_risky(evt: gr.SelectData, rows: Any, name, number):
            row = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
            data = rows.values.tolist() if hasattr(rows, "values") else rows
            view = load_view(name, number)
            if view is None:
                return gr.skip(), gr.skip()
            pages = sorted(view.pages, key=lambda p: p.index)
            index = next((i for i, p in enumerate(pages) if p.page_id == data[row][0]), 0)
            line = data[row][1]
            return index, (None if line == "(page)" else line)

        r_risky.select(pick_risky, [r_risky, series, chapter], [r_page, r_block]).then(
            show_review, review_inputs, review_outputs, show_progress="hidden"
        )

        # the light editor
        def editor_action(action: str):
            def handler(name, number, page_index, block_id, kind, size, breaks, confirm):
                view = load_view(name, number)
                if view is None or not view.pages or not block_id:
                    return "Pick a line first."
                page = sorted(view.pages, key=lambda p: p.index)[int(page_index or 0)]
                try:
                    if action == "kind":
                        return editor.change_kind(
                            manager, settings, name, number, page.page_id, block_id, kind
                        )
                    if action == "lettering":
                        return editor.change_lettering(
                            manager,
                            settings,
                            name,
                            number,
                            page.page_id,
                            block_id,
                            size,
                            breaks or "",
                        )
                    if not confirm:
                        return "Tick “Yes, this box is not text” first."
                    job = editor.queue_delete_box(
                        manager, settings, name, number, page.page_id, block_id
                    )
                    return f"Queued: {job.title}."
                except Exception as exc:  # noqa: BLE001
                    return problem(exc)

            return handler

        editor_inputs = [series, chapter, r_page, r_block, r_kind, r_size, r_breaks, r_confirm]
        for button, action in (
            (r_set_kind, "kind"),
            (r_set_lettering, "lettering"),
            (r_delete, "delete"),
        ):
            button.click(editor_action(action), editor_inputs, [r_editor_note]).then(
                show_review, review_inputs, review_outputs, show_progress="hidden"
            )

        def review_stamp(name, number, stamp):
            """A job on the open chapter has finished: reload the Review tab."""
            last = max(
                (
                    j.id
                    for j in manager.jobs()
                    if j.finished and (j.series, j.chapter) == (name, number)
                ),
                default=0,
            )
            return last if last != stamp else gr.skip()

        timer.tick(review_stamp, [series, chapter, r_stamp], [r_stamp], show_progress="hidden")

        # ---- Reader
        def show_reader(name, number, index, layout):
            view = load_view(name, number)
            if view is None:
                return reader.reader_html([], [], layout, False), "", [], 0
            pages = reader.reader_pages(view)
            rtl = reader.right_to_left(view)
            index = max(0, min(int(index or 0), max(0, len(pages) - 1)))
            shown = reader.shown_indices(index, len(pages), layout)
            return (
                reader.reader_html(pages, shown, layout, rtl),
                reader.position_text(index, len(pages), layout),
                reader.thumbnails(pages),
                index,
            )

        reader_outputs = [rd_pages, rd_position, rd_thumbs, rd_index]

        def key_turn(key: str):
            def handler(name, number, index, layout):
                view = load_view(name, number)
                count = len(reader.reader_pages(view)) if view else 0
                rtl = reader.right_to_left(view) if view else False
                return reader.key_turn(int(index or 0), count, layout, key, rtl)

            return handler

        for button, key in ((rd_left, "ArrowLeft"), (rd_right, "ArrowRight")):
            button.click(key_turn(key), [series, chapter, rd_index, rd_layout], [rd_index]).then(
                show_reader,
                [series, chapter, rd_index, rd_layout],
                reader_outputs,
                show_progress="hidden",
            )
        rd_layout.change(show_reader, [series, chapter, rd_index, rd_layout], reader_outputs)

        @on_select
        def pick_thumb(evt: gr.SelectData):
            return evt.index

        rd_thumbs.select(pick_thumb, None, [rd_index]).then(
            show_reader,
            [series, chapter, rd_index, rd_layout],
            reader_outputs,
            show_progress="hidden",
        )

        def reader_layout(name, number):
            view = load_view(name, number)
            return reader.default_layout(view) if view else reader.LAYOUTS[0]

        # ---- opening a chapter from the Library or the Reader
        def go(tab: str):
            return lambda: gr.Tabs(selected=tab)

        lib_review.click(lambda: (0, None, {}), None, [r_page, r_block, r_edits]).then(
            go("review"), None, [tabs]
        ).then(show_review, review_inputs, review_outputs, show_progress="hidden")
        lib_read.click(reader_layout, [series, chapter], [rd_layout]).then(
            lambda: 0, None, [rd_index]
        ).then(go("reader"), None, [tabs]).then(
            show_reader, [series, chapter, rd_index, rd_layout], reader_outputs
        )
        open_btn.click(reader_layout, [series, chapter], [rd_layout]).then(
            show_reader,
            [series, chapter, rd_index, rd_layout],
            reader_outputs,
            show_progress="hidden",
        )
        rd_to_review.click(lambda index: (index, None), [rd_index], [r_page, r_block]).then(
            go("review"), None, [tabs]
        ).then(show_review, review_inputs, review_outputs, show_progress="hidden")

        # ---- Series memory
        def show_memory(name):
            return panels.memory_tables(cfg(), name or "")

        memory_outputs = [mem_headline, mem_glossary, mem_characters, mem_summaries]
        series.change(show_memory, [series], memory_outputs, show_progress="hidden")
        # D47: the series picked when the app opens never "changes", so the tab also loads
        # when it is opened.
        mem_tab.select(show_memory, [series], memory_outputs, show_progress="hidden")
        mem_lock.click(
            lambda name, term, text: panels.lock(cfg(), name or "", term or "", text or ""),
            [series, mem_term, mem_translation],
            [mem_message],
        ).then(show_memory, [series], memory_outputs)
        mem_export.click(
            lambda name: panels.export_glossary(cfg(), name or ""),
            [series],
            [mem_message, mem_file],
        )
        mem_import.click(
            lambda name, path: panels.import_glossary(cfg(), name or "", path),
            [series, mem_upload],
            [mem_message],
        ).then(show_memory, [series], memory_outputs)

        # ---- Evaluation
        def show_report(name, number):
            view = load_view(name, number)
            if view is None:
                return "Pick a chapter.", [], [], ""
            return panels.report_tables(view)

        open_btn.click(
            show_report, [series, chapter], [ev_headline, ev_stats, ev_breakdown, ev_notes]
        )
        chapter.change(
            show_report,
            [series, chapter],
            [ev_headline, ev_stats, ev_breakdown, ev_notes],
            show_progress="hidden",
        )
        ev_tab.select(  # D47: the chapter picked when the app opens
            show_report,
            [series, chapter],
            [ev_headline, ev_stats, ev_breakdown, ev_notes],
            show_progress="hidden",
        )

        def export_lines(name, number):
            view = load_view(name, number)
            return panels.export_lines(view) if view else ("Pick a chapter.", None)

        ev_export.click(export_lines, [series, chapter], [ev_score_text, ev_file])
        ev_score.click(panels.score, [ev_hyp, ev_ref], [ev_score_text])
        ev_summarise.click(panels.ab_text, [ev_votes], [ev_ab_text])

        # ---- Blind A/B
        def ab_begin(a: str, b: str, who: str, csv_path: str):
            try:
                state = ab_start(a, b, who, csv_path)
            except ValueError as exc:
                return {}, None, None, str(exc)
            return (state, *ab_current(state))

        def ab_choose(choice: str):
            def handler(state: dict[str, Any]):
                state = ab_vote(state, choice)
                return (state, *ab_current(state))

            return handler

        ab_outputs = [ab_state, left_img, right_img, progress]
        start_btn.click(ab_begin, [dir_a, dir_b, rater, votes], ab_outputs)
        left_btn.click(ab_choose("left"), [ab_state], ab_outputs)
        tie_btn.click(ab_choose("tie"), [ab_state], ab_outputs)
        right_btn.click(ab_choose("right"), [ab_state], ab_outputs)

        # ---- Setup
        def show_setup():
            try:
                return panels.config_table(cfg(), settings.config_path, settings.fake)
            except Exception as exc:  # noqa: BLE001
                return [["Config problem", str(exc)]]

        def use_settings(path: str, fake: bool):
            settings.config_path, settings.fake = (path or "").strip(), bool(fake)
            return show_setup()

        set_save.click(use_settings, [set_config, set_fake], [set_table])
        app.load(show_setup, None, [set_table])

        def checks():
            try:
                return panels.check_rows(cfg())
            except Exception as exc:  # noqa: BLE001
                return problem(exc), []

        set_checks_btn.click(checks, None, [set_checks_text, set_checks])

    app.manager = manager  # type: ignore[attr-defined] - for the tests and launch()
    app.settings = settings  # type: ignore[attr-defined]
    return app


def _review_light(view: Any, page_index: Any, edits: Any):
    """After typing in the translation box: the line table, the Apply button and the
    banner, without drawing the page again."""
    import gradio as gr

    from .web import review

    shown = review.banner(view, edits or {})
    if view is None or not view.pages:
        return [], gr.update(interactive=False), ""
    pages = sorted(view.pages, key=lambda p: p.index)
    page = pages[max(0, min(int(page_index or 0), len(pages) - 1))]
    return (
        review.line_rows(page, edits or {}),
        gr.update(value=shown.apply_label, interactive=shown.can_apply),
        f"### {shown.title}\n{shown.text}",
    )


def access_text(lan: bool) -> str:
    from .web import access

    if not lan:
        return (
            "**Access:** this computer only (http://127.0.0.1:7860). To use the app from the "
            "laptop, add a login with `scanlate ui --add-login NAME`, then start it with "
            "`scanlate ui --lan`."
        )
    addresses = (
        ", ".join(f"http://{a}:7860" for a in access.local_addresses()) or "this PC's address"
    )
    return (
        f"**Access:** the local network, behind the login ({len(access.load_logins())} login(s)). "
        f"From the laptop open {addresses}. Never shared through a public Gradio link."
    )


def launch(
    config_path: str | None = None,
    *,
    lan: bool = False,
    port: int | None = None,
) -> None:
    """Start the app. lan: listen on the local network, behind the login (web/access.py).
    There is no public link: the raws are private."""
    from .web import access, reader

    options = access.launch_options(lan, port)  # raises AccessError without a login
    app = build_app(config_path, lan=lan)
    work = Path(app.settings.config().work_dir).resolve()  # type: ignore[attr-defined]
    work.mkdir(parents=True, exist_ok=True)
    # Gradio serves files only from folders it is told about: the work folder (pages, the
    # reader's <img> tags) and nothing else.
    app.launch(
        allowed_paths=[str(work)],
        css=reader.READER_CSS,
        js=reader.READER_JS,
        **options,
    )
