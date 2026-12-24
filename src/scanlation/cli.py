"""Command line: `scanlate <command>`. Run `scanlate --help` for the list."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import PRESETS, Config, fake_config, load_config
from .memory import SeriesModeError
from .mode_hint import ModeHint, advice, suggest_for_chapter, suggest_for_input
from .modes import ModeError, get_mode, modes_dir, resolve_run_config
from .run_options import OPTION_KEYS, REVIEW_POLICIES, SFX_MODES, RunOptions, save_options
from .workspace import Workspace, slug


def _base_config(args: argparse.Namespace) -> Config:
    """pipeline.yaml (or the fake setup) with --work-dir: the first config layer."""
    if getattr(args, "fake", False):
        cfg = fake_config()
        if args.config:
            loaded = load_config(args.config)
            cfg.work_dir = loaded.work_dir
            cfg.b0 = loaded.b0  # an external tool, not a model: --fake leaves it as set up
    else:
        cfg = load_config(args.config)
    if getattr(args, "work_dir", None):
        cfg.work_dir = args.work_dir
    return cfg


def _config(args: argparse.Namespace, saved: dict[str, str] | None = None) -> Config:
    """The run's config, in layers: pipeline.yaml -> mode -> series settings -> run choices
    (--preset, --translator and the run options). `saved`: the choices a run was started
    with, used where the command line gives none (D12)."""
    saved = saved or {}
    return resolve_run_config(
        _base_config(args),
        mode=getattr(args, "mode", None) or saved.get("mode"),
        series=getattr(args, "series", None),
        preset=getattr(args, "preset", None) or saved.get("preset"),
        translator=getattr(args, "translator", None) or saved.get("translator"),
        source_lang=getattr(args, "source_lang", None) or saved.get("source_lang"),
        target_lang=getattr(args, "target_lang", None) or saved.get("target_lang"),
        options=RunOptions.from_args(args).over(RunOptions.from_saved(saved)),
        fake=getattr(args, "fake", False),
        modes_folder=modes_dir(getattr(args, "config", None)),
    )


def _mode_advice(cfg: Config, hint: ModeHint | None, config_path: str | None = None) -> None:
    """Print the mode suggestion when the pages look like another mode (advice only)."""
    if hint is None or hint.mode == cfg.mode:
        return
    try:
        ready = get_mode(hint.mode, modes_dir(config_path)).ready
    except ModeError:
        ready = False
    print(advice(hint, cfg.mode, ready=ready))


def _print_result(cfg: Config, series: str, chapter: str, result) -> int:
    ws = Workspace(cfg.work_dir, series, chapter)
    _mode_advice(cfg, suggest_for_chapter(ws))  # once the pages are read, from their text
    if result.waiting:
        tickets = result.interrupt.get("tickets", [])
        notes = result.interrupt.get("notes", [])
        print(f"\nPaused for human review: {len(tickets)} ticket(s) need a decision.")
        for t in tickets:
            where = f"{t['page_id']}/{t['block_id']}"
            tried = " (a fix round kept the line)" if t.get("tries") else ""
            print(f"  [{t['severity']}] {where} {t['category']}{tried}: {t['message']}")
        if notes:
            print(f"  plus {len(notes)} minor QC note(s), not blocking (see the page scripts).")
        print(
            f'\nApprove as is:   scanlate resume --series "{series}" --chapter "{chapter}"\n'
            f'Or with edits:   scanlate resume --series "{series}" --chapter "{chapter}" '
            "--edits edits.json\n"
            '                 (edits.json: {"p001": {"b02": "new text"}})'
        )
        return 2
    report = result.report or {}
    print(f"\nDone. Typeset pages: {ws.root / 'typeset'}")
    print(
        f"Pages {report.get('pages')}, lines {report.get('blocks')}, "
        f"QC fix rounds {report.get('qc_rounds')}, "
        f"unresolved tickets {report.get('unresolved_tickets')}, "
        f"LLM calls {report.get('llm_calls')} ({report.get('llm_seconds')} s)"
    )
    edited = report.get("post_editing") or {}
    if edited.get("lines_touched"):
        print(
            f"Post-editing: {edited['lines_touched']} of {edited['lines']} lines touched, "
            f"character edit rate {edited['char_edit_rate']}"
        )
    print(f"Report: {ws.report_path}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from .graph import run_chapter

    ws = Workspace(_base_config(args).work_dir, args.series, args.chapter)
    # --continue carries on with the choices the run was started with
    cfg = _config(args, ws.load_run_settings() if args.continue_run else None)
    options = RunOptions.from_args(args)
    if not args.continue_run:
        extra = {}
        if getattr(args, "source_lang", None):
            extra["source_lang"] = args.source_lang
        if getattr(args, "target_lang", None):
            extra["target_lang"] = args.target_lang
        ws.save_run_settings(
            preset=args.preset or "full",
            translator=cfg.pipeline.translator or "",
            mode=cfg.mode,
            **extra,
        )
        save_options(ws, options)
    if options.describe():
        print(f"Run options: {options.describe()}")
    if not args.continue_run:  # at import: from the page shapes
        _mode_advice(cfg, suggest_for_input(args.input), args.config)
    result = run_chapter(
        cfg,
        args.series,
        args.chapter,
        args.input,
        continue_after_crash=args.continue_run,
        memory_db=args.memory_db,
    )
    return _print_result(cfg, args.series, args.chapter, result)


def cmd_queue(args: argparse.Namespace) -> int:
    """Run the chapters of a folder (CBZ files or chapter subfolders) in chapter order."""
    from .chapter_queue import check_plan, load_plan, preview, run_queue, save_plan
    from .chapters import find_chapters

    if bool(args.input) == bool(args.plan):
        print("Give either --input FOLDER or --plan PLAN.json")
        return 1
    chapters = load_plan(args.plan) if args.plan else find_chapters(args.input)
    if not chapters:
        print(f"No chapters (.cbz/.zip files or folders of images) in {args.input}")
        return 1
    print(f"{len(chapters)} chapter(s), in the order they run:")
    print(preview(chapters))
    if args.save_plan:
        path = save_plan(args.save_plan, args.series, chapters)
        print(f"\nPlan written to {path}. Fix chapter numbers or add pages to skip, then run")
        print(f'  scanlate queue --series "{args.series}" --plan "{path}"')
    problems = check_plan(chapters)
    for problem in problems:
        print(f"Problem: {problem}")
    if args.list or args.save_plan:
        return 1 if problems else 0
    if problems:
        print("Fix these first (write a plan with --save-plan, edit it, run it with --plan).")
        return 1
    cfg = _config(args)
    _mode_advice(cfg, suggest_for_input(chapters[0].path), args.config)
    print()
    items = run_queue(
        cfg,
        args.series,
        chapters,
        preset=args.preset,
        options=RunOptions.from_args(args),
        stop_at_pause=args.stop_at_pause,
        rerun=args.rerun,
    )
    paused = [i.source.chapter for i in items if i.status in ("paused", "waiting")]
    failed = [i.source.chapter for i in items if i.status == "failed"]
    closed = sum(1 for i in items if i.status in ("closed", "kept"))
    print(f"\nClosed {closed} of {len(items)} chapter(s).")
    for chapter in paused:
        print(f'Waiting for review: scanlate resume --series "{args.series}" --chapter "{chapter}"')
    if failed:
        print(f"Failed: chapter {failed[0]}; later chapters were not run.")
        return 1
    return 2 if paused else 0


def cmd_context(args: argparse.Namespace) -> int:
    """Context test: the same chapters with and without series memory (evaluation)."""
    from .chapter_queue import check_plan, load_plan, preview
    from .chapters import find_chapters
    from .context_test import markdown, run_context_test

    if bool(args.input) == bool(args.plan):
        print("Give either --input FOLDER or --plan PLAN.json")
        return 1
    chapters = load_plan(args.plan) if args.plan else find_chapters(args.input)
    print(f"{len(chapters)} chapter(s), in the order they run:")
    print(preview(chapters))
    problems = check_plan(chapters)
    for problem in problems:
        print(f"Problem: {problem}")
    if problems:
        return 1
    conditions = args.conditions.split(",") if args.conditions else None
    try:
        results = run_context_test(
            _config(args),
            args.series,
            chapters,
            seed_csv=args.seed,
            conditions=conditions,
            force=args.force,
        )
    except ValueError as exc:
        print(f"Not run: {exc}")
        return 1
    print()
    print(markdown(results))
    series_dir = Workspace(_base_config(args).work_dir, args.series, "_").series_dir
    print(f"\nWritten to {series_dir / 'context_test.md'}")
    return 0


def cmd_cbz(args: argparse.Namespace) -> int:
    """Pack finished chapters as CBZ files (or one volume file) with ComicInfo.xml."""
    from .cbz import ExportError, export_chapters

    cfg = _config(args)
    try:
        results = export_chapters(
            cfg,
            args.series,
            args.chapter,
            one_file=args.one_file,
            volume=args.volume or "",
            draft=args.draft,
            out_dir=args.out,
            template=args.name,
            image_format=args.format,
            quality=args.quality,
            credits=False if args.no_credits else None,
            tl_notes=False if args.no_tl_notes else None,
        )
    except ExportError as exc:
        print(f"Not exported: {exc}")
        return 1
    for result in results:
        kind = "draft, " if result.draft else ""
        print(f"Wrote {result.path} ({kind}{result.pages} pages)")
    return 0


def cmd_resume(args: argparse.Namespace) -> int:
    from .graph import resume_chapter

    # D12: resume with the preset, translator, mode and run options the run was started
    # with, so an ablation is closed as an ablation. The command line can still override them.
    saved = Workspace(_base_config(args).work_dir, args.series, args.chapter).load_run_settings()
    cfg = _config(args, saved)
    keys = ("preset", "translator", "mode", *OPTION_KEYS)
    used = {k.replace("_", " "): v for k, v in saved.items() if k in keys and v}
    if used:
        print("Resuming with the run's settings: " + ", ".join(f"{k} {v}" for k, v in used.items()))
    decision: dict = {"action": "approve"}
    if args.edits:
        edits = json.loads(Path(args.edits).read_text(encoding="utf-8"))
        decision = {"action": "edit", "edits": edits}
    result = resume_chapter(cfg, args.series, args.chapter, decision)
    return _print_result(cfg, args.series, args.chapter, result)


def cmd_demo(args: argparse.Namespace) -> int:
    from .demo import write_sample_chapter
    from .graph import run_chapter

    cfg = fake_config(str(Path(args.out) / "work"))
    cfg.pipeline.source_lang = args.lang
    if args.lang == "ko":  # the Korean demo is the planned manhwa mode, read left to right
        cfg.mode = "manhwa"
        cfg.vision.reading_direction = "ltr"
    japanese = args.lang == "ja"
    series = "Demo Series" if japanese else f"Demo Series {args.lang}"
    folder = "raw" if japanese else f"raw_{args.lang}"
    raw = write_sample_chapter(Path(args.out) / folder, lang=args.lang)
    print(f"Sample raws written to {raw}")
    result = run_chapter(cfg, series, "1", str(raw))
    return _print_result(cfg, series, "1", result)


def cmd_glossary(args: argparse.Namespace) -> int:
    from .memory import SeriesMemory

    cfg = _config(args)
    ws = Workspace(cfg.work_dir, args.series, "_")
    if not ws.memory_db.exists() and not args.import_csv:
        print(f"No memory database yet for '{args.series}' ({ws.memory_db}).")
        return 1
    memory = SeriesMemory(ws.memory_db)  # an import before chapter 1 creates the database
    try:
        if args.import_csv:
            result = memory.import_glossary_csv(args.import_csv)
            for outcome in ("locked", "changed", "proposed", "skipped"):
                if result[outcome]:
                    print(f"{outcome.capitalize()} {len(result[outcome])}: ", end="")
                    print("; ".join(result[outcome]))
            for problem in result["problems"]:
                print(f"Problem: {problem}")
            if result["problems"] and not any(result[k] for k in ("locked", "changed", "proposed")):
                return 1
        if args.lock:
            term, sep, translation = args.lock.partition("=")
            if not sep or not term.strip() or not translation.strip():
                print("Use --lock TERM=TRANSLATION")
                return 1
            stale = memory.change_locked_term(term.strip(), translation.strip())
            print(f"Locked: {term.strip()} => {translation.strip()}")
            for chapter, page_id, block_id in stale:
                print(f"  still uses the old form: chapter {chapter} {page_id}/{block_id}")
        for entry in memory.glossary():
            print(
                f"{entry.status:<10} seen {entry.seen_count:<3} {entry.term} => "
                f"{entry.translation} [{entry.type}]"
            )
        hits, total = memory.name_consistency()
        if total:
            print(f"\nName consistency: {hits}/{total} = {hits / total:.1%}")
        if args.export_csv:
            count = memory.export_glossary_csv(args.export_csv)
            print(f"\nWrote {count} term(s) to {args.export_csv}")
    finally:
        memory.close()
    return 0


def cmd_characters(args: argparse.Namespace) -> int:
    """List the series' characters, or correct the ones the director got wrong (D29 to D31).
    Changes and deletions reach the live memory and every "after chapter N" snapshot that
    has the character; a new character goes into the live memory and the newest snapshot."""
    from .memory import SeriesMemory, bible_databases

    cfg = _config(args)
    ws = Workspace(cfg.work_dir, args.series, "_")
    if not ws.memory_db.exists():
        print(f"No memory database yet for '{args.series}' ({ws.memory_db}).")
        return 1
    fields = {
        "new_name": args.rename,
        "source_name": args.source_name,
        "speech_style": args.speech_style,
        "notes": args.notes,
    }
    if not args.set and any(v is not None for v in fields.values()):
        print("--rename, --source-name, --speech-style and --notes go with --set NAME")
        return 1
    databases = bible_databases(ws.memory_db) if args.set or args.delete else [ws.memory_db]
    newest = databases[-1]
    status = 0
    for path in databases:
        live = path == ws.memory_db
        where = "" if live else f" (snapshot {path.name})"
        memory = SeriesMemory(path)
        try:
            for name in args.delete:
                if memory.delete_character(name):
                    print(f"Deleted {name}{where}")
                elif live:
                    print(f"No character named '{name}'")
                    status = 1
            if args.set:
                result = memory.edit_character(args.set, **fields)
                name = (args.rename or "").strip() or args.set.strip()
                if result == "missing" and (live or path == newest):
                    memory.upsert_character(
                        name, args.source_name or "", args.speech_style or "", args.notes or ""
                    )
                    result = "added"
                if result == "merged":
                    print(f"Merged {args.set} into {name}{where}")
                elif result != "missing":
                    print(f"{result.capitalize()} {name}{where}")
        finally:
            memory.close()
    memory = SeriesMemory(ws.memory_db)
    try:
        for c in memory.characters():
            print(f"{c.name} [{c.source_name}]")
            if c.speech_style:
                print(f"    speech: {c.speech_style}")
            if c.notes:
                print(f"    notes:  {c.notes}")
    finally:
        memory.close()
    return status


def cmd_export(args: argparse.Namespace) -> int:
    from .eval import export_lines

    cfg = _config(args)
    rows = export_lines(Workspace(cfg.work_dir, args.series, args.chapter))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(rows)} lines written to {out}")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    from .eval import ab_summary, score_files

    if args.ab:
        print(json.dumps(ab_summary(args.ab), indent=2))
        return 0
    if not (args.hyp and args.ref):
        print("Give --hyp and --ref (one line per segment), or --ab votes.csv")
        return 1
    score, segments = score_files(args.hyp, args.ref)
    print(f"chrF++: {score:.2f}  ({segments} segments)")
    return 0


def cmd_judge(args: argparse.Namespace) -> int:
    """LLM judge from a third model family: score a run, or compare two runs."""
    from .eval.judge import build_judge_router, compare_chapters, judge_chapter, judge_warnings

    cfg = _config(args)
    for warning in judge_warnings(cfg):
        print(f"Warning: {warning}")
    ws = Workspace(cfg.work_dir, args.series, args.chapter)
    if not ws.page_ids():
        print(f"No page scripts in {ws.root}. Run the chapter first.")
        return 1
    try:
        router = build_judge_router(cfg, ws)
    except KeyError:
        return 1  # judge_warnings has already said what is missing
    use_image = not args.no_image
    try:
        if args.vs:
            other = Workspace(cfg.work_dir, args.series, args.vs)
            if not other.page_ids():
                print(f"No page scripts in {other.root}.")
                return 1
            report = compare_chapters(router, ws, other, use_image)
            wins = report["wins"]
            print(
                f"{report['pages']} pages: chapter {report['a']} wins {wins['a']}, "
                f"chapter {report['b']} wins {wins['b']}, ties {wins['tie']} "
                f"({report['position_inconsistent']} pages changed verdict when the sides "
                "were swapped, counted as ties)"
            )
            print(f"Report: {ws.root / ('judge_vs_' + slug(args.vs) + '.json')}")
        else:
            report = judge_chapter(router, ws, use_image)
            print(
                f"{report['scored']}/{report['lines']} lines scored: "
                f"adequacy {report['adequacy']}, fluency {report['fluency']} (1 to 5)"
            )
            print(f"Report: {ws.root / 'judge.json'}")
    finally:
        router.unload_all()
    return 0


def cmd_mantra(args: argparse.Namespace) -> int:
    """OpenMantra: export a book as raws, or score a run against the book's references."""
    from .eval.openmantra import align, book_titles, export_raws, load_book, score_alignment

    if args.list or not args.book:
        for title in book_titles(args.annotation):
            print(title)
        return 0 if args.list else 1
    try:
        refs = load_book(args.annotation, args.book)
    except KeyError as exc:
        print(exc.args[0])
        return 1
    if args.export:
        out = export_raws(refs, args.export, with_truth=not args.no_truth)
        print(f"{len(refs)} pages written to {out}")
        print(
            f'Next: scanlate run --series "{args.book}" --chapter 1 --input "{out}"\n'
            "(set vision.ocr: sidecar in the config to use the reference text as perfect OCR)"
        )
        return 0
    if not (args.series and args.chapter):
        print("Give --export DIR, or --series and --chapter to score a run.")
        return 1
    cfg = _config(args)
    ws = Workspace(cfg.work_dir, args.series, args.chapter)
    if not ws.page_ids():
        print(f"No page scripts in {ws.root}. Run the chapter first.")
        return 1
    rows, warnings = align(ws, refs)
    for warning in warnings:
        print(f"Warning: {warning}")
    out = ws.root / "openmantra_aligned.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    score = score_alignment(rows)
    print(
        f"{score['matched']}/{score['references']} reference lines matched "
        f"(coverage {score['coverage']}). chrF++ on matched lines {score['chrf_matched']}, "
        f"with misses counted as empty {score['chrf_all']}"
    )
    print(f"Aligned lines: {out}")
    return 0


def cmd_neural(args: argparse.Namespace) -> int:
    """xCOMET and MetricX-24 on a run: reference-free, or against OpenMantra references."""
    from .eval.neural import NeuralError, result_path, score_runs

    cfg = _config(args)
    chapters = [args.chapter, *(c.strip() for c in (args.vs or "").split(",") if c.strip())]
    workspaces = [Workspace(cfg.work_dir, args.series, c) for c in chapters]
    for ws in workspaces:
        if not ws.page_ids():
            print(f"No page scripts in {ws.root}. Run the chapter first.")
            return 1
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()] if args.metrics else None
    try:
        reports = score_runs(cfg, workspaces, metrics=metrics, with_reference=args.ref)
    except NeuralError as exc:
        print(exc.args[0] if exc.args else exc)
        return 1
    mode = "against references" if args.ref else "reference-free"
    for ws in workspaces:
        report = reports[ws.chapter]
        parts = []
        if "xcomet" in report:
            parts.append(f"xCOMET {report['xcomet']} (0 to 1, higher better)")
        if "metricx" in report:
            parts.append(f"MetricX {report['metricx']} (0 to 25, lower better)")
        print(f"{ws.chapter}: {report['lines']} lines {mode}: " + ", ".join(parts))
        print(f"  Report: {result_path(ws, args.ref)}")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    """Check that the machine is ready for a real (non-fake) run."""
    from .doctor import SECTIONS, problems, run_checks

    checks = run_checks(_config(args))
    for section in SECTIONS:
        rows = [c for c in checks if c.section == section]
        if not rows:
            continue
        print(section)
        for check in rows:
            print(MARKS[check.level] + check.text)
    failed = problems(checks)
    print("\nAll good." if not failed else f"\n{failed} problem(s) to fix.")
    return 1 if failed else 0


MARKS = {"ok": "  ok   ", "fail": "  FAIL ", "note": "  note "}


def cmd_smoke(args: argparse.Namespace) -> int:
    """Load every configured model and run it once on a demo page."""
    from .smoke import STAGES, replies_path, run_smoke

    cfg = _config(args)
    if args.lang:
        cfg.pipeline.source_lang = args.lang
    only = [s.strip() for s in args.only.split(",") if s.strip()] if args.only else None
    report = Path(cfg.work_dir) / "smoke_report.json"
    print(f"Smoke test ({', '.join(only or STAGES)}): each model loads, runs once, unloads.")
    checks = run_smoke(
        cfg, only, report_path=report, on_check=lambda c: print(MARKS[c.level] + c.text)
    )
    failed = sum(1 for c in checks if c.level == "fail")
    print(f"\n{'All good.' if not failed else f'{failed} problem(s).'} Report: {report}")
    if replies_path(report).exists():
        print(f"LLM replies: {replies_path(report)}")
    return 1 if failed else 0


def cmd_ablate(args: argparse.Namespace) -> int:
    """Run a chapter under every preset, pinned to one memory snapshot, and tabulate."""
    from .ablate import run_ablation

    cfg = _config(args)
    presets = [p.strip() for p in args.presets.split(",") if p.strip()] if args.presets else None
    try:
        summary = run_ablation(
            cfg,
            args.series,
            args.chapter,
            args.input,
            presets=presets,
            snapshot=args.snapshot,
            judge=args.judge,
            neural=args.neural,
            force=args.force,
        )
    except (ValueError, FileNotFoundError, KeyError) as exc:
        print(exc.args[0] if exc.args else exc)
        return 1
    print("\n" + summary["markdown"])
    print("Written: " + ", ".join(summary["paths"]))
    return 1 if any(r["status"] == "failed" for r in summary["runs"]) else 0


def cmd_b0(args: argparse.Namespace) -> int:
    """B0 baseline: manga-image-translator on the chapter, imported as `<chapter>-b0`."""
    from .b0 import SUFFIX, B0Error, run_b0

    cfg = _config(args)
    name = f"{args.chapter}{SUFFIX}"
    try:
        report = run_b0(cfg, args.series, name, args.input, force=args.force)
    except (B0Error, FileNotFoundError) as exc:
        print(exc.args[0] if exc.args else exc)
        return 1
    ws = Workspace(cfg.work_dir, args.series, name)
    print(
        f"\nDone: {report['pages']} pages, {report['blocks']} lines "
        f"({report['seconds']} s). Pages: {ws.root / 'typeset'}"
    )
    print(
        f'Compare: scanlate judge --series "{args.series}" --chapter "{name}" --vs "{args.chapter}"'
    )
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """Two runs of one chapter side by side (made for the Test 3 rerun)."""
    from .eval.compare import compare_runs, to_markdown

    watch = [w.strip() for w in (args.watch or "").split(",") if w.strip()]
    try:
        result = compare_runs(args.old, args.new, watch)
    except FileNotFoundError as exc:
        print(exc.args[0] if exc.args else exc)
        return 1
    text = to_markdown(result)
    out = Path(args.out) if args.out else Path(args.new) / "compare.md"
    out.write_text(text, encoding="utf-8")
    old, new = result["summary"]["old"], result["summary"]["new"]
    for key in ("typeset_lines", "tickets", "open_tickets", "qc_rounds", "closed"):
        print(f"{key.replace('_', ' '):<15} {str(old[key]):>8} -> {new[key]}")
    print(f"{len(result['changed'])} line(s) changed. Full comparison: {out}")
    return 0


def cmd_modes(args: argparse.Namespace) -> int:
    """List the mode profiles: ready ones can run, planned ones say what is missing."""
    from .modes import load_modes

    for profile in load_modes(modes_dir(args.config)).values():
        print(f"{profile.name:<9} {profile.status:<8} {profile.description}")
        for item in profile.todo:
            print(f"{'':<18} to do: {item}")
    return 0


def cmd_gui(args: argparse.Namespace) -> int:
    from .gui import launch

    launch(args.config)
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    """The Gradio app. --add-login / --remove-login manage the logins that --lan needs."""
    from .web import access

    if args.add_login:
        import getpass

        password = getpass.getpass(f"Password for {args.add_login}: ")
        if getpass.getpass("Again: ") != password:
            print("The two passwords differ; nothing changed.")
            return 1
        try:
            path = access.add_login(args.add_login, password)
        except ValueError as exc:
            print(exc)
            return 1
        print(f"Login {args.add_login} saved in {path} (a salted hash, not the password).")
        return 0
    if args.remove_login:
        removed = access.remove_login(args.remove_login)
        print(f"Removed {args.remove_login}." if removed else f"No login {args.remove_login}.")
        return 0 if removed else 1
    from .ui import launch

    try:
        launch(args.config, lan=args.lan, port=args.port)
    except access.AccessError as exc:
        print(exc)
        return 1
    return 0


def _at_least(kind: type, low: float, high: float | None = None):
    """An argparse type: a number of `kind` from `low` (to `high`)."""

    def parse(text: str):
        try:
            value = kind(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not a number: {text}") from None
        if value < low or (high is not None and value > high):
            limit = f"from {low} to {high}" if high is not None else f"{low} or more"
            raise argparse.ArgumentTypeError(f"{text}: use {limit}")
        return value

    return parse


def run_option_flags(p: argparse.ArgumentParser, saved: bool = True) -> None:
    """The run options (run_options.py). Not given: the config's values."""
    if saved:
        title = (
            "run options (default: the config's values); saved with the chapter, so "
            "--continue and resume use them again"
        )
    else:
        title = "run options (default: the ones the run was started with)"
    g = p.add_argument_group(title)
    g.add_argument(
        "--temperature",
        type=_at_least(float, 0.0, 2.0),
        metavar="T",
        help="the translator's sampling temperature (proofreading and closing too; QC keeps "
        "its own)",
    )
    g.add_argument(
        "--thinking",
        choices=["on", "off"],
        help="let every LLM think before it answers (slower, and uses more of max_tokens)",
    )
    g.add_argument(
        "--max-qc-rounds",
        type=_at_least(int, 0),
        metavar="N",
        help="QC fix rounds before the review pause",
    )
    g.add_argument("--review", choices=REVIEW_POLICIES, help="when the run pauses for a person")
    g.add_argument(
        "--sfx",
        choices=SFX_MODES,
        help="subtitle: a small English sound word beside each sound effect (phase 7)",
    )
    g.add_argument(
        "--context-length",
        type=_at_least(int, 0),
        metavar="TOKENS",
        help="stop if a model was loaded with a smaller context window. The server sets it, "
        "not the request: OLLAMA_CONTEXT_LENGTH for Ollama, -c for llama-server",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="scanlate", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser, series: bool = True, chapter: bool = True) -> None:
        p.add_argument("--config", help="YAML config (default: config/pipeline.yaml)")
        p.add_argument("--work-dir", help="override work_dir from the config")
        p.add_argument("--fake", action="store_true", help="no GPU: fake models, classical vision")
        p.add_argument(
            "--translator", help="a name from translators: in the config (QC uses another family)"
        )
        p.add_argument("--mode", help="mode profile (default: the series' mode, else manga)")
        p.add_argument(
            "--source-lang",
            help="source language code for multi-direction modes (e.g. en or ms in comic mode)",
        )
        p.add_argument(
            "--target-lang",
            help="target language code for multi-direction modes (e.g. ms or en in comic mode)",
        )
        if series:
            p.add_argument("--series", required=True)
        if chapter:
            p.add_argument("--chapter", required=True)

    p = sub.add_parser("run", help="translate a chapter folder of raw pages")
    common(p)
    p.add_argument("--input", required=True, help="folder of raw page images, or a .cbz/.zip")
    p.add_argument("--preset", choices=sorted(PRESETS), help="baseline or ablation switch set")
    p.add_argument(
        "--memory-db",
        help="pin this chapter to a memory snapshot (work/<series>/snapshots/after_<ch>.sqlite)",
    )
    p.add_argument(
        "--continue",
        dest="continue_run",
        action="store_true",
        help="continue a crashed run from its last checkpoint",
    )
    run_option_flags(p)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("queue", help="run a folder of chapters (CBZ files or folders) in order")
    common(p, chapter=False)
    p.add_argument("--input", help="folder of .cbz/.zip files or chapter folders")
    p.add_argument("--plan", help="a plan written by --save-plan (fixed numbers, pages to skip)")
    p.add_argument("--list", action="store_true", help="show the chapters and stop")
    p.add_argument("--save-plan", metavar="PLAN.json", help="write the chapter list and stop")
    p.add_argument("--preset", choices=sorted(PRESETS), help="baseline or ablation switch set")
    p.add_argument("--stop-at-pause", action="store_true", help="stop at the first review pause")
    p.add_argument("--rerun", action="store_true", help="run chapters that closed before again")
    run_option_flags(p)
    p.set_defaults(func=cmd_queue)

    p = sub.add_parser("context", help="context test: chapters with and without series memory")
    common(p, chapter=False)
    p.add_argument("--input", help="folder of 3 to 5 consecutive chapters (.cbz or folders)")
    p.add_argument("--plan", help="a queue plan (fixed numbers, pages to skip)")
    p.add_argument("--seed", metavar="FILE.csv", help="glossary CSV: adds the seeded condition")
    p.add_argument("--conditions", help="comma list of memory, no_memory, seeded")
    p.add_argument("--force", action="store_true", help="start every condition again, empty")
    p.set_defaults(func=cmd_context)

    p = sub.add_parser("cbz", help="pack finished chapters as CBZ files for a comic reader")
    common(p, chapter=False)
    p.add_argument("--chapter", action="append", required=True, help="repeatable, in order")
    p.add_argument("--one-file", action="store_true", help="all chapters in one volume file")
    p.add_argument("--volume", help="volume number (needed with --one-file)")
    p.add_argument("--draft", action="store_true", help="export a chapter not yet approved")
    p.add_argument("--out", help="folder for the files (default work/<series>/export)")
    p.add_argument("--name", help='file name template, e.g. "{series} - Ch.{chapter} [{lang}]"')
    p.add_argument("--format", choices=["png", "jpeg", "webp"], help="page image format")
    p.add_argument("--quality", type=int, help="JPEG/WebP quality (default 90)")
    p.add_argument("--no-credits", action="store_true", help="leave out the credits page")
    p.add_argument(
        "--no-tl-notes", action="store_true", help="leave out the translator's notes pages"
    )
    p.set_defaults(func=cmd_cbz)

    p = sub.add_parser("resume", help="answer a human-review pause (approve or edit)")
    common(p)
    p.add_argument("--edits", help='JSON file: {"p001": {"b02": "new text"}}')
    p.add_argument(
        "--preset", choices=sorted(PRESETS), help="default: the preset the run was started with"
    )
    run_option_flags(p, saved=False)
    p.set_defaults(func=cmd_resume)

    p = sub.add_parser("demo", help="run the whole pipeline on synthetic pages, no GPU needed")
    p.add_argument("--out", default="demo_out")
    p.add_argument("--lang", choices=["ja", "ko"], default="ja", help="source language")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("glossary", help="show the series glossary, or lock a term")
    common(p, chapter=False)
    p.add_argument("--lock", metavar="TERM=TRANSLATION")
    p.add_argument(
        "--import",
        dest="import_csv",
        metavar="FILE.csv",
        help="lock the terms in a CSV (columns term, translation; optional type, note, status)",
    )
    p.add_argument("--export", dest="export_csv", metavar="FILE.csv", help="write terms to CSV")
    p.set_defaults(func=cmd_glossary)

    p = sub.add_parser("characters", help="list the series' characters, or correct one")
    common(p, chapter=False)
    p.add_argument("--set", metavar="NAME", help="change this character (added if missing)")
    p.add_argument(
        "--rename", metavar="NEW_NAME", help="with --set: new name; an existing one is merged"
    )
    p.add_argument("--source-name", help='with --set: name as written in the source ("" clears)')
    p.add_argument("--speech-style", help='with --set: how they talk ("" clears)')
    p.add_argument("--notes", help='with --set: role and relationships ("" clears)')
    p.add_argument("--delete", metavar="NAME", action="append", default=[], help="repeatable")
    p.set_defaults(func=cmd_characters)

    p = sub.add_parser("export", help="write a chapter's lines to JSONL")
    common(p)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("score", help="chrF++ against references, or summarise A/B votes")
    p.add_argument("--hyp", help="hypotheses: exported .jsonl or a text file")
    p.add_argument("--ref", help="references: text file, one segment per line")
    p.add_argument("--ab", help="votes CSV from the UI's blind A/B tab")
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("judge", help="LLM judge (third model family): score or compare runs")
    common(p)
    p.add_argument("--vs", metavar="CHAPTER", help="compare with another run of the chapter")
    p.add_argument("--no-image", action="store_true", help="do not show the judge the page")
    p.set_defaults(func=cmd_judge)

    p = sub.add_parser("mantra", help="OpenMantra: export a book as raws, or score a run")
    p.add_argument("--annotation", required=True, help="OpenMantra annotation.json")
    p.add_argument("--book", help="book_title in the annotation")
    p.add_argument("--list", action="store_true", help="list the books")
    p.add_argument("--export", metavar="DIR", help="write the book's raw pages here")
    p.add_argument("--no-truth", action="store_true", help="no .truth.json OCR sidecars")
    p.add_argument("--series", help="score this series' run against the book")
    p.add_argument("--chapter")
    p.add_argument("--config")
    p.add_argument("--work-dir")
    p.add_argument("--fake", action="store_true", help=argparse.SUPPRESS)
    p.set_defaults(func=cmd_mantra)

    p = sub.add_parser("neural", help="xCOMET and MetricX-24 scores for a run (GPU)")
    common(p)
    p.add_argument("--metrics", help="comma-separated: xcomet,metricx (default: both)")
    p.add_argument(
        "--ref",
        action="store_true",
        help="score against OpenMantra references (run `scanlate mantra` on the run first)",
    )
    p.add_argument(
        "--vs", metavar="CHAPTERS", help="also score these runs (comma-separated), same models"
    )
    p.set_defaults(func=cmd_neural)

    p = sub.add_parser("doctor", help="check models, servers and fonts before a real run")
    common(p, series=False, chapter=False)
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("smoke", help="load each configured model and run it once on a demo page")
    common(p, series=False, chapter=False)
    p.add_argument(
        "--only", help="comma-separated stages: detector,panels,ocr,inpainter,upscaler,llm"
    )
    p.add_argument("--lang", choices=["ja", "ko"], help="demo page language (default: source_lang)")
    p.set_defaults(func=cmd_smoke)

    p = sub.add_parser("ablate", help="run a chapter under every preset on one memory snapshot")
    common(p)
    p.add_argument("--input", required=True, help="folder with the raw page images")
    p.add_argument(
        "--presets",
        help="comma-separated (default: full,b1,no_memory,no_image,...; add b0 and bmt for "
        "the baselines)",
    )
    p.add_argument(
        "--snapshot", help="memory snapshot to pin every run to (default: copy the live memory)"
    )
    p.add_argument("--judge", action="store_true", help="also score each run with the LLM judge")
    p.add_argument(
        "--neural", action="store_true", help="also score each run with xCOMET and MetricX (QE)"
    )
    p.add_argument("--force", action="store_true", help="redo presets that already finished")
    p.set_defaults(func=cmd_ablate)

    p = sub.add_parser("b0", help="B0 baseline: manga-image-translator on a chapter folder")
    common(p)
    p.add_argument("--input", required=True, help="folder with the raw page images")
    p.add_argument("--force", action="store_true", help="run again even if it finished")
    p.set_defaults(func=cmd_b0)

    p = sub.add_parser("compare", help="compare two runs of a chapter (e.g. Test 3 and its rerun)")
    p.add_argument("old", help="the earlier run's chapter folder, e.g. work/Gachia_test3/1")
    p.add_argument("new", help="the new run's chapter folder, e.g. work/Gachia/1")
    p.add_argument("--watch", help="lines to show in full: p005,p012/b03 (page or page/block)")
    p.add_argument("--out", help="markdown file (default: compare.md in the new run's folder)")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("modes", help="list the modes (manga is ready; others are planned)")
    p.add_argument("--config")
    p.set_defaults(func=cmd_modes)

    p = sub.add_parser("gui", help="open the desktop app (Tkinter)")
    p.add_argument("--config")
    p.set_defaults(func=cmd_gui)

    p = sub.add_parser("ui", help="open the Gradio app (browser)")
    p.add_argument("--config")
    p.add_argument(
        "--lan",
        action="store_true",
        help="listen on the local network (the laptop), behind a login; never a public link",
    )
    p.add_argument("--port", type=int, help="port (default 7860)")
    p.add_argument("--add-login", metavar="NAME", help="add a login for --lan (asks the password)")
    p.add_argument("--remove-login", metavar="NAME", help="remove a login")
    p.set_defaults(func=cmd_ui)
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to a legacy code page
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (ModeError, SeriesModeError) as exc:  # a planned mode, or not the series' mode
        print(exc.args[0] if exc.args else exc)
        return 1
    except KeyError as exc:  # an unknown translator or role named on the command line
        if not exc.args or not isinstance(exc.args[0], str) or " " not in exc.args[0]:
            raise
        print(exc.args[0])
        return 1


if __name__ == "__main__":
    sys.exit(main())
