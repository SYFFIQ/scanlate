"""Smoke test: load every configured model and run it once on a demo page.

`scanlate doctor` checks that things are installed; this checks that they work. Each
stage loads one model, runs it on a page drawn by the demo (so the expected answer is
known), reports pass or fail with timings, and frees it before the next stage, the same
way a chapter run would. A failing stage does not stop the others, so one run lists every
adapter that needs fixing. It takes minutes, where a real chapter takes much longer.

Stages: detector, panels, ocr, inpainter, upscaler, llm (each pipeline role once, with its
real prompt and schema). `scanlate smoke --only ocr,llm` runs a subset.
"""

from __future__ import annotations

import json
import tempfile
import time
import traceback
from collections.abc import Callable
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np

from . import prompts
from .config import Config, resolve_models
from .doctor import Check
from .router import ChatResult, Router, build_router
from .schema import BBox, JudgeOut, ProofOut, QCOut, SummaryOut, TranslationOut
from .vision import build_detector, build_inpainter, build_ocr, build_panel_detector
from .vision.upscale import target_size

SECTION = "Smoke test"
STAGES = ("detector", "panels", "ocr", "inpainter", "upscaler", "llm")
LLM_ROLES = ("translator", "proofreader", "qc", "director", "judge")


class Sample:
    """A demo page on disk (with its ground-truth sidecar) in the source language."""

    def __init__(self, folder: Path, lang: str):
        from .demo import TRANSLATIONS, make_page

        self.lang = lang
        self.image, self.truth = make_page(0, lang="ko" if lang == "ko" else "ja")
        self.path = folder / "smoke_page.png"
        self.image.save(self.path)
        self.path.with_suffix(".truth.json").write_text(
            json.dumps(self.truth, ensure_ascii=False), encoding="utf-8"
        )
        self.boxes = [BBox(**item["bbox"]) for item in self.truth]
        self.texts = [str(item["text"]) for item in self.truth]
        self.english = [TRANSLATIONS[t] for t in self.texts]
        self.ids = [f"b{i + 1:02d}" for i in range(len(self.texts))]


def _seconds(start: float) -> str:
    return f"{time.perf_counter() - start:.1f}s"


def stage_detector(cfg: Config, sample: Sample, _: Router) -> Check:
    start = time.perf_counter()
    detector = build_detector(cfg)
    loaded = _seconds(start)
    try:
        start = time.perf_counter()
        dets = detector.detect(sample.image)
        ran = _seconds(start)
    finally:
        detector.close()
    texts = [d for d in dets if d.label != "bubble"]
    found = sum(
        1
        for box in sample.boxes
        if any(d.bbox.intersection(box) > 0.3 * d.bbox.area for d in texts)
    )
    ok = found >= (len(sample.boxes) + 1) // 2
    return Check(
        SECTION,
        "ok" if ok else "fail",
        f"detector ({cfg.vision.detector}): text found in {found}/{len(sample.boxes)} demo "
        f"bubbles ({len(texts)} text, {len(dets) - len(texts)} bubble boxes); "
        f"loaded in {loaded}, ran in {ran}",
    )


def stage_panels(cfg: Config, sample: Sample, _: Router) -> Check:
    finder = build_panel_detector(cfg)
    if finder is None:
        return Check(SECTION, "note", "panels: off (vision.reading_order: rows)")
    try:
        panels = finder.detect_panels(sample.image, rtl=sample.lang in ("ja", "zh"))
    finally:
        finder.close()
    return Check(
        SECTION, "ok" if len(panels) == 3 else "fail", f"panels: {len(panels)}/3 demo panels found"
    )


def stage_ocr(cfg: Config, sample: Sample, router: Router) -> Check:
    if sample.lang not in ("ja", "ko"):
        return Check(SECTION, "note", f"ocr: no demo page in '{sample.lang}', skipped")
    start = time.perf_counter()
    ocr = build_ocr(cfg, router)
    loaded = _seconds(start)
    scores: list[float] = []
    example = ""
    try:
        start = time.perf_counter()
        for box, truth in zip(sample.boxes, sample.texts, strict=True):
            text = ocr.read(sample.image, box, source=sample.path).text
            scores.append(SequenceMatcher(None, text, truth).ratio())
            example = example or text
        ran = _seconds(start)
    finally:
        ocr.close()
    mean = sum(scores) / len(scores)
    return Check(
        SECTION,
        "ok" if mean >= 0.6 else "fail",
        f"ocr ({cfg.vision.ocr}): {mean:.0%} character match over {len(scores)} lines, "
        f"first read '{example}'; loaded in {loaded}, ran in {ran}",
    )


def stage_inpainter(cfg: Config, sample: Sample, _: Router) -> Check:
    image = np.asarray(sample.image.convert("RGB")).copy()
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    for box in sample.boxes:
        inner = box.shrink(0.6)
        mask[inner.y1 : inner.y2, inner.x1 : inner.x2] = 255
    dark_before = int(((image.max(axis=2) < 100) & (mask > 0)).sum())
    start = time.perf_counter()
    inpainter = build_inpainter(cfg)
    loaded = _seconds(start)
    try:
        start = time.perf_counter()
        out = inpainter.inpaint(image, mask)
        ran = _seconds(start)
    finally:
        inpainter.close()
    if out.shape != image.shape:
        return Check(SECTION, "fail", f"inpainter: output shape {out.shape} != {image.shape}")
    dark_after = int(((out.max(axis=2) < 100) & (mask > 0)).sum())
    removed = 1 - dark_after / max(1, dark_before)
    return Check(
        SECTION,
        "ok" if removed >= 0.8 else "fail",
        f"inpainter ({cfg.vision.inpainter}): removed {removed:.0%} of the text pixels; "
        f"loaded in {loaded}, ran in {ran}",
    )


def stage_upscaler(cfg: Config, sample: Sample, _: Router) -> Check:
    if cfg.vision.upscale == "none":
        return Check(SECTION, "note", "upscaler: off (vision.upscale: none)")
    from .vision import build_upscaler

    small = sample.image.resize((sample.image.width // 2, sample.image.height // 2))
    size = target_size(small.size, sample.image.width, cfg.vision.upscale_max_factor)
    start = time.perf_counter()
    upscaler = build_upscaler(cfg)
    assert upscaler is not None
    loaded = _seconds(start)
    try:
        start = time.perf_counter()
        out = upscaler.upscale(small, size)
        ran = _seconds(start)
    finally:
        upscaler.close()
    return Check(
        SECTION,
        "ok" if out.size == size else "fail",
        f"upscaler ({cfg.vision.upscale}): {small.size} -> {out.size}, wanted {size}; "
        f"loaded in {loaded}, ran in {ran}",
    )


# ---- LLM roles ---------------------------------------------------------------------------


def _llm_probe(role: str, sample: Sample) -> dict[str, Any]:
    """System prompt, user prompt, schema and payload for one role, as its agent builds it."""
    src, tgt = prompts.lang(sample.lang), prompts.lang("en")
    notes = prompts.source_notes(sample.lang)
    pairs = list(zip(sample.ids, sample.texts, sample.english, strict=True))
    if role == "translator":
        lines = [{"id": i, "kind": "dialogue", "budget": 40, "text": s} for i, s, _ in pairs]
        return {
            "system": prompts.TRANSLATOR_SYSTEM.format(src=src, tgt=tgt) + notes,
            "user": "PAGE 1 LINES (reading order)\n" + prompts.format_lines(lines),
            "schema": TranslationOut,
            "payload": {"mode": "translate", "lines": lines, "locked": []},
            "image": True,
        }
    if role == "proofreader":
        lines = [
            {"id": i, "source": s, "text": e, "budget": 60, "length": len(e)} for i, s, e in pairs
        ]
        script = "\n".join(
            f"{i} [budget 60 chars]\n    source: {s}\n    draft: {e}" for i, s, e in pairs
        )
        return {
            "system": prompts.PROOFREADER_SYSTEM.format(tgt=tgt),
            "user": "PAGE DRAFT\n" + script,
            "schema": ProofOut,
            "payload": {"mode": "proofread", "lines": lines},
            "image": False,
        }
    script = "\n".join(f"{i}\n    source: {s}\n    translation: {e}" for i, s, e in pairs)
    lines = [{"id": i, "source": s, "translation": e} for i, s, e in pairs]
    if role == "qc":
        return {
            "system": prompts.QC_SYSTEM.format(src=src, tgt=tgt) + notes,
            "user": "PAGE SCRIPT (reading order)\n" + script,
            "schema": QCOut,
            "payload": {"mode": "qc", "lines": lines, "locked": [], "round": 0},
            "image": True,
        }
    if role == "judge":
        return {
            "system": prompts.JUDGE_SYSTEM.format(src=src, tgt=tgt),
            "user": "PAGE SCRIPT (reading order)\n" + script,
            "schema": JudgeOut,
            "payload": {"mode": "judge", "lines": lines},
            "image": True,
        }
    rows = "\n".join(f"  {e}   [{s}]" for _, s, e in pairs)
    return {
        "system": prompts.DIRECTOR_SYSTEM.format(src=src, tgt=tgt),
        "user": f"CHAPTER 1 SCRIPT\nPage 1\n{rows}",
        "schema": SummaryOut,
        "payload": {"mode": "summary", "chapter": "1", "lines": len(pairs)},
        "image": False,
    }


def _judge_reply(role: str, parsed: Any, sample: Sample) -> tuple[bool, str]:
    """(passed, short description) for a role's parsed reply."""
    if isinstance(parsed, TranslationOut):
        got = {line.id: line.translation for line in parsed.lines if line.translation.strip()}
        missing = [i for i in sample.ids if i not in got]
        from .agents.qc import has_source_script

        leftover = [i for i, t in got.items() if has_source_script(t, sample.lang)]
        first = got.get(sample.ids[0], "")
        ok = not missing and not leftover
        return (
            ok,
            f"{len(got)}/{len(sample.ids)} lines, untranslated {len(leftover)}, e.g. '{first}'",
        )
    if isinstance(parsed, ProofOut):
        got = {line.id for line in parsed.lines}
        return set(sample.ids) <= got, f"{len(got)}/{len(sample.ids)} lines returned"
    if isinstance(parsed, QCOut):
        return True, f"{len(parsed.issues)} issue(s) raised on a clean page"
    if isinstance(parsed, JudgeOut):
        got = {line.id for line in parsed.lines}
        return set(sample.ids) <= got, f"{len(got)}/{len(sample.ids)} lines scored"
    if isinstance(parsed, SummaryOut):
        return bool(parsed.summary.strip()), f"summary of {len(parsed.summary)} chars, " + (
            f"{len(parsed.characters)} character(s)"
        )
    return False, f"unexpected reply for {role}"


def stage_llm(cfg: Config, sample: Sample, router: Router) -> list[Check]:
    checks: list[Check] = []
    for role in LLM_ROLES:
        try:
            spec = cfg.model_for(role)
        except KeyError:
            if role == "judge":
                checks.append(
                    Check(SECTION, "note", "judge: no models.judge (only for evaluation)")
                )
                continue
            checks.append(Check(SECTION, "fail", f"{role}: no model configured"))
            continue
        probe = _llm_probe(role, sample)
        try:
            result: ChatResult = router.chat(
                role,
                probe["system"],
                probe["user"],
                images=[sample.path] if probe["image"] else [],
                schema=probe["schema"],
                payload=probe["payload"],
                tag="smoke",
            )
        except Exception as exc:  # report and carry on with the next role
            checks.append(Check(SECTION, "fail", f"{role} ({spec.model}): {_describe(exc)}"))
            continue
        ok, what = _judge_reply(role, result.parsed, sample)
        vision = " with the page image" if probe["image"] and spec.vision else ""
        checks.append(
            Check(
                SECTION,
                "ok" if ok else "fail",
                f"{role} ({spec.model}{vision}): {what}; {result.latency_s:.1f}s, "
                f"{result.prompt_tokens}+{result.completion_tokens} tokens",
                # The whole exchange, so a false QC ticket on the clean demo page (Test 3
                # saw 4) can be read in the report instead of guessed at.
                detail={
                    "role": role,
                    "model": spec.model,
                    "system": probe["system"],
                    "user": probe["user"],
                    "image": bool(probe["image"] and spec.vision),
                    "reply": result.text,
                    "parsed": result.parsed.model_dump() if result.parsed is not None else None,
                },
            )
        )
    router.unload_all()
    return checks


def _where(exc: BaseException) -> str:
    """' (at file.py:line)' for the deepest frame in this package, where a fix would go."""
    frames = [
        f for f in traceback.extract_tb(exc.__traceback__) if "scanlation" in Path(f.filename).parts
    ]
    if not frames:
        return ""
    frame = frames[-1]
    return f" (at {Path(frame.filename).parent.name}/{Path(frame.filename).name}:{frame.lineno})"


def _describe(exc: BaseException) -> str:
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    return f"{type(exc).__name__}: {text[:300]}" if text else type(exc).__name__


StageFn = Callable[[Config, Sample, Router], "Check | list[Check]"]
STAGE_FNS: dict[str, StageFn] = {
    "detector": stage_detector,
    "panels": stage_panels,
    "ocr": stage_ocr,
    "inpainter": stage_inpainter,
    "upscaler": stage_upscaler,
    "llm": stage_llm,
}


def replies_path(report_path: Path) -> Path:
    return report_path.with_name(report_path.stem + "_replies.md")


def write_replies(checks: list[Check], path: Path) -> Path | None:
    """Every LLM exchange of the smoke test as one readable file: prompt, raw reply and
    the parsed result for each role. Nothing is written when no LLM stage ran."""
    exchanges = [c.detail for c in checks if c.detail and "reply" in c.detail]
    if not exchanges:
        return None
    parts = ["# Smoke test: LLM replies", ""]
    for item in exchanges:
        image = " (with the demo page image)" if item.get("image") else ""
        parts += [
            f"## {item['role']}: {item['model']}{image}",
            "",
            "### System prompt",
            "",
            "```text",
            item["system"],
            "```",
            "",
            "### User prompt",
            "",
            "```text",
            item["user"],
            "```",
            "",
            "### Reply",
            "",
            "```json",
            item["reply"],
            "```",
            "",
        ]
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def run_smoke(
    cfg: Config,
    only: list[str] | None = None,
    *,
    router: Router | None = None,
    report_path: Path | None = None,
    on_check: Callable[[Check], None] | None = None,
) -> list[Check]:
    """Run the smoke stages in order. Returns every check; writes them as JSON to
    report_path (with the time and the models used) when given."""
    cfg = resolve_models(cfg)  # the translator choice and the QC rule, as a run would
    stages = [s for s in STAGES if not only or s in only]
    unknown = sorted(set(only or []) - set(STAGES))
    checks: list[Check] = [
        Check(SECTION, "fail", f"unknown stage '{name}' (stages: {', '.join(STAGES)})")
        for name in unknown
    ]
    if on_check is not None:
        for check in checks:
            on_check(check)
    with tempfile.TemporaryDirectory(prefix="scanlate_smoke_") as tmp:
        folder = Path(tmp)
        sample = Sample(folder, cfg.pipeline.source_lang)
        if router is None:  # no connection is made until a stage sends a request
            router = build_router(cfg, folder / "smoke_calls.jsonl")
        for name in stages:
            try:
                out = STAGE_FNS[name](cfg, sample, router)
            except Exception as exc:  # a broken adapter: record it, test the rest
                out = Check(SECTION, "fail", f"{name}: {_describe(exc)}{_where(exc)}")
            for check in out if isinstance(out, list) else [out]:
                checks.append(check)
                if on_check is not None:
                    on_check(check)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        write_replies(checks, replies_path(report_path))
        report_path.write_text(
            json.dumps(
                {
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "source_lang": cfg.pipeline.source_lang,
                    "vision": cfg.vision.model_dump(),
                    "models": {k: v.model_dump() for k, v in cfg.models.items()},
                    "checks": [c.__dict__ for c in checks],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    return checks
