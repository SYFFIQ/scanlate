"""LLM-as-judge evaluation with a third model family.

The translator (Qwen) and QC (Gemma) already shape the output, so neither should grade it:
models prefer their own family's text. The judge is a separate `judge` role in the config,
ideally from a third provider (for example Gemini through its OpenAI-compatible endpoint).

Two modes:
- direct assessment: every line of a chapter gets adequacy and fluency from 1 to 5
- pairwise: two runs of the same chapter (say "4" and "4-no_qc") are compared page by
  page. Each page is judged twice with the sides swapped; a win counts only if both
  orders agree, otherwise the page is a tie. This removes position bias from the result.

Judge calls go to `judge_calls.jsonl`, not `calls.jsonl`, so they do not count as
pipeline cost in the chapter report.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .. import prompts
from ..config import Config
from ..router import Router, build_router
from ..schema import JudgeOut, PageScript, PairOut
from ..workspace import Workspace, slug

ROLE = "judge"


@dataclass
class LineScore:
    page_id: str
    block_id: str
    adequacy: int
    fluency: int
    comment: str = ""


def judge_warnings(cfg: Config) -> list[str]:
    """Problems with the judge setup: missing, or the same model as a pipeline role."""
    try:
        judge = cfg.model_for(ROLE)
    except KeyError:
        return [
            "No 'judge' model in the config. Add models.judge (a third model family, "
            "for example Gemini; see config/pipeline.yaml)."
        ]
    if judge.provider == "fake":
        return []
    warnings = []
    for role in ("translator", "qc"):
        try:
            other = cfg.model_for(role)
        except KeyError:
            continue
        if (other.base_url, other.model) == (judge.base_url, judge.model):
            warnings.append(
                f"The judge is the same model as the {role} ({judge.model}): expect "
                "self-preference bias. Use a third model family."
            )
    return warnings


def build_judge_router(cfg: Config, ws: Workspace) -> Router:
    cfg.model_for(ROLE)  # KeyError with the role name if it is not configured
    return build_router(cfg, ws.root / "judge_calls.jsonl")


def _judged_blocks(page: PageScript) -> list[Any]:
    return [b for b in page.ordered() if not b.skip and b.source_text and b.translation]


def _image(ws: Workspace, page: PageScript, use_image: bool) -> list[Path]:
    """The typeset page if there is one (the reader's view), else the raw."""
    if not use_image:
        return []
    rel = page.images.get("typeset") or page.images.get("raw")
    return [ws.root / rel] if rel and (ws.root / rel).exists() else []


def judge_page(
    router: Router, ws: Workspace, page: PageScript, use_image: bool = True
) -> list[LineScore]:
    blocks = _judged_blocks(page)
    if not blocks:
        return []
    lines = [{"id": b.id, "source": b.source_text, "translation": b.translation} for b in blocks]
    script = "\n".join(
        f"{item['id']}\n    source: {item['source']}\n    translation: {item['translation']}"
        for item in lines
    )
    result = router.chat(
        ROLE,
        prompts.JUDGE_SYSTEM.format(
            src=prompts.lang(page.source_lang), tgt=prompts.lang(page.target_lang)
        ),
        "PAGE SCRIPT (reading order)\n" + script,
        images=_image(ws, page, use_image),
        schema=JudgeOut,
        payload={"mode": "judge", "lines": lines},
        tag=f"{page.page_id}:judge",
    )
    assert isinstance(result.parsed, JudgeOut)
    by_id = {line.id: line for line in result.parsed.lines}
    scores = []
    for block in blocks:
        line = by_id.get(block.id)
        if line is None:
            continue  # the judge skipped it: leave it out rather than invent a score
        scores.append(
            LineScore(page.page_id, block.id, line.adequacy, line.fluency, line.comment.strip())
        )
    return scores


def _mean(values: list[int]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def judge_chapter(router: Router, ws: Workspace, use_image: bool = True) -> dict[str, Any]:
    """Direct assessment of every line. Writes and returns `judge.json`."""
    scores: list[LineScore] = []
    pages = ws.pages()
    for page in pages:
        scores.extend(judge_page(router, ws, page, use_image))
    total = sum(len(_judged_blocks(p)) for p in pages)
    report = {
        "series": ws.series,
        "chapter": ws.chapter,
        "pages": len(pages),
        "lines": total,
        "scored": len(scores),
        "adequacy": _mean([s.adequacy for s in scores]),
        "fluency": _mean([s.fluency for s in scores]),
        "adequacy_hist": dict(sorted(Counter(s.adequacy for s in scores).items())),
        "fluency_hist": dict(sorted(Counter(s.fluency for s in scores).items())),
        "scores": [asdict(s) for s in scores],
    }
    (ws.root / "judge.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf-8")
    return report


# ---- pairwise ----------------------------------------------------------------------------


def _side(page: PageScript) -> str:
    return "\n".join(f"{b.id}: {b.translation}" for b in _judged_blocks(page))


def _ask_pair(
    router: Router,
    first: PageScript,
    second: PageScript,
    images: list[Path],
    tag: str,
) -> str:
    src, tgt = prompts.lang(first.source_lang), prompts.lang(first.target_lang)
    source = "\n".join(f"{b.id}: {b.source_text}" for b in _judged_blocks(first))
    user = (
        f"SOURCE ({src})\n{source}\n\n"
        f"TRANSLATION A\n{_side(first)}\n\n"
        f"TRANSLATION B\n{_side(second)}"
    )
    result = router.chat(
        ROLE,
        prompts.JUDGE_PAIR_SYSTEM.format(src=src, tgt=tgt),
        user,
        images=images,
        schema=PairOut,
        payload={
            "mode": "pair",
            "a": [b.translation for b in _judged_blocks(first)],
            "b": [b.translation for b in _judged_blocks(second)],
        },
        tag=tag,
    )
    assert isinstance(result.parsed, PairOut)
    return result.parsed.winner


def compare_page(
    router: Router, ws_a: Workspace, page_a: PageScript, page_b: PageScript, use_image: bool
) -> dict[str, Any]:
    """Judge one page twice (A first, then B first). Returns the verdict for the page."""
    images = _raw(ws_a, page_a) if use_image else []
    straight = _ask_pair(router, page_a, page_b, images, f"{page_a.page_id}:pair")
    swapped = _ask_pair(router, page_b, page_a, images, f"{page_a.page_id}:pair-swapped")
    unswapped = {"A": "B", "B": "A", "tie": "tie"}[swapped]  # back to A = run a
    if straight == unswapped:
        winner = {"A": "a", "B": "b", "tie": "tie"}[straight]
        consistent = True
    else:
        winner, consistent = "tie", False
    return {
        "page_id": page_a.page_id,
        "winner": winner,
        "consistent": consistent,
        "votes": [straight, unswapped],
    }


def _raw(ws: Workspace, page: PageScript) -> list[Path]:
    """Pairwise judging shows the raw page: the typeset pages differ between the runs."""
    rel = page.images.get("raw")
    return [ws.root / rel] if rel and (ws.root / rel).exists() else []


def compare_chapters(
    router: Router, ws_a: Workspace, ws_b: Workspace, use_image: bool = True
) -> dict[str, Any]:
    """Pairwise comparison of two runs, page by page (matched by page id).
    Writes and returns `judge_vs_<b>.json` in run a's folder."""
    pages_b = {p.page_id: p for p in ws_b.pages()}
    verdicts = []
    for page_a in ws_a.pages():
        page_b = pages_b.get(page_a.page_id)
        if page_b is None or not _judged_blocks(page_a) or not _judged_blocks(page_b):
            continue
        verdicts.append(compare_page(router, ws_a, page_a, page_b, use_image))
    wins = Counter(v["winner"] for v in verdicts)
    n = len(verdicts)
    report = {
        "series": ws_a.series,
        "a": ws_a.chapter,
        "b": ws_b.chapter,
        "pages": n,
        "wins": {"a": wins["a"], "b": wins["b"], "tie": wins["tie"]},
        "win_rate": {k: round(wins[k] / n, 3) for k in ("a", "b", "tie")} if n else {},
        "position_inconsistent": sum(1 for v in verdicts if not v["consistent"]),
        "per_page": verdicts,
    }
    out = ws_a.root / f"judge_vs_{slug(ws_b.chapter)}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf-8")
    return report
