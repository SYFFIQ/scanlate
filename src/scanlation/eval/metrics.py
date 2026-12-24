"""Evaluation metrics from the FYP plan that need no GPU.

- chrF++ against reference translations (sacrebleu)
- name consistency: share of locked-term occurrences rendered in their locked form
- overflow and leftover-text rates, tickets, time and tokens: read from chapter_report.json
- blind A/B study: win rates and Krippendorff's alpha (nominal)

xCOMET and MetricX-24 are in `neural.py`, the LLM judge in `judge.py`.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from collections.abc import Hashable, Sequence
from pathlib import Path

from ..memory import SeriesMemory
from ..workspace import Workspace


def chrf_pp(hypotheses: Sequence[str], references: Sequence[str]) -> float:
    """Corpus chrF++ (character 6-grams plus word bigrams)."""
    from sacrebleu.metrics.chrf import CHRF

    if len(hypotheses) != len(references):
        raise ValueError(f"{len(hypotheses)} hypotheses but {len(references)} references")
    return float(CHRF(word_order=2).corpus_score(list(hypotheses), [list(references)]).score)


def read_segments(path: str | Path) -> list[str]:
    """One segment per line. A .jsonl file from `scanlate export` gives its translations."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    if path.suffix == ".jsonl":
        return [json.loads(line)["translation"] for line in lines if line.strip()]
    return lines


def score_files(hyp_path: str | Path, ref_path: str | Path) -> tuple[float, int]:
    """(chrF++, number of segments) for a hypothesis file against a reference file."""
    hyps = read_segments(hyp_path)
    refs = Path(ref_path).read_text(encoding="utf-8").splitlines()
    return chrf_pp(hyps, refs), len(hyps)


def name_consistency(memory: SeriesMemory) -> float | None:
    hits, total = memory.name_consistency()
    return hits / total if total else None


def export_lines(ws: Workspace) -> list[dict]:
    """Flat list of translated lines for scoring or for a spreadsheet."""
    rows = []
    for page in ws.pages():
        for block in page.ordered():
            rows.append(
                {
                    "chapter": page.chapter,
                    "page_id": page.page_id,
                    "block_id": block.id,
                    "source": block.source_text,
                    "draft": block.draft,
                    "translation": block.translation,
                    "typeset": block.render is not None,
                }
            )
    return rows


def load_report(ws: Workspace) -> dict:
    return json.loads(ws.report_path.read_text(encoding="utf-8"))


def krippendorff_alpha_nominal(units: Sequence[Sequence[Hashable | None]]) -> float:
    """Krippendorff's alpha for nominal labels. `units` holds one list of ratings per item
    (one entry per rater, None where a rater skipped the item)."""
    coincidence: dict[tuple[Hashable, Hashable], float] = defaultdict(float)
    for ratings in units:
        values = [r for r in ratings if r is not None]
        if len(values) < 2:
            continue
        weight = 1 / (len(values) - 1)
        for i, a in enumerate(values):
            for j, b in enumerate(values):
                if i != j:
                    coincidence[(a, b)] += weight
    totals: dict[Hashable, float] = defaultdict(float)
    for (a, _), value in coincidence.items():
        totals[a] += value
    n = sum(totals.values())
    if n <= 1:
        return math.nan
    observed = sum(v for (a, b), v in coincidence.items() if a != b) / n
    expected = sum(totals[a] * totals[b] for a in totals for b in totals if a != b) / (n * (n - 1))
    return 1.0 if expected == 0 else 1 - observed / expected


def ab_summary(votes_csv: str | Path) -> dict:
    """Summarise blind A/B votes written by the UI (columns: item, rater, winner)."""
    by_item: dict[str, dict[str, str]] = defaultdict(dict)
    wins: Counter[str] = Counter()
    with Path(votes_csv).open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            by_item[row["item"]][row["rater"]] = row["winner"]
            wins[row["winner"]] += 1
    raters = sorted({r for votes in by_item.values() for r in votes})
    units = [[votes.get(r) for r in raters] for votes in by_item.values()]
    total = sum(wins.values())
    return {
        "items": len(by_item),
        "raters": raters,
        "votes": total,
        "win_rate": {k: v / total for k, v in wins.items()} if total else {},
        "krippendorff_alpha": krippendorff_alpha_nominal(units),
    }
