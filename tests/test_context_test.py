"""Context test runner (Evaluation, G2): chapters with and without series memory. No GPU."""

from __future__ import annotations

from pathlib import Path

import pytest

from scanlation.chapter_queue import QueueItem
from scanlation.chapters import ChapterSource, find_chapters
from scanlation.config import Config
from scanlation.context_test import condition_series, measure, run_context_test
from scanlation.demo import write_sample_chapter
from scanlation.router import FakeRouter
from scanlation.schema import BBox, PageScript, TextBlock
from scanlation.workspace import Workspace

from .conftest import SERIES
from .test_chapter_queue import runner_for


@pytest.fixture
def chapters(tmp_path: Path) -> list[ChapterSource]:
    for name in ("Demo c1", "Demo c2"):
        write_sample_chapter(tmp_path / "Demo" / name)
    return find_chapters(tmp_path / "Demo")


def test_memory_and_no_memory_run_as_separate_series(
    cfg: Config, router: FakeRouter, chapters: list[ChapterSource]
):
    results = run_context_test(cfg, SERIES, chapters, runner=runner_for(router), log=lambda _: None)
    assert [r.condition for r in results] == ["memory", "no_memory"]
    for result in results:
        assert [(c.chapter, c.status) for c in result.chapters] == [
            ("1", "closed"),
            ("2", "closed"),
        ]
        assert all(c.uses and c.known for c in result.chapters)  # the demo names ユキ, アカネ
        assert all(c.consistency == 1.0 for c in result.chapters)  # scripted: one wording
    memory_ws = Workspace(cfg.work_dir, condition_series(SERIES, "memory"), "_")
    no_memory_ws = Workspace(cfg.work_dir, condition_series(SERIES, "no_memory"), "_")
    assert memory_ws.memory_db.exists()
    assert not no_memory_ws.memory_db.exists()  # every chapter started from an empty memory
    series_dir = Workspace(cfg.work_dir, SERIES, "_").series_dir
    table = (series_dir / "context_test.md").read_text(encoding="utf-8")
    assert "| memory | 1 | closed |" in table and "| no_memory | 2 | closed |" in table
    assert (series_dir / "context_test.json").exists()
    # run again: both conditions are kept, nothing reruns
    before = len(router.calls)
    run_context_test(cfg, SERIES, chapters, runner=runner_for(router), log=lambda _: None)
    assert len(router.calls) == before


def test_the_seeded_condition_starts_with_the_seed(
    cfg: Config, router: FakeRouter, chapters: list[ChapterSource], tmp_path: Path
):
    seed = tmp_path / "seed.csv"
    seed.write_text("term,translation,type\nアカネ,Akane,name\n", encoding="utf-8")
    with pytest.raises(ValueError, match="needs a glossary CSV"):
        run_context_test(cfg, SERIES, chapters, conditions=["seeded"], log=lambda _: None)
    with pytest.raises(ValueError, match="at least two"):
        run_context_test(cfg, SERIES, chapters[:1], log=lambda _: None)
    results = run_context_test(
        cfg,
        SERIES,
        chapters,
        seed_csv=seed,
        conditions=["seeded"],
        runner=runner_for(router),
        log=lambda _: None,
    )
    assert [c.status for c in results[0].chapters] == ["closed", "closed"]


def _line(i: int, source: str, translation: str) -> TextBlock:
    return TextBlock(
        id=f"b{i:02d}",
        order=i,
        bbox=BBox(x1=10, y1=10 * i, x2=50, y2=10 * i + 8),
        source_text=source,
        translation=translation,
    )


def test_consistency_is_the_share_of_uses_in_the_most_common_wording(cfg: Config, tmp_path: Path):
    seed = tmp_path / "seed.csv"
    seed.write_text("term,translation\nルド,Rudo\nルド,Ludo\n", encoding="utf-8")
    name = condition_series(SERIES, "no_memory")
    lines = {
        "1": [("ルド！", "Rudo!"), ("ルドだ", "It's Rudo"), ("ゴミ", "Trash")],
        "2": [("ルド！", "Ludo!"), ("おい、ルド", "Hey, you")],  # the second has no known wording
    }
    items = []
    for chapter, pairs in lines.items():
        ws = Workspace(cfg.work_dir, name, chapter)
        ws.save(
            PageScript(
                page_id="p001",
                series=name,
                chapter=chapter,
                index=0,
                blocks=[_line(i, s, t) for i, (s, t) in enumerate(pairs, start=1)],
            )
        )
        source = ChapterSource(path=tmp_path / f"c{chapter}", chapter=chapter)
        items.append(QueueItem(source, "closed", {"tickets_by_category": {"terminology": 1}}))
    [result] = measure(cfg, SERIES, {"no_memory": items}, seed)
    first, second = result.chapters
    assert (first.consistent, first.known, first.uses, first.consistency) == (2, 2, 2, 1.0)
    assert (second.consistent, second.known, second.uses, second.consistency) == (0, 1, 2, 0.0)
    assert first.terminology == 1
