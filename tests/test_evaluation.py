"""Phase 2: third-provider LLM judge and OpenMantra references."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from scanlation.cli import main
from scanlation.config import Config, ModelSpec, default_config
from scanlation.demo import PAGES, TRANSLATIONS, demo_router, make_page
from scanlation.eval.judge import (
    build_judge_router,
    compare_chapters,
    judge_chapter,
    judge_warnings,
)
from scanlation.eval.openmantra import (
    RefLine,
    RefPage,
    align,
    align_page,
    book_titles,
    export_raws,
    load_book,
    score_alignment,
)
from scanlation.graph import run_chapter
from scanlation.router import FakeCall, FakeRouter
from scanlation.schema import BBox, JudgeLine
from scanlation.workspace import Workspace

from .conftest import SERIES, make_deps


def run(cfg: Config, raws: Path, chapter: str = "1") -> Workspace:
    deps = make_deps(cfg, demo_router(), chapter)
    try:
        result = run_chapter(cfg, SERIES, chapter, str(raws), deps=deps)
        assert not result.waiting
        return deps.ws
    finally:
        deps.close()


# ---- judge -------------------------------------------------------------------------------


def test_judge_scores_every_line_and_logs_apart(cfg: Config, raws: Path):
    ws = run(cfg, raws)
    calls_before = ws.calls_log.read_text("utf-8") if ws.calls_log.exists() else ""
    router = build_judge_router(cfg, ws)
    report = judge_chapter(router, ws)
    assert (report["pages"], report["lines"], report["scored"]) == (2, 8, 8)
    assert report["adequacy"] == 5.0 and report["fluency"] == 5.0
    assert json.loads((ws.root / "judge.json").read_text("utf-8"))["scored"] == 8
    judge_log = (ws.root / "judge_calls.jsonl").read_text("utf-8").splitlines()
    assert len(judge_log) == 2  # one call per page
    assert (ws.calls_log.read_text("utf-8") if ws.calls_log.exists() else "") == calls_before


def test_judge_skips_lines_it_did_not_score(cfg: Config, raws: Path):
    ws = run(cfg, raws)

    def partial(call: FakeCall) -> dict:
        first = call.payload["lines"][0]["id"]
        return {"lines": [{"id": first, "adequacy": 2, "fluency": "4.4", "comment": "off"}]}

    report = judge_chapter(FakeRouter(handlers={"judge": partial}), ws)
    assert report["scored"] == 2 and report["lines"] == 8
    assert report["adequacy"] == 2.0 and report["fluency"] == 4.0


def test_judge_line_scores_are_clamped():
    assert JudgeLine(id="b01", adequacy=9, fluency=0).adequacy == 5
    assert JudgeLine(id="b01", adequacy=9, fluency=0).fluency == 1
    assert JudgeLine(id="b01", adequacy="good", fluency=None).adequacy == 3  # type: ignore[arg-type]


def test_pairwise_counts_only_position_consistent_wins(cfg: Config, raws: Path):
    ws_a = run(cfg, raws, "1")
    ws_b = run(cfg, raws, "1-worse")
    page = ws_b.load("p001")
    page.blocks[0].translation = "(untranslated)"
    ws_b.save(page)

    report = compare_chapters(demo_router(), ws_a, ws_b)
    assert report["pages"] == 2
    assert report["wins"] == {"a": 1, "b": 0, "tie": 1}  # p002 is identical in both runs
    assert report["position_inconsistent"] == 0
    assert (ws_a.root / "judge_vs_1-worse.json").exists()

    always_first = FakeRouter(handlers={"judge": lambda call: {"winner": "A", "reason": ""}})
    biased = compare_chapters(always_first, ws_a, ws_b)
    assert biased["wins"] == {"a": 0, "b": 0, "tie": 2}
    assert biased["position_inconsistent"] == 2
    assert always_first.count("judge") == 4  # every page judged in both orders


def test_judge_warnings():
    assert "No 'judge' model" in judge_warnings(default_config())[0]
    cfg = default_config()
    cfg.models["judge"] = cfg.models["translator"].model_copy()
    assert "self-preference" in judge_warnings(cfg)[0]
    cfg.models["judge"] = ModelSpec(base_url="https://example.invalid/v1", model="other")
    assert judge_warnings(cfg) == []


def test_cli_judge(cfg: Config, raws: Path, capsys: pytest.CaptureFixture[str]):
    run(cfg, raws, "1")
    run(cfg, raws, "1-again")
    common = ["--fake", "--work-dir", cfg.work_dir, "--series", SERIES]
    assert main(["judge", *common, "--chapter", "1"]) == 0
    assert "8/8 lines scored" in capsys.readouterr().out
    assert main(["judge", *common, "--chapter", "1", "--vs", "1-again"]) == 0
    assert "ties 2" in capsys.readouterr().out
    assert main(["judge", *common, "--chapter", "missing"]) == 1


def test_cli_judge_without_a_judge_model(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    config = tmp_path / "pipeline.yaml"
    config.write_text(f"work_dir: {(tmp_path / 'work').as_posix()}\n", encoding="utf-8")
    ws = Workspace(tmp_path / "work", SERIES, "1")
    ws.ensure()
    (ws.root / "scripts" / "p001.json").write_text(
        json.dumps({"page_id": "p001", "series": SERIES, "chapter": "1", "index": 0}), "utf-8"
    )
    args = ["judge", "--config", str(config), "--series", SERIES, "--chapter", "1"]
    assert main(args) == 1
    assert "No 'judge' model" in capsys.readouterr().out


# ---- OpenMantra --------------------------------------------------------------------------


def fake_dataset(root: Path, book: str = "demo_book") -> Path:
    """An annotation.json in OpenMantra's layout, built from the demo pages."""
    pages = []
    for index in range(len(PAGES)):
        image, truth = make_page(index)
        rel = f"images/{book}/ja/{index:03d}.jpg"
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        image.save(root / rel, quality=95)
        texts = []
        for item in truth:
            box = item["bbox"]
            texts.append(
                {
                    "x": box["x1"],
                    "y": box["y1"],
                    "w": box["x2"] - box["x1"],
                    "h": box["y2"] - box["y1"],
                    "text_ja": item["text"],
                    "text_en": TRANSLATIONS[item["text"]],
                    "text_zh": "",
                }
            )
        pages.append(
            {
                "page_index": index,
                "image_paths": {"ja": rel, "en": rel.replace("/ja/", "/en/")},
                "frame": [],
                "text": texts,
            }
        )
    annotation = root / "annotation.json"
    data = [{"book_title": book, "pages": pages}, {"book_title": "other", "pages": []}]
    annotation.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return annotation


def test_load_book(tmp_path: Path):
    annotation = fake_dataset(tmp_path / "mantra")
    assert book_titles(annotation) == ["demo_book", "other"]
    pages = load_book(annotation, "demo_book")
    assert [len(p.lines) for p in pages] == [5, 3]
    assert pages[0].image.exists()
    assert pages[0].lines[0].reference == "Morning, Yuki!"
    with pytest.raises(KeyError, match="demo_book, other"):
        load_book(annotation, "missing")


def test_bbox_list_variant(tmp_path: Path):
    image, _ = make_page(0)
    image.save(tmp_path / "p.png")
    data = {
        "book_title": "b",
        "pages": [
            {
                "image_paths": {"ja": "p.png"},
                "texts": [{"bbox": [1, 2, 30, 40], "text_ja": "あ", "text_en": "Ah"}],
            }
        ],
    }
    (tmp_path / "a.json").write_text(json.dumps(data), encoding="utf-8")
    line = load_book(tmp_path / "a.json", "b")[0].lines[0]
    assert line.bbox == BBox(x1=1, y1=2, x2=30, y2=40) and line.reference == "Ah"


def test_export_run_and_score_against_references(cfg: Config, tmp_path: Path):
    refs = load_book(fake_dataset(tmp_path / "mantra"), "demo_book")
    raws = export_raws(refs, tmp_path / "raws")
    assert sorted(p.name for p in raws.iterdir()) == [
        "001.jpg",
        "001.truth.json",
        "002.jpg",
        "002.truth.json",
    ]
    ws = run(cfg, raws)  # the fake config reads the sidecars as perfect OCR
    rows, warnings = align(ws, refs)
    assert warnings == []
    score = score_alignment(rows)
    assert (score["references"], score["matched"], score["coverage"]) == (8, 8, 1.0)
    assert score["chrf_all"] == score["chrf_matched"]
    assert 70 < score["chrf_matched"] < 100  # "Huh?!" was shortened from the reference
    assert all(r["ocr"] == r["source"] for r in rows)


def test_unmatched_references_count_against_the_all_score(cfg: Config, raws: Path):
    ws = run(cfg, raws)
    page = ws.load("p001")
    lines = [RefLine(b.bubble or b.bbox, b.source_text, b.translation) for b in page.ordered()]
    lines.append(RefLine(BBox(x1=0, y1=0, x2=5, y2=5), "", "A line the detector missed."))
    rows = align_page(page, RefPage(0, Path("missing.png"), lines))
    assert [r["block_id"] for r in rows] == [b.id for b in page.ordered()] + [None]
    score = score_alignment(rows)
    assert score["matched"] == 5 and score["coverage"] == round(5 / 6, 3)
    assert score["chrf_matched"] == 100.0 and score["chrf_all"] < 100.0


def test_align_scales_references_to_an_upscaled_page(cfg: Config, raws: Path, tmp_path: Path):
    ws = run(cfg, raws)
    first = ws.load("p001").ordered()[0]
    assert first.bubble is not None
    small = tmp_path / "small.png"  # the reference is half the size of the page in the run
    make_page(0)[0].resize((450, 640)).save(small)
    half = BBox(
        x1=first.bubble.x1 // 2,
        y1=first.bubble.y1 // 2,
        x2=first.bubble.x2 // 2,
        y2=first.bubble.y2 // 2,
    )
    rows, warnings = align(ws, [RefPage(0, small, [RefLine(half, "", first.translation)])])
    assert warnings == [
        "2 pages in the run but 1 reference pages; only the first pages of each are compared."
    ]
    assert rows[0]["block_id"] == first.id

    squashed = tmp_path / "squashed.png"
    make_page(0)[0].resize((450, 900)).save(squashed)
    _, warnings = align(ws, [RefPage(0, squashed, [])])
    assert any("different shape" in w for w in warnings)


def test_cli_mantra(cfg: Config, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    annotation = str(fake_dataset(tmp_path / "mantra"))
    assert main(["mantra", "--annotation", annotation, "--list"]) == 0
    assert "demo_book" in capsys.readouterr().out
    out = tmp_path / "exported"
    args = ["mantra", "--annotation", annotation, "--book", "demo_book"]
    assert main([*args, "--export", str(out), "--no-truth"]) == 0
    assert not list(out.glob("*.truth.json"))
    shutil.rmtree(out)
    export_raws(load_book(annotation, "demo_book"), out)
    run(cfg, out)
    scoring = [*args, "--fake", "--work-dir", cfg.work_dir, "--series", SERIES, "--chapter", "1"]
    assert main(scoring) == 0
    assert "8/8 reference lines matched" in capsys.readouterr().out
    assert (Workspace(cfg.work_dir, SERIES, "1").root / "openmantra_aligned.jsonl").exists()
    assert main([*args, "--series", SERIES]) == 1  # no chapter
