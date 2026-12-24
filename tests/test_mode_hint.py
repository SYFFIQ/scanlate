"""Phase 5, mode suggestion at import: tall strips suggest Manhwa; once the pages are read,
kana suggests Manga, Hangul Manhwa and Latin script Comic. Advice only. No GPU."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from scanlation import graph
from scanlation.cli import main
from scanlation.mode_hint import (
    advice,
    hint_from_sizes,
    hint_from_text,
    line_script,
    page_sizes,
    suggest_for_chapter,
    suggest_for_input,
    suggest_mode,
)
from scanlation.workspace import Workspace

from .conftest import SERIES

JAPANESE = ["ルド、待って！", "うるせえな", "何だと？", "ゴミ拾いだ"]
KOREAN = ["형, 기다려!", "ㅋㅋㅋ 진짜?", "뭐라고?", "안녕하세요"]
ENGLISH = ["WAIT FOR ME!", "Shut up, kid.", "What did you say?", "Trash duty again"]


def write_pages(folder: Path, sizes: list[tuple[int, int]]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for i, size in enumerate(sizes, 1):
        Image.new("RGB", size, "white").save(folder / f"{i:03d}.png")
    return folder


def test_tall_strips_suggest_manhwa_and_pages_suggest_nothing():
    strips = [(80, 900)] * 9 + [(80, 100)]  # a webtoon chapter with one short end card
    hint = hint_from_sizes(strips)
    assert hint is not None and hint.mode == "manhwa" and hint.evidence == "shape"
    assert hint.reason == "9 of 10 pages are tall strips"
    assert hint_from_sizes([(1000, 1430)] * 10) is None  # manga and comic pages look alike
    assert hint_from_sizes([(1000, 1430)] * 6 + [(80, 900)] * 4) is None  # not most pages
    assert hint_from_sizes([]) is None


def test_the_script_of_the_read_lines_suggests_the_mode():
    assert [line_script(t) for t in ("ルドだ", "형!", "Hey!", "你好", "…", "A")] == [
        "kana",
        "hangul",
        "latin",
        "han",
        None,
        None,
    ]
    assert hint_from_text(JAPANESE).mode == "manga"  # type: ignore[union-attr]
    assert hint_from_text(KOREAN).mode == "manhwa"  # type: ignore[union-attr]
    comic = hint_from_text(ENGLISH)
    assert comic is not None and comic.mode == "comic"
    assert comic.reason == "Latin script in 4 of 4 read lines"
    assert hint_from_text(["你好", "谢谢", "再见"]) is None  # Chinese: no mode for it yet
    assert hint_from_text(JAPANESE[:2]) is None  # too few lines to say
    assert hint_from_text(JAPANESE[:2] + KOREAN[:2]) is None  # no clear majority
    # stray Latin OCR noise in a manga chapter does not make it a comic
    assert hint_from_text([*JAPANESE, "OK"]).mode == "manga"  # type: ignore[union-attr]


def test_text_beats_shape_once_the_pages_are_read():
    strips = [(80, 900)] * 4
    assert suggest_mode(strips, ENGLISH).mode == "comic"  # type: ignore[union-attr]
    assert suggest_mode(strips, []).mode == "manhwa"  # type: ignore[union-attr]
    assert suggest_mode(strips).mode == "manhwa"  # type: ignore[union-attr]


def test_page_sizes_come_from_a_folder_or_a_cbz(tmp_path: Path):
    folder = write_pages(tmp_path / "strips", [(80, 900)] * 3)
    assert page_sizes(folder) == [(80, 900)] * 3
    cbz = tmp_path / "Strips c001.cbz"
    with zipfile.ZipFile(cbz, "w") as archive:
        for file in sorted(folder.iterdir()):
            archive.write(file, f"c001/{file.name}")
        archive.writestr("c001/notes.txt", "not a page")
    assert page_sizes(cbz) == [(80, 900)] * 3
    assert suggest_for_input(cbz).mode == "manhwa"  # type: ignore[union-attr]
    assert page_sizes(tmp_path / "missing") == []


def test_advice_is_one_line_and_only_when_the_modes_differ():
    hint = hint_from_sizes([(80, 900)] * 3)
    assert advice(hint, "manhwa") == "" and advice(None, "manga") == ""
    line = advice(hint, "manga", ready=False)
    assert line.startswith("Mode suggestion: these pages look like Manhwa (3 of 3 pages")
    assert "the run stays manga" in line and "planned, not ready yet" in line
    assert "--mode manhwa" in advice(hint, "manga", ready=True)


def test_run_gives_the_advice_at_import_and_keeps_its_mode(tmp_path: Path, monkeypatch, capsys):
    strips = write_pages(tmp_path / "strips", [(80, 900)] * 3)
    seen = {}

    def fake_run(cfg, series, chapter, input_dir, **kwargs):
        seen["mode"] = cfg.mode
        return SimpleNamespace(waiting=False, report={})

    monkeypatch.setattr(graph, "run_chapter", fake_run)
    work = str(tmp_path / "work")
    args = ["run", "--fake", "--work-dir", work, "--series", SERIES, "--chapter", "1"]
    assert main([*args, "--input", str(strips)]) == 0
    out = capsys.readouterr().out
    assert "these pages look like Manhwa (3 of 3 pages are tall strips)" in out
    assert "the run stays manga" in out
    assert seen["mode"] == "manga"  # advice only


def test_the_report_and_the_end_of_a_run_use_the_read_text(tmp_path: Path, capsys):
    from scanlation.demo import write_sample_chapter

    raws = write_sample_chapter(tmp_path / "raws")  # Japanese demo pages
    work = str(tmp_path / "work")
    args = ["run", "--fake", "--work-dir", work, "--series", SERIES, "--chapter", "1"]
    assert main([*args, "--input", str(raws)]) == 0
    assert "Mode suggestion" not in capsys.readouterr().out  # manga pages in manga mode
    ws = Workspace(work, SERIES, "1")
    report = json.loads(ws.report_path.read_text(encoding="utf-8"))
    assert report["mode"] == "manga"
    assert report["mode_hint"]["mode"] == "manga" and report["mode_hint"]["evidence"] == "script"
    assert suggest_for_chapter(ws).mode == "manga"  # type: ignore[union-attr]
