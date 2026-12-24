"""Chapters in as CBZ files or folders, chapter numbers from names (phase 5). No GPU."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest
from PIL import Image

from scanlation.chapters import (
    archive_info,
    describe,
    find_chapters,
    parse_chapter,
    parse_volume,
    stage_pages,
)
from scanlation.config import Config
from scanlation.deps import Deps
from scanlation.graph import run_chapter

from .conftest import SERIES

COMIC_INFO = (
    '<?xml version="1.0"?><ComicInfo><Series>Gachiakuta</Series><Number>7</Number>'
    "<Volume>2</Volume><Title>The Dump</Title></ComicInfo>"
)


def png_bytes(path: Path, color: str = "white") -> bytes:
    Image.new("RGB", (40, 60), color).save(path)
    return path.read_bytes()


def make_cbz(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return path


@pytest.mark.parametrize(
    ("name", "chapter"),
    [
        ("Gachiakuta v02 c012.cbz", "12"),
        ("Gachiakuta - Ch.10.5 [raw].cbz", "10.5"),
        ("Chapter 3", "3"),
        ("ガチアクタ 第12話.zip", "12"),
        ("Vol.02 Ch.010.5.cbz", "10.5"),
        ("Gachiakuta 015.cbz", "15"),
        ("Gachiakuta Vol 3.cbz", ""),  # a volume number alone is not a chapter
        ("Episode 4", "4"),
        ("extras.cbz", ""),
    ],
)
def test_chapter_numbers_come_from_names(name: str, chapter: str):
    assert parse_chapter(name) == chapter


def test_volume_numbers_come_from_names():
    assert parse_volume("Gachiakuta v02 c012.cbz") == "2"
    assert parse_volume("ガチアクタ 第3巻") == "3"
    assert parse_volume("Gachiakuta c012.cbz") == ""


def test_archive_pages_are_in_natural_order_without_junk(tmp_path: Path):
    page = png_bytes(tmp_path / "p.png")
    cbz = make_cbz(
        tmp_path / "ch.cbz",
        {
            "pages/10.png": page,
            "pages/2.png": page,
            "pages/1.jpg": page,
            "__MACOSX/pages/._1.jpg": b"junk",
            "pages/.hidden.png": page,
            "pages/notes.txt": b"hello",
            "ComicInfo.xml": COMIC_INFO.encode(),
        },
    )
    pages, info = archive_info(cbz)
    assert pages == ["pages/1.jpg", "pages/2.png", "pages/10.png"]
    assert (info.series, info.number, info.volume, info.title) == (
        "Gachiakuta",
        "7",
        "2",
        "The Dump",
    )


def test_staging_renames_pages_and_leaves_out_skipped_ones(tmp_path: Path):
    white, black = png_bytes(tmp_path / "w.png"), png_bytes(tmp_path / "b.png", "black")
    cbz = make_cbz(
        tmp_path / "ch.cbz",
        {
            "../../evil.png": white,  # never written under its own name
            "001.png": white,
            "002.png": black,
            "credits.png": white,
        },
    )
    dest = stage_pages(cbz, tmp_path / "stage", skip=["credits.png", "../../evil.png"])
    assert sorted(p.name for p in dest.iterdir()) == ["0001.png", "0002.png"]
    assert (dest / "0002.png").read_bytes() == black
    assert not (tmp_path.parent / "evil.png").exists()


def test_staging_a_folder_keeps_truth_sidecars(tmp_path: Path):
    src = tmp_path / "raws"
    src.mkdir()
    png_bytes(src / "1.png")
    png_bytes(src / "2.png")
    (src / "2.truth.json").write_text("[]", encoding="utf-8")
    dest = stage_pages(src, tmp_path / "stage", skip=["1.png"])
    assert sorted(p.name for p in dest.iterdir()) == ["0001.png", "0001.truth.json"]


def test_comic_info_number_wins_over_the_name(tmp_path: Path):
    page = png_bytes(tmp_path / "p.png")
    cbz = make_cbz(tmp_path / "c099.cbz", {"1.png": page, "ComicInfo.xml": COMIC_INFO.encode()})
    source = describe(cbz)
    assert (source.chapter, source.volume, source.title, source.pages) == (
        "7",
        "2",
        "The Dump",
        ["1.png"],
    )
    assert source.name == "c099"


def test_find_chapters_sorts_by_chapter_number(tmp_path: Path):
    page = png_bytes(tmp_path / "p.png")
    folder = tmp_path / "series"
    folder.mkdir()
    for name in ("Gachia c10.cbz", "Gachia c2.cbz", "Gachia c10.5.zip", "bonus.cbz"):
        make_cbz(folder / name, {"1.png": page})
    (folder / "Chapter 3").mkdir()
    png_bytes(folder / "Chapter 3" / "1.png")
    (folder / "empty").mkdir()
    (folder / "notes.txt").write_text("x", encoding="utf-8")
    chapters = find_chapters(folder)
    assert [c.chapter for c in chapters] == ["2", "3", "10", "10.5", "bonus"]
    assert [c.numbered for c in chapters] == [True, True, True, True, False]


def test_a_folder_of_images_is_one_chapter(tmp_path: Path):
    png_bytes(tmp_path / "001.png")
    chapters = find_chapters(tmp_path)
    assert len(chapters) == 1 and chapters[0].pages == ["001.png"]


def test_a_chapter_runs_from_a_cbz(cfg: Config, deps: Deps, raws: Path, tmp_path: Path):
    members = {p.name: p.read_bytes() for p in sorted(raws.iterdir())}
    cbz = make_cbz(tmp_path / "Demo c001.cbz", {f"pages/{k}": v for k, v in members.items()})
    result = run_chapter(cfg, SERIES, "1", str(cbz), deps=deps)
    assert result.report is not None and result.report["pages"] == 2
    assert deps.ws.load_run_settings()["source"] == "Demo c001"
    assert sorted(p.name for p in (deps.ws.root / "source").glob("*.png")) == [
        "0001.png",
        "0002.png",
    ]
