"""CBZ export (phase 5): named file, pages in order, ComicInfo.xml, credits page, drafts.
No GPU."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from scanlation.cbz import ExportError, export_chapters, file_name, pad_chapter
from scanlation.cli import main
from scanlation.config import Config
from scanlation.deps import Deps
from scanlation.graph import run_chapter
from scanlation.router import FakeRouter

from .conftest import SERIES, make_deps


@pytest.fixture
def closed(cfg: Config, deps: Deps, raws: Path) -> Deps:
    result = run_chapter(cfg, SERIES, "1", str(raws), deps=deps)
    assert result.report is not None and result.report["unresolved_tickets"] == 0
    return deps


def comic_info(archive: zipfile.ZipFile) -> dict[str, str]:
    root = ET.fromstring(archive.read("ComicInfo.xml"))
    return {child.tag: child.text or "" for child in root}


@pytest.mark.parametrize(
    ("chapter", "padded"), [("1", "001"), ("12", "012"), ("10.5", "010.5"), ("1-b1", "1-b1")]
)
def test_chapter_numbers_are_zero_padded(chapter: str, padded: str):
    assert pad_chapter(chapter) == padded


def test_name_falls_back_when_a_field_is_unknown():
    kwargs = {"series": "Gachia", "chapter": "12", "volume": "", "lang": "en"}
    template, fallback = "{source} [{lang}]", "{series} - Ch.{chapter} [{lang}]"
    assert file_name(template, fallback, source="Gachia c012", **kwargs) == "Gachia c012 [EN]"
    assert file_name(template, fallback, source="", **kwargs) == "Gachia - Ch.012 [EN]"
    # run 7: the folder raws\Gachia\1 gave "1 [EN]-draft.cbz"; a bare number is no name
    assert file_name(template, fallback, source="1", **kwargs) == "Gachia - Ch.012 [EN]"
    assert file_name(template, fallback, source="012-", **kwargs) == "Gachia - Ch.012 [EN]"
    assert file_name("{series}: {chapter}?", fallback, source="", **kwargs) == "Gachia_ 012_"
    with pytest.raises(ExportError, match="Unknown field"):
        file_name("{nope}", fallback, source="", **kwargs)


def test_export_packs_pages_credits_and_comic_info(cfg: Config, closed: Deps):
    [result] = export_chapters(cfg, SERIES, ["1"])
    assert result.path.name == "raws [EN].cbz"  # the source folder's name plus the language
    assert result.path.parent == closed.ws.series_dir / "export"
    assert (result.pages, result.draft) == (3, False)
    with zipfile.ZipFile(result.path) as archive:
        names = archive.namelist()
        assert names == ["001.png", "002.png", "003.png", "ComicInfo.xml"]
        typeset = closed.ws.image_path("typeset", "p001").read_bytes()
        assert archive.read("001.png") == typeset  # PNG pages are copied as they are
        info = comic_info(archive)
    assert info["Series"] == SERIES and info["Number"] == "1"
    assert info["LanguageISO"] == "en" and info["Manga"] == "YesAndRightToLeft"
    assert info["PageCount"] == "3"
    assert info["Notes"].startswith("Machine translated")
    assert "; translator " in info["Notes"] and "; QC " in info["Notes"]


def test_export_as_jpeg_without_credits(cfg: Config, closed: Deps, tmp_path: Path):
    [result] = export_chapters(
        cfg,
        SERIES,
        ["1"],
        image_format="jpeg",
        credits=False,
        out_dir=tmp_path / "out",
        template="{series} - Ch.{chapter} [{lang}]",
    )
    assert result.path == tmp_path / "out" / "Test Series - Ch.001 [EN].cbz"
    with zipfile.ZipFile(result.path) as archive:
        assert archive.namelist() == ["001.jpg", "002.jpg", "ComicInfo.xml"]
        with archive.open("001.jpg") as f:
            assert Image.open(f).format == "JPEG"


def test_an_unapproved_chapter_is_only_exported_as_a_draft(cfg: Config, closed: Deps):
    report = json.loads(closed.ws.report_path.read_text(encoding="utf-8"))
    report["unresolved_tickets"] = 2
    closed.ws.report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ExportError, match="2 unresolved ticket"):
        export_chapters(cfg, SERIES, ["1"])
    [result] = export_chapters(cfg, SERIES, ["1"], draft=True)
    assert result.path.name == "raws [EN]-draft.cbz" and result.draft
    closed.ws.report_path.unlink()
    with pytest.raises(ExportError, match="has not closed"):
        export_chapters(cfg, SERIES, ["1"])


def test_a_chapter_with_no_pages_is_refused(cfg: Config):
    with pytest.raises(ExportError, match="no pages"):
        export_chapters(cfg, SERIES, ["9"])


def test_several_chapters_in_one_volume_file(cfg: Config, router: FakeRouter, raws: Path):
    for chapter in ("1", "2"):
        deps = make_deps(cfg, router, chapter)
        try:
            run_chapter(cfg, SERIES, chapter, str(raws), deps=deps)
        finally:
            deps.close()
    with pytest.raises(ExportError, match="volume number"):
        export_chapters(cfg, SERIES, ["1", "2"], one_file=True)
    [result] = export_chapters(cfg, SERIES, ["1", "2"], one_file=True, volume="1")
    assert result.path.name == "Test Series - Vol.01 [EN].cbz"
    with zipfile.ZipFile(result.path) as archive:
        pages = [n for n in archive.namelist() if n.endswith(".png")]
        info = comic_info(archive)
    assert len(pages) == 5  # two pages per chapter and one credits page
    assert info["Volume"] == "1" and "Number" not in info


def test_cli_exports(cfg: Config, closed: Deps, capsys: pytest.CaptureFixture[str]):
    args = ["cbz", "--series", SERIES, "--work-dir", cfg.work_dir, "--fake"]
    assert main([*args, "--chapter", "1"]) == 0
    assert "raws [EN].cbz (3 pages)" in capsys.readouterr().out
    assert main([*args, "--chapter", "7"]) == 1
    assert "Not exported" in capsys.readouterr().out
