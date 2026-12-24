"""Phase 7, translator's notes: the translator may attach a short note for the reader to a
line (a pun, an honorific, a cultural reference); the notes go on "TL notes" pages after
the chapter in the CBZ export. No GPU."""

from __future__ import annotations

import io
import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from PIL import Image

from scanlation import prompts
from scanlation.agents import translator
from scanlation.cbz import chapter_tl_notes, export_chapters, tl_notes_pages
from scanlation.config import Config
from scanlation.deps import Deps
from scanlation.graph import run_chapter
from scanlation.router import FakeCall, FakeRouter
from scanlation.workspace import Workspace

from .conftest import SERIES, make_deps
from .test_characters import page

NOTE = "Senpai is an upperclassman; Chiwa uses it to tease him."


def test_the_translator_may_leave_a_note_for_the_reader(deps: Deps):
    def reply(call: FakeCall) -> dict:
        return {
            "lines": [
                {"id": "b01", "translation": "Rudo-senpai!", "tl_note": f"  {NOTE} "},
                {"id": "b02", "translation": "Shut up.", "tl_note": None},
            ]
        }

    deps.cfg.pipeline.use_image = False
    deps.router.handlers["translator"] = reply  # type: ignore[attr-defined]
    deps.ws.save(page(["ルド先輩！", "うるせえ"]))
    translator.translate_page(deps, deps.ws.load("p001"))
    blocks = deps.ws.load("p001").ordered()
    assert [b.tl_note for b in blocks] == [NOTE, ""]
    assert blocks[0].translation == "Rudo-senpai!"  # the note never goes in the bubble
    system = prompts.TRANSLATOR_SYSTEM
    assert '"tl_note": null' in system and "Most pages need none" in system


def closed_chapter(cfg: Config, router: FakeRouter, raws: Path, chapter: str = "1") -> Workspace:
    deps = make_deps(cfg, router, chapter)
    try:
        assert run_chapter(cfg, SERIES, chapter, str(raws), deps=deps).report is not None
    finally:
        deps.close()
    return Workspace(cfg.work_dir, SERIES, chapter)


def add_note(ws: Workspace, page_id: str, note: str) -> None:
    script = ws.load(page_id)
    script.ordered()[0].tl_note = note
    ws.save(script)


def test_notes_go_on_a_page_after_the_chapter_before_the_credits(
    cfg: Config, router: FakeRouter, raws: Path
):
    ws = closed_chapter(cfg, router, raws)
    add_note(ws, "p002", NOTE)
    add_note(ws, "p001", "A pun on gomi (trash).")
    assert chapter_tl_notes([ws.load("p001"), ws.load("p002")]) == [
        (0, "A pun on gomi (trash)."),
        (1, NOTE),
    ]
    [result] = export_chapters(cfg, SERIES, ["1"], credits=True)
    with zipfile.ZipFile(result.path) as archive:
        names = archive.namelist()
        notes_page = Image.open(io.BytesIO(archive.read("003.png")))
        info = {c.tag: c.text for c in ET.fromstring(archive.read("ComicInfo.xml"))}
    # two chapter pages, the notes page, the credits page
    assert names == ["001.png", "002.png", "003.png", "004.png", "ComicInfo.xml"]
    assert notes_page.size == Image.open(ws.image_path("typeset", "p002")).size
    assert info["PageCount"] == "4"
    [without] = export_chapters(cfg, SERIES, ["1"], credits=False, tl_notes=False)
    with zipfile.ZipFile(without.path) as archive:
        assert archive.namelist() == ["001.png", "002.png", "ComicInfo.xml"]


def test_a_volume_numbers_each_note_by_its_page_in_the_file(
    cfg: Config, router: FakeRouter, raws: Path, monkeypatch
):
    for chapter in ("1", "2"):
        closed_chapter(cfg, router, raws, chapter)
    add_note(Workspace(cfg.work_dir, SERIES, "2"), "p001", NOTE)
    seen: list[list[tuple[int, str]]] = []

    def spy(size, notes):
        seen.append(notes)
        return tl_notes_pages(size, notes)

    monkeypatch.setattr("scanlation.cbz.tl_notes_pages", spy)
    [result] = export_chapters(cfg, SERIES, ["1", "2"], one_file=True, volume="1", credits=False)
    assert seen == [[(3, NOTE)]]  # chapter 2's first page is the file's third
    with zipfile.ZipFile(result.path) as archive:
        assert len([n for n in archive.namelist() if n.endswith(".png")]) == 5


def test_many_notes_run_over_more_pages_and_none_make_no_page():
    notes = [(i, NOTE * 3) for i in range(1, 40)]
    pages = tl_notes_pages((800, 1200), notes)
    assert len(pages) > 1 and all(p.size == (800, 1200) for p in pages)
    assert tl_notes_pages((800, 1200), []) == []


def test_the_report_counts_the_notes(cfg: Config, router: FakeRouter, raws: Path):
    original = router.handlers["translator"]

    def with_note(call: FakeCall):
        out = original(call)
        data = out if isinstance(out, dict) else out.model_dump()  # type: ignore[union-attr]
        if data.get("lines"):
            data["lines"][0]["tl_note"] = NOTE
        return data

    router.handlers["translator"] = with_note
    ws = closed_chapter(cfg, router, raws)
    report = json.loads(ws.report_path.read_text(encoding="utf-8"))
    assert report["tl_notes"] >= 1
