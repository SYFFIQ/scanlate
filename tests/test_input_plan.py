from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from scanlation.cbz import ExportError, export_folder, last_export
from scanlation.chapters import inspect_input
from scanlation.config import fake_config
from scanlation.graph import run_chapter
from scanlation.workspace import Workspace


def _img(path: Path, size: tuple[int, int] = (200, 300)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, "white").save(path)
    return path


def _cbz(path: Path, pages: int = 2, comic_info: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        for i in range(1, pages + 1):
            p = path.parent / f"_tmp_{i}.png"
            _img(p)
            zf.write(p, f"{i:03d}.png")
            p.unlink()
        if comic_info:
            zf.writestr("ComicInfo.xml", comic_info)
    return path


def test_inspect_series_folder_mixed_subfolders_and_cbz(tmp_path: Path):
    series_dir = tmp_path / "MyManga"
    _img(series_dir / "1" / "001.png")
    _img(series_dir / "1" / "002.png")
    _cbz(series_dir / "MyManga c002.cbz", pages=3)

    plan = inspect_input(series_dir)
    assert plan.kind == "series_folder"
    assert plan.suggested_series == "MyManga"
    assert [c.source.chapter for c in plan.chapters] == ["1", "2"]
    assert [len(c.source.pages) for c in plan.chapters] == [2, 3]
    assert not plan.error and not plan.warnings


def test_inspect_single_chapter_folder_and_generic_parents(tmp_path: Path):
    # Named parent -> series = parent, chapter = parsed folder name
    ch_dir = tmp_path / "Gachia" / "Ch.05"
    _img(ch_dir / "01.png")
    plan = inspect_input(ch_dir)
    assert plan.kind == "single_chapter_folder"
    assert plan.suggested_series == "Gachia"
    assert plan.suggested_chapter == "5"

    # Generic container parent ("raws", "Downloads", "Desktop", "Documents") -> never used as series
    for generic in ("raws", "Downloads", "Desktop", "Documents"):
        folder = tmp_path / generic / "1"
        _img(folder / "01.png")
        gplan = inspect_input(folder)
        assert gplan.kind == "single_chapter_folder"
        assert gplan.suggested_series != generic
        assert gplan.suggested_chapter == "1"

    # Chapter-marker folder in generic parent -> no leaked marker as series
    marker_folder = tmp_path / "Downloads" / "Ch.02"
    _img(marker_folder / "01.png")
    mplan = inspect_input(marker_folder)
    assert mplan.kind == "single_chapter_folder"
    assert mplan.suggested_series == ""
    assert mplan.suggested_chapter == "2"

    # Series + marker folder in generic parent -> stripped series title
    titled_folder = tmp_path / "Downloads" / "MyManga Ch.02"
    _img(titled_folder / "01.png")
    tplan = inspect_input(titled_folder)
    assert tplan.kind == "single_chapter_folder"
    assert tplan.suggested_series == "MyManga"
    assert tplan.suggested_chapter == "2"


def test_inspect_series_folder_generic_container_has_empty_series(tmp_path: Path):
    for generic in ("raws", "Downloads"):
        container = tmp_path / generic
        _img(container / "1" / "001.png")
        _cbz(container / "MyManga c002.cbz", pages=2)
        plan = inspect_input(container)
        assert plan.kind == "series_folder"
        assert plan.suggested_series == ""


def test_inspect_mixed_folder_and_duplicate_chapter_warnings(tmp_path: Path):
    # Folder holding chapter subfolders AND stray root image is still series_folder
    root = tmp_path / "DupeManga"
    _img(root / "cover.png")
    _img(root / "Ch.01" / "001.png")
    _cbz(root / "DupeManga c001.cbz", pages=1)
    plan = inspect_input(root)
    assert plan.kind == "series_folder"
    assert len(plan.chapters) == 2
    assert any("chapter 1" in w.lower() for w in plan.warnings)


def test_inspect_single_archive_with_and_without_comic_info(tmp_path: Path):
    xml = "<ComicInfo><Series>Cool Title</Series><Number>12</Number></ComicInfo>"
    with_xml = _cbz(tmp_path / "random_file.cbz", pages=2, comic_info=xml)
    p1 = inspect_input(with_xml)
    assert p1.kind == "single_archive"
    assert p1.suggested_series == "Cool Title"
    assert p1.suggested_chapter == "12"

    no_xml = _cbz(tmp_path / "Gachiakuta v02 c014.cbz", pages=2)
    p2 = inspect_input(no_xml)
    assert p2.kind == "single_archive"
    assert p2.suggested_series == "Gachiakuta"
    assert p2.suggested_chapter == "14"

    marker_only = _cbz(tmp_path / "c001.cbz", pages=2)
    p3 = inspect_input(marker_only)
    assert p3.kind == "single_archive"
    assert p3.suggested_series == ""
    assert p3.suggested_chapter == "1"


def test_inspect_image_files_and_empty(tmp_path: Path):
    imgs = [_img(tmp_path / "b.png"), _img(tmp_path / "a.png")]
    plan = inspect_input(files=imgs)
    assert plan.kind == "image_files"
    assert plan.suggested_series == "" and plan.suggested_chapter == "1"
    assert [p.name for p in plan.files] == ["a.png", "b.png"]

    empty = inspect_input("")
    assert empty.kind == "empty" and empty.error


def test_inspect_status_and_mode_hint(tmp_path: Path):
    series_dir = tmp_path / "TallWebtoon"
    for i in range(4):
        _img(series_dir / "1" / f"{i:02d}.png", size=(400, 3000))
        _img(series_dir / "2" / f"{i:02d}.png", size=(400, 3000))
    work = tmp_path / "work"
    ws1 = Workspace(work, "TallWebtoon", "1")
    ws1.root.mkdir(parents=True)
    ws1.report_path.write_text(json.dumps({"pages": 4}), encoding="utf-8")

    plan = inspect_input(series_dir, work_dir=work)
    assert plan.mode_hint is not None and plan.mode_hint.mode == "manhwa"
    assert [c.status for c in plan.chapters] == ["done", "new"]
    assert plan.chapters[0].included is False and plan.chapters[1].included is True


def test_export_folder_writes_images_and_marks_exported(tmp_path: Path, raws: Path):
    cfg = fake_config(str(tmp_path / "work"))
    run_chapter(cfg, "Folder Test", "1", str(raws))
    result = export_folder(cfg, "Folder Test", "1", image_format="jpeg", credits=True)
    assert result.path.is_dir() and not result.draft
    files = sorted(p.name for p in result.path.iterdir())
    assert files == ["001.jpg", "002.jpg", "003.jpg"]  # 2 pages + credits
    ws = Workspace(cfg.work_dir, "Folder Test", "1")
    mark = last_export(ws)
    assert mark is not None and mark.get("kind") == "folder" and mark["path"] == str(result.path)

    # Refuses unclosed chapter unless draft=True
    ws.report_path.unlink()
    with pytest.raises(ExportError, match="has not closed"):
        export_folder(cfg, "Folder Test", "1")
    draft_res = export_folder(cfg, "Folder Test", "1", draft=True, out_dir=tmp_path / "custom")
    assert draft_res.draft and draft_res.path.parent == tmp_path / "custom"
    assert draft_res.path.name.endswith("-draft")


def test_inspect_series_override_and_checkpoint_statuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from scanlation.gui import services

    series_dir = tmp_path / "OrigName"
    _img(series_dir / "1" / "001.png")
    _img(series_dir / "2" / "001.png")
    work = tmp_path / "work"
    for ch in ("1", "2"):
        ws = Workspace(work, "CustomSeries", ch)
        ws.root.mkdir(parents=True)
        ws.checkpoint_db.write_bytes(b"")

    monkeypatch.setattr(
        services,
        "pending_stage",
        lambda _cfg, _s, ch: "human_review" if ch == "1" else "translate",
    )
    plan = inspect_input(series_dir, work_dir=work, series_override="CustomSeries")
    assert [c.status for c in plan.chapters] == ["review", "stopped"]
    assert all(c.included for c in plan.chapters)


def test_export_cbz_marks_kind_cbz(tmp_path: Path, raws: Path):
    from scanlation.cbz import export_chapters

    cfg = fake_config(str(tmp_path / "work"))
    run_chapter(cfg, "CBZ Kind Test", "1", str(raws))
    [res] = export_chapters(cfg, "CBZ Kind Test", ["1"])
    assert res.path.suffix == ".cbz"
    mark = last_export(Workspace(cfg.work_dir, "CBZ Kind Test", "1"))
    assert mark is not None and mark.get("kind") == "cbz"


def test_inspect_input_skips_pending_stage_for_active_chapters_and_skip_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from scanlation.gui import services

    series_dir = tmp_path / "My_Series"
    _img(series_dir / "1" / "001.png")
    _img(series_dir / "2" / "001.png")
    work = tmp_path / "work"
    for ch in ("1", "2"):
        ws = Workspace(work, "My_Series", ch)
        ws.root.mkdir(parents=True)
        ws.checkpoint_db.write_bytes(b"")

    called: list[str] = []

    def fake_pending(_cfg, _s: str, ch: str) -> str:
        called.append(ch)
        return "translate"

    monkeypatch.setattr(services, "pending_stage", fake_pending)
    plan = inspect_input(
        series_dir,
        work_dir=work,
        active_chapters={("My Series", "1")},
    )
    assert [c.status for c in plan.chapters] == ["running", "stopped"]
    assert called == ["2"]

    called.clear()
    plan_skip = inspect_input(series_dir, work_dir=work, skip_checkpoints=True)
    assert [c.status for c in plan_skip.chapters] == ["new", "new"]
    assert called == []


def test_export_folder_refuses_file_collision_and_preserves_existing_on_failure(
    tmp_path: Path, raws: Path, monkeypatch: pytest.MonkeyPatch
):
    from scanlation import cbz

    cfg = fake_config(str(tmp_path / "work"))
    run_chapter(cfg, "Safe Folder", "1", str(raws))
    out_dir = tmp_path / "exports"
    first = export_folder(cfg, "Safe Folder", "1", out_dir=out_dir)
    sentinel = first.path / "keep_me.txt"
    sentinel.write_text("precious", encoding="utf-8")

    # Mid-export encoding failure must preserve existing exported folder and leave no temp dirs
    def broken_iter(*_a, **_k):
        yield ("001.png", b"partial")
        raise RuntimeError("disk full during encode")

    with monkeypatch.context() as patched:
        patched.setattr(cbz, "_iter_export_pages", broken_iter)
        with pytest.raises(RuntimeError, match="disk full"):
            export_folder(cfg, "Safe Folder", "1", out_dir=out_dir)

    assert first.path.is_dir()
    assert sentinel.read_text(encoding="utf-8") == "precious"
    assert [p.name for p in out_dir.iterdir()] == [first.path.name]

    # File collision with the same target path raises ExportError without deleting the file
    file_dir = tmp_path / "file_collision"
    file_dir.mkdir()
    blocker = file_dir / first.path.name
    blocker.write_text("not a dir", encoding="utf-8")
    with pytest.raises(ExportError, match="not a folder"):
        export_folder(cfg, "Safe Folder", "1", out_dir=file_dir)
    assert blocker.is_file() and blocker.read_text(encoding="utf-8") == "not a dir"


def test_inspect_input_handles_corrupt_archive_standalone_and_in_series_folder(tmp_path: Path):
    corrupt = tmp_path / "Broken c001.cbz"
    corrupt.write_bytes(b"not a zip archive at all")

    p_single = inspect_input(corrupt)
    assert p_single.kind == "empty"
    assert "Could not read archive" in p_single.error

    series_dir = tmp_path / "MixedSeries"
    _img(series_dir / "1" / "001.png")
    bad_child = series_dir / "MixedSeries c002.cbz"
    bad_child.write_bytes(b"corrupt zip")
    p_series = inspect_input(series_dir)
    assert p_series.kind == "series_folder"
    assert [c.source.chapter for c in p_series.chapters] == ["1"]
    assert any("MixedSeries c002.cbz" in w for w in p_series.warnings)

    only_bad = tmp_path / "OnlyBad"
    only_bad.mkdir()
    (only_bad / "OnlyBad c001.cbz").write_bytes(b"corrupt")
    p_only_bad = inspect_input(only_bad)
    assert p_only_bad.kind == "empty" and p_only_bad.error
