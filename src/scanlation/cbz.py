"""Chapters out: typeset pages packed as a CBZ that comic readers open.

The file is named after the source (the raw CBZ or folder the chapter came from) plus the
language, `Gachiakuta c012 [EN].cbz`, or from a template (`export.name_template`). Inside:
the pages as 001.png, 002.png, ... (or JPEG/WebP), the translator's notes on "TL notes"
pages (when the translator left any), a last credits page, and a `ComicInfo.xml` with the
series, number, volume and language. Manga is marked `YesAndRightToLeft`, so readers such
as Komga page it right to left. The Notes field names the models that translated and
checked it, the preset and the git commit, so a file can be traced back to its run.

Only a chapter that closed with no unresolved ticket is exported as is; anything else
needs `draft=True` and gets `-draft` in its name.

Exports are for private reading and research: the credits page says the text is machine
translated, and the files go to `work/<series>/export/`, which git ignores.
"""

from __future__ import annotations

import contextlib
import json
import re
import shutil
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .agents.typesetter import BUNDLED_FONT
from .config import Config, resolve_models
from .schema import PageScript
from .workspace import Workspace

FORMATS = {"png": ("PNG", ".png"), "jpeg": ("JPEG", ".jpg"), "webp": ("WEBP", ".webp")}
_UNSAFE = re.compile(r'[\\/:*?"<>|\x00-\x1f]')


class ExportError(ValueError):
    """A chapter that cannot be exported as asked (not finished, open tickets, ...)."""


@dataclass
class ExportResult:
    path: Path
    pages: int
    draft: bool


@dataclass
class ChapterOut:
    ws: Workspace
    pages: list[PageScript]
    report: dict[str, Any]
    settings: dict[str, Any]

    @property
    def closed(self) -> bool:
        return bool(self.report)

    @property
    def unresolved(self) -> int:
        return int(self.report.get("unresolved_tickets") or 0)


def pad_chapter(chapter: str, width: int = 3) -> str:
    """'1' -> '001', '10.5' -> '010.5'; a name that is not a number stays as it is."""
    whole, dot, part = chapter.partition(".")
    if not whole.isdigit() or (dot and not part.isdigit()):
        return chapter
    return whole.zfill(width) + (f".{part}" if dot else "")


def safe_name(name: str) -> str:
    return _UNSAFE.sub("_", name).strip(" .") or "chapter"


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip() if out.returncode == 0 else ""


def models_used(ws: Workspace, cfg: Config | None = None) -> dict[str, str]:
    """The model each role really called, from the chapter's call log; without a log,
    the models the config gives the translator and QC."""
    used: dict[str, str] = {}
    if cfg is not None and not ws.calls_log.exists():
        resolved = resolve_models(cfg)
        for role in ("translator", "qc"):
            with contextlib.suppress(KeyError):
                used[role] = resolved.model_for(role).model
    if ws.calls_log.exists():
        for line in ws.calls_log.read_text(encoding="utf-8").splitlines():
            try:
                call = json.loads(line)
            except ValueError:
                continue
            if call.get("role") and call.get("model"):
                used.setdefault(call["role"], call["model"])
    return used


def load_chapter(cfg: Config, series: str, chapter: str) -> ChapterOut:
    ws = Workspace(cfg.work_dir, series, chapter)
    pages = ws.pages()
    if not pages:
        raise ExportError(f"Chapter {chapter} of '{series}' has no pages in {ws.root}")
    missing = [p.page_id for p in pages if not _typeset_path(ws, p).exists()]
    if missing:
        raise ExportError(f"Chapter {chapter}: no typeset page for {', '.join(missing)}")
    report = json.loads(ws.report_path.read_text("utf-8")) if ws.report_path.exists() else {}
    return ChapterOut(ws, pages, report, ws.load_run_settings())


def _typeset_path(ws: Workspace, page: PageScript) -> Path:
    rel = page.images.get("typeset")
    return ws.root / rel if rel else ws.image_path("typeset", page.page_id)


def reads_right_to_left(page: PageScript) -> bool:
    from .modes import ModeError, get_mode

    try:
        return get_mode(page.mode).reading_direction == "rtl"
    except ModeError:
        return page.source_lang == "ja"


def comic_info(
    *,
    series: str,
    number: str,
    volume: str,
    title: str,
    lang: str,
    pages: int,
    rtl: bool,
    notes: str,
) -> bytes:
    root = ET.Element(
        "ComicInfo",
        {
            "xmlns:xsd": "http://www.w3.org/2001/XMLSchema",
            "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
        },
    )
    fields = {
        "Title": title,
        "Series": series,
        "Number": number,
        "Volume": volume,
        "Notes": notes,
        "PageCount": str(pages),
        "LanguageISO": lang,
        "Manga": "YesAndRightToLeft" if rtl else "",
    }
    for tag, value in fields.items():
        if value:
            ET.SubElement(root, tag).text = value
    ET.indent(root)
    return b'<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding="utf-8")


def credits_page(size: tuple[int, int], lines: list[str]) -> Image.Image:
    """A plain last page saying what the file is: machine translated, for private reading."""
    width, height = size
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    font_size = max(14, width // 28)
    try:
        font: Any = ImageFont.truetype(str(BUNDLED_FONT), font_size)
    except OSError:
        font = ImageFont.load_default()
    step = int(font_size * 1.6)
    y = max(0, (height - step * len(lines)) // 2)
    for line in lines:
        if line:
            left, _, right, _ = draw.textbbox((0, 0), line, font=font)
            draw.text(((width - (right - left)) // 2, y), line, fill="black", font=font)
        y += step
    return image


TL_NOTES_TITLE = "Translator's notes"


def _wrap(draw: ImageDraw.ImageDraw, text: str, font: Any, width: float) -> list[str]:
    """Word-wrap `text` to `width` pixels (a word longer than the width gets a line)."""
    lines: list[str] = []
    line = ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if not line or draw.textlength(trial, font=font) <= width:
            line = trial
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


def tl_notes_pages(size: tuple[int, int], notes: list[tuple[int, str]]) -> list[Image.Image]:
    """The translator's notes, `(page number in the file, note)`, as plain pages: a title,
    then "p. 12" and the note under it, as many pages as the notes need."""
    width, height = size
    font_size = max(14, width // 36)
    try:
        font: Any = ImageFont.truetype(str(BUNDLED_FONT), font_size)
        title_font: Any = ImageFont.truetype(str(BUNDLED_FONT), int(font_size * 1.4))
    except OSError:
        font = title_font = ImageFont.load_default()
    margin = max(20, width // 12)
    step = int(font_size * 1.5)
    pages: list[Image.Image] = []
    top = margin + int(font_size * 3)  # below the title

    def new_page() -> ImageDraw.ImageDraw:
        page = Image.new("RGB", size, "white")
        pen = ImageDraw.Draw(page)
        title = TL_NOTES_TITLE if not pages else f"{TL_NOTES_TITLE} (continued)"
        pen.text((margin, margin), title, fill="black", font=title_font)
        pages.append(page)
        return pen

    draw: ImageDraw.ImageDraw | None = None
    y = top
    for number, note in notes:
        draw = draw or new_page()
        body = _wrap(draw, note, font, width - 2 * margin - font_size)
        if y + step * (len(body) + 1) > height - margin and y > top:
            draw, y = new_page(), top  # a note is never split over two pages
        draw.text((margin, y), f"p. {number}", fill="black", font=font)
        y += step
        for line in body:
            draw.text((margin + font_size, y), line, fill="black", font=font)
            y += step
        y += step // 2
    return pages


def chapter_tl_notes(pages: list[PageScript]) -> list[tuple[int, str]]:
    """(index of the page in `pages`, note) for every typeset line with a translator's
    note, in reading order."""
    return [
        (index, block.tl_note.strip())
        for index, page in enumerate(pages)
        for block in page.ordered()
        if not block.skip and block.tl_note.strip()
    ]


def _encode(image: Image.Image, fmt: str, quality: int) -> bytes:
    kind = FORMATS[fmt][0]
    buffer = BytesIO()
    if kind == "PNG":
        image.save(buffer, kind)
    else:
        image.convert("RGB").save(buffer, kind, quality=quality)
    return buffer.getvalue()


def file_name(
    template: str,
    fallback: str,
    *,
    series: str,
    chapter: str,
    volume: str,
    source: str,
    lang: str,
    title: str = "",
) -> str:
    # a source with no letters (a folder named "1") says nothing: use the fallback (run 7)
    if not any(ch.isalpha() for ch in source):
        source = ""
    fields = {
        "series": series,
        "chapter": pad_chapter(chapter),
        "chapter_raw": chapter,
        "volume": pad_chapter(volume, 2) if volume else "",
        "source": source,
        "lang": lang.upper(),
        "title": title,
    }
    needs = set(re.findall(r"{(\w+)", template))
    unknown = needs - fields.keys()
    if unknown:
        raise ExportError(f"Unknown field(s) in the name template: {', '.join(sorted(unknown))}")
    chosen = template if all(fields[k] for k in needs) else fallback
    return safe_name(chosen.format(**fields))


def _export_options(
    cfg: Config,
    image_format: str | None,
    quality: int | None,
    credits: bool | None,
    tl_notes: bool | None,
) -> tuple[str, int, bool, bool]:
    settings = cfg.export
    fmt = image_format or settings.image_format
    if fmt not in FORMATS:
        raise ExportError(f"Unknown image format '{fmt}'. Choose from: {', '.join(FORMATS)}")
    return (
        fmt,
        quality or settings.quality,
        settings.credits_page if credits is None else credits,
        settings.tl_notes_page if tl_notes is None else tl_notes,
    )


def _check_ready(loaded: list[ChapterOut], draft: bool) -> bool:
    not_ready = [
        f"chapter {c.ws.chapter} "
        + ("has not closed" if not c.closed else f"has {c.unresolved} unresolved ticket(s)")
        for c in loaded
        if not c.closed or c.unresolved
    ]
    if not_ready and not draft:
        raise ExportError("; ".join(not_ready) + ". Approve it first, or export a draft.")
    return bool(not_ready)


def _export_base_dir(cfg: Config, series: str, out_dir: str | Path | None) -> Path:
    return Path(
        out_dir or cfg.export.out_dir or Workspace(cfg.work_dir, series, "_").series_dir / "export"
    )


def export_chapters(
    cfg: Config,
    series: str,
    chapters: list[str],
    *,
    one_file: bool = False,
    volume: str = "",
    draft: bool = False,
    out_dir: str | Path | None = None,
    template: str | None = None,
    image_format: str | None = None,
    quality: int | None = None,
    credits: bool | None = None,
    tl_notes: bool | None = None,
) -> list[ExportResult]:
    """Pack chapters as CBZ files: one per chapter, or all of them in one volume file."""
    fmt, quality, credits, tl_notes = _export_options(cfg, image_format, quality, credits, tl_notes)
    loaded = [load_chapter(cfg, series, ch) for ch in chapters]
    is_draft = _check_ready(loaded, draft)
    folder = _export_base_dir(cfg, series, out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    groups = [loaded] if one_file else [[c] for c in loaded]
    results = []
    for group in groups:
        result = _write(
            cfg,
            series,
            group,
            folder,
            one_file=one_file,
            volume=volume,
            draft=is_draft,
            template=template,
            fmt=fmt,
            quality=quality,
            credits=credits,
            tl_notes=tl_notes,
        )
        results.append(result)
        for chapter in group:  # the app's library shows the chapter as exported
            mark_exported(chapter.ws, result)
    return results


def export_folder(
    cfg: Config,
    series: str,
    chapter: str,
    *,
    draft: bool = False,
    out_dir: str | Path = "",
    template: str | None = None,
    image_format: str | None = None,
    quality: int | None = None,
    credits: bool | None = None,
    tl_notes: bool | None = None,
) -> ExportResult:
    """Export a chapter's typeset pages as numbered image files in a folder."""
    fmt, quality, credits, tl_notes = _export_options(cfg, image_format, quality, credits, tl_notes)
    loaded = load_chapter(cfg, series, chapter)
    is_draft = _check_ready([loaded], draft)
    base_dir = _export_base_dir(cfg, series, out_dir)
    settings = cfg.export
    lang = loaded.pages[0].target_lang
    vol = str(loaded.settings.get("volume") or "")
    name = file_name(
        template or settings.name_template,
        settings.fallback_template,
        series=series,
        chapter=loaded.ws.chapter,
        volume=vol,
        source=str(loaded.settings.get("source") or ""),
        lang=lang,
    )
    if is_draft:
        name += "-draft"
    if base_dir.exists() and not base_dir.is_dir():
        raise ExportError(f"Export base exists and is not a folder: {base_dir}")
    target_dir = base_dir / name
    if target_dir.exists() and not target_dir.is_dir():
        raise ExportError(f"Export target exists and is not a folder: {target_dir}")
    base_dir.mkdir(parents=True, exist_ok=True)
    used = models_used(loaded.ws, cfg)
    commit = git_commit()
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{name}.tmp-", dir=base_dir))
    backup_root: Path | None = None
    moved_old: Path | None = None
    try:
        count = 0
        for filename, data in _iter_export_pages(
            [loaded],
            series=series,
            one_file=False,
            volume=vol,
            draft=is_draft,
            fmt=fmt,
            quality=quality,
            credits=credits,
            tl_notes=tl_notes,
            used=used,
            commit=commit,
        ):
            count += 1
            (tmp_dir / filename).write_bytes(data)
        if target_dir.exists():
            backup_root = Path(tempfile.mkdtemp(prefix=f".{name}.bak-", dir=base_dir))
            moved_old = backup_root / "old"
            target_dir.rename(moved_old)
        tmp_dir.rename(target_dir)
    except Exception:
        if moved_old is not None and moved_old.exists() and not target_dir.exists():
            with contextlib.suppress(OSError):
                moved_old.rename(target_dir)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if backup_root is not None:
            shutil.rmtree(backup_root, ignore_errors=True)
        raise
    if backup_root is not None:
        shutil.rmtree(backup_root, ignore_errors=True)
    result = ExportResult(target_dir, count, is_draft)
    mark_exported(loaded.ws, result, kind="folder")
    return result


EXPORT_MARK = "exported.json"


def mark_exported(ws: Workspace, result: ExportResult, kind: str = "cbz") -> None:
    record = {
        "path": str(result.path),
        "draft": result.draft,
        "kind": kind,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ts": round(time.time(), 3),
    }
    with contextlib.suppress(OSError):
        (ws.root / EXPORT_MARK).write_text(json.dumps(record, ensure_ascii=False), "utf-8")


def last_export(ws: Workspace) -> dict[str, Any] | None:
    """The chapter's last export, if it was made after the chapter last closed (a rerun
    makes the old file out of date)."""
    try:
        record = json.loads((ws.root / EXPORT_MARK).read_text("utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict):
        return None
    with contextlib.suppress(OSError):
        if ws.report_path.stat().st_mtime > float(record.get("ts", 0)):
            return None
    return record


def _iter_export_pages(
    group: list[ChapterOut],
    *,
    series: str,
    one_file: bool,
    volume: str,
    draft: bool,
    fmt: str,
    quality: int,
    credits: bool,
    tl_notes: bool,
    used: dict[str, str],
    commit: str,
) -> Iterator[tuple[str, bytes]]:
    first = group[0]
    ext = FORMATS[fmt][1]
    count = 0
    last_size = (first.pages[0].width or 1000, first.pages[0].height or 1500)
    reader_notes: list[tuple[int, str]] = []  # (page in the file, translator's note)
    for chapter in group:
        pages_before = count
        reader_notes += [
            (pages_before + 1 + i, note) for i, note in chapter_tl_notes(chapter.pages)
        ]
        for page in chapter.pages:
            count += 1
            source = _typeset_path(chapter.ws, page)
            if fmt == "png" and source.suffix.lower() == ".png":
                data = source.read_bytes()
                with Image.open(source) as image:
                    last_size = image.size
            else:
                with Image.open(source) as image:
                    last_size = image.size
                    data = _encode(image, fmt, quality)
            yield f"{count:03d}{ext}", data
    if tl_notes and reader_notes:
        for image in tl_notes_pages(last_size, reader_notes):
            count += 1
            yield f"{count:03d}{ext}", _encode(image, fmt, quality)
    if credits:
        lines = [
            series,
            f"Volume {volume}" if one_file else f"Chapter {first.ws.chapter}",
            "",
            "Machine translated",
            "for private reading only",
            "",
            f"Translator: {used.get('translator', 'unknown')}",
            f"QC: {used.get('qc', 'none')}",
            "",
            "scanlation-pipeline" + (f" {commit}" if commit else ""),
        ]
        if draft:
            lines.insert(2, "DRAFT: not approved")
        count += 1
        yield f"{count:03d}{ext}", _encode(credits_page(last_size, lines), fmt, quality)


def _write(
    cfg: Config,
    series: str,
    group: list[ChapterOut],
    folder: Path,
    *,
    one_file: bool,
    volume: str,
    draft: bool,
    template: str | None,
    fmt: str,
    quality: int,
    credits: bool,
    tl_notes: bool = True,
) -> ExportResult:
    settings = cfg.export
    first = group[0]
    lang = first.pages[0].target_lang
    vol = volume or str(first.settings.get("volume") or "")
    if one_file:
        if not vol:
            raise ExportError("A volume file needs a volume number (--volume)")
        name = file_name(
            settings.volume_template,
            settings.volume_template,
            series=series,
            chapter=first.ws.chapter,
            volume=vol,
            source="",
            lang=lang,
        )
        number = ""
    else:
        name = file_name(
            template or settings.name_template,
            settings.fallback_template,
            series=series,
            chapter=first.ws.chapter,
            volume=vol,
            source=str(first.settings.get("source") or ""),
            lang=lang,
        )
        number = first.ws.chapter
    if draft:
        name += "-draft"
    path = folder / f"{name}.cbz"
    used = models_used(first.ws, cfg)
    commit = git_commit()
    notes = "; ".join(
        part
        for part in (
            "Machine translated by scanlation-pipeline, for private reading",
            f"translator {used['translator']}" if "translator" in used else "",
            f"QC {used['qc']}" if "qc" in used else "",
            f"preset {first.settings.get('preset')}" if first.settings.get("preset") else "",
            f"commit {commit}" if commit else "",
            "DRAFT: not approved" if draft else "",
        )
        if part
    )
    count = 0
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        for filename, data in _iter_export_pages(
            group,
            series=series,
            one_file=one_file,
            volume=vol,
            draft=draft,
            fmt=fmt,
            quality=quality,
            credits=credits,
            tl_notes=tl_notes,
            used=used,
            commit=commit,
        ):
            count += 1
            archive.writestr(filename, data)
        archive.writestr(
            "ComicInfo.xml",
            comic_info(
                series=series,
                number=number,
                volume=vol,
                title="" if one_file else str(first.settings.get("title") or ""),
                lang=lang,
                pages=count,
                rtl=reads_right_to_left(first.pages[0]),
                notes=notes,
            ),
        )
    return ExportResult(path, count, draft)
