"""Chapters in: a folder of images, a `.cbz`/`.zip` archive, or a folder of either.

A comic archive (CBZ) is a zip of page images, often with a `ComicInfo.xml` that names the
series, chapter number and volume. Reading one needs only the standard library.

Pages are never extracted under their own names: the archive's images are written as
`0001.png`, `0002.jpg`, ... in natural order, so no entry can land outside the chapter's
folder, and pages in subfolders keep their order. A queue (`queue.py`) lists the chapters
of a folder with the numbers read from their names, so they run in chapter order.
"""

from __future__ import annotations

import re
import shutil
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from PIL import Image

from .mode_hint import SAMPLE_PAGES, ModeHint, hint_from_sizes, suggest_for_input
from .workspace import IMAGE_EXTS, Workspace, natural_key, slug

ARCHIVE_EXTS = {".cbz", ".zip"}
GENERIC_PARENTS = frozenset({"raws", "downloads", "desktop", "documents"})
MAX_ARCHIVE_BYTES = 4 * 1024**3  # refuse an archive that unpacks to more than this
STAGE_DIR = "source"  # inside a chapter's folder: the pages a run reads


@dataclass
class ComicInfo:
    series: str = ""
    number: str = ""
    volume: str = ""
    title: str = ""


@dataclass
class ChapterSource:
    """One chapter to run: where its pages are and what its name says."""

    path: Path
    chapter: str  # the chapter id runs use ("12", "10.5"; the file stem if no number)
    volume: str = ""
    title: str = ""
    pages: list[str] = field(default_factory=list)  # page names in reading order
    skip: list[str] = field(default_factory=list)  # pages left out (credit or ad pages)
    numbered: bool = True  # False: no number found in the name, so check it

    @property
    def name(self) -> str:
        """The source's name without extension, for naming the exported file."""
        return self.path.stem if self.path.suffix.lower() in ARCHIVE_EXTS else self.path.name

    def sort_key(self) -> tuple[int, float, list[int | str]]:
        try:
            return (0, float(self.chapter), natural_key(self.path))
        except ValueError:
            return (1, 0.0, natural_key(self.path))

    def to_dict(self) -> dict:
        return {
            "chapter": self.chapter,
            "source": str(self.path),
            "volume": self.volume,
            "title": self.title,
            "pages": len(self.pages),
            "skip": self.skip,
        }


def is_archive(path: str | Path) -> bool:
    path = Path(path)
    return path.is_file() and path.suffix.lower() in ARCHIVE_EXTS


def _text_key(text: str) -> list[int | str]:
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", text)]


def _archive_pages(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    """Image entries in natural order, without macOS metadata or hidden files."""
    pages = []
    for info in archive.infolist():
        parts = PurePosixPath(info.filename.replace("\\", "/")).parts
        if info.is_dir() or not parts or parts[0] == "__MACOSX":
            continue
        if any(p.startswith(".") for p in parts):
            continue
        if PurePosixPath(parts[-1]).suffix.lower() in IMAGE_EXTS:
            pages.append(info)
    return sorted(pages, key=lambda i: _text_key(i.filename.replace("\\", "/")))


def read_comic_info(data: bytes) -> ComicInfo:
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return ComicInfo()

    def text(tag: str) -> str:
        node = root.find(tag)
        return (node.text or "").strip() if node is not None else ""

    return ComicInfo(text("Series"), text("Number"), text("Volume"), text("Title"))


def archive_info(path: str | Path) -> tuple[list[str], ComicInfo]:
    """(page names in reading order, ComicInfo.xml fields) of a CBZ or zip."""
    with zipfile.ZipFile(path) as archive:
        pages = [i.filename for i in _archive_pages(archive)]
        info = ComicInfo()
        for name in archive.namelist():
            if PurePosixPath(name.replace("\\", "/")).name.lower() == "comicinfo.xml":
                info = read_comic_info(archive.read(name))
                break
    return pages, info


def folder_pages(folder: Path) -> list[str]:
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    return [p.name for p in sorted(files, key=natural_key)]


def stage_pages(source: str | Path, dest: Path, skip: list[str] | None = None) -> Path:
    """Copy a chapter's pages, minus `skip`, into `dest` as 0001.ext, 0002.ext, ...
    `source` is a CBZ/zip or a folder of images. `dest` is emptied first."""
    source = Path(source)
    leave_out = set(skip or [])
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    count = 0
    if is_archive(source):
        with zipfile.ZipFile(source) as archive:
            pages = _archive_pages(archive)
            if sum(i.file_size for i in pages) > MAX_ARCHIVE_BYTES:
                raise ValueError(f"{source.name} unpacks to more than 4 GB: not a chapter")
            names = set(archive.namelist())
            for info in pages:
                if info.filename in leave_out:
                    continue
                count += 1
                member = PurePosixPath(info.filename)
                (dest / f"{count:04d}{member.suffix.lower()}").write_bytes(archive.read(info))
                truth = str(member.with_suffix(".truth.json"))
                if truth in names:
                    (dest / f"{count:04d}.truth.json").write_bytes(archive.read(truth))
    elif source.is_dir():
        for name in folder_pages(source):
            if name in leave_out:
                continue
            count += 1
            shutil.copyfile(source / name, dest / f"{count:04d}{Path(name).suffix.lower()}")
            truth = (source / name).with_suffix(".truth.json")  # test and OpenMantra sidecars
            if truth.exists():
                shutil.copyfile(truth, dest / f"{count:04d}.truth.json")
    else:
        raise FileNotFoundError(f"Not a folder or a .cbz/.zip file: {source}")
    if not count:
        raise FileNotFoundError(f"No page images in {source}")
    return dest


# ---- chapter numbers from names ----------------------------------------------------------

_NUM = r"(\d+(?:\.\d+)?)"
CHAPTER_PATTERNS = (
    re.compile(r"第\s*" + _NUM + r"\s*[話话回]"),
    re.compile(r"(?<![a-z])(?:chapter|chap|ch|c)[\s._#-]*" + _NUM, re.IGNORECASE),
    re.compile(r"(?<![a-z])(?:episode|ep)[\s._#-]*" + _NUM, re.IGNORECASE),
    re.compile(r"#\s*" + _NUM),
)
VOLUME_PATTERNS = (
    re.compile(r"第\s*(\d+)\s*巻"),
    re.compile(r"(?<![a-z])(?:volume|vol|v)[\s._-]*(\d+)", re.IGNORECASE),
)


def tidy_number(text: str) -> str:
    """'012' -> '12', '010.5' -> '10.5', '0' -> '0'."""
    whole, dot, part = text.partition(".")
    whole = whole.lstrip("0") or "0"
    return f"{whole}.{part}" if dot and part else whole


def parse_volume(name: str) -> str:
    for pattern in VOLUME_PATTERNS:
        match = pattern.search(name)
        if match:
            return tidy_number(match.group(1))
    return ""


def parse_chapter(name: str) -> str:
    """The chapter number in a file or folder name, or "" if there is none.
    'Gachiakuta v02 c012.cbz' -> '12'; '第12話' -> '12'; 'Ch.10.5' -> '10.5'; '015' -> '15'.
    Without a chapter marker, the last number that is not the volume is used."""
    stem = Path(name).stem if Path(name).suffix.lower() in ARCHIVE_EXTS else name
    for pattern in CHAPTER_PATTERNS:
        match = pattern.search(stem)
        if match:
            return tidy_number(match.group(1))
    without_volume = stem
    for pattern in VOLUME_PATTERNS:
        without_volume = pattern.sub(" ", without_volume)
    numbers = re.findall(_NUM, without_volume)
    return tidy_number(numbers[-1]) if numbers else ""


def describe(path: str | Path) -> ChapterSource:
    """A chapter source with its number, volume and pages. ComicInfo.xml, when there is
    one, wins over the name."""
    path = Path(path)
    if is_archive(path):
        pages, info = archive_info(path)
    else:
        pages, info = folder_pages(path), ComicInfo()
    number = tidy_number(info.number) if re.fullmatch(_NUM, info.number) else ""
    number = number or parse_chapter(path.name)
    return ChapterSource(
        path=path,
        chapter=number or path.stem,
        volume=info.volume or parse_volume(path.name),
        title=info.title,
        pages=pages,
        numbered=bool(number),
    )


def find_chapters(folder: str | Path) -> list[ChapterSource]:
    """The chapters in a folder, in chapter order: every `.cbz`/`.zip` and every subfolder
    with images. A folder that holds images itself is one chapter."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Input folder not found: {folder}")
    found = [
        describe(p) for p in folder.iterdir() if is_archive(p) or (p.is_dir() and folder_pages(p))
    ]
    if not found and folder_pages(folder):
        found = [describe(folder)]
    return sorted(found, key=ChapterSource.sort_key)


# ---- smart input inspection --------------------------------------------------------------


@dataclass
class ChapterPlanItem:
    source: ChapterSource
    status: str = "new"  # "new" | "done" | "review" | "stopped"
    included: bool = True


@dataclass
class InputPlan:
    kind: str  # series_folder | single_chapter_folder | single_archive | image_files | empty
    chapters: list[ChapterPlanItem] = field(default_factory=list)
    suggested_series: str = ""
    suggested_chapter: str = "1"
    files: list[Path] = field(default_factory=list)
    mode_hint: ModeHint | None = None
    warnings: list[str] = field(default_factory=list)
    error: str = ""


def _strip_chapter_markers(stem: str) -> str:
    cleaned = stem
    for pattern in (*CHAPTER_PATTERNS, *VOLUME_PATTERNS):
        cleaned = pattern.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip(" \t\r\n._-–—,:;|")


def _series_from_name(name: str) -> str:
    cleaned = _strip_chapter_markers(name)
    if not cleaned or cleaned.lower() in GENERIC_PARENTS or re.fullmatch(_NUM, cleaned):
        return ""
    return cleaned


def _fast_chapter_status(
    work_dir: Path | None,
    series: str,
    chapter: str,
    *,
    active_keys: set[tuple[str, str]] | None = None,
    skip_checkpoints: bool = False,
) -> str:
    if active_keys and series and chapter and (slug(series), slug(chapter)) in active_keys:
        return "running"
    if work_dir is None:
        return "new"
    ws = Workspace(work_dir, series, chapter)
    if ws.report_path.exists():
        return "done"
    if skip_checkpoints or not ws.checkpoint_db.exists():
        return "new"
    from .config import fake_config
    from .gui.services import pending_stage

    pending = pending_stage(fake_config(str(work_dir)), series, chapter)
    if pending == "human_review":
        return "review"
    if pending is not None:
        return "stopped"
    return "new"


def refresh_plan_statuses(
    plan: InputPlan,
    *,
    work_dir: str | Path = "",
    series: str = "",
    active_chapters: Iterable[tuple[str, str]] | None = None,
    skip_checkpoints: bool = False,
    rerun: bool = False,
) -> None:
    """Recompute ``item.status`` and ``item.included`` on an existing ``InputPlan``."""
    target_series = series.strip()
    active_keys = (
        {(slug(s), slug(c)) for s, c in active_chapters if s and c} if active_chapters else set()
    )
    work_path = Path(work_dir) if work_dir else None
    for item in plan.chapters:
        if not target_series:
            item.status = "new"
        else:
            ch = (
                plan.suggested_chapter
                if plan.kind == "single_chapter_folder"
                else item.source.chapter
            )
            item.status = _fast_chapter_status(
                work_path,
                target_series,
                ch,
                active_keys=active_keys,
                skip_checkpoints=skip_checkpoints,
            )
        item.included = True if rerun else item.status != "done"


def _file_sizes(files: list[Path]) -> list[tuple[int, int]]:
    sizes: list[tuple[int, int]] = []
    for file in files[:SAMPLE_PAGES]:
        try:
            with Image.open(file) as image:
                sizes.append(image.size)
        except (OSError, SyntaxError, ValueError):
            continue
    return sizes


def inspect_input(
    source: str | Path = "",
    files: Sequence[str | Path] | None = None,
    *,
    work_dir: str | Path = "",
    series_override: str = "",
    active_chapters: Iterable[tuple[str, str]] | None = None,
    skip_checkpoints: bool = False,
) -> InputPlan:
    """Inspect a dropped/picked folder, archive, or image file list without writing to disk."""
    if files:
        valid = [
            Path(f) for f in files if Path(f).is_file() and Path(f).suffix.lower() in IMAGE_EXTS
        ]
        if not valid:
            return InputPlan(kind="empty", error="No supported image files were selected.")
        ordered = sorted(valid, key=natural_key)
        return InputPlan(
            kind="image_files",
            files=ordered,
            mode_hint=hint_from_sizes(_file_sizes(ordered)),
        )

    cleaned = str(source).strip().strip('"')
    if not cleaned:
        return InputPlan(kind="empty", error="Select a folder, .cbz/.zip archive, or image files.")
    path = Path(cleaned)
    if not path.exists():
        return InputPlan(kind="empty", error=f"Input path not found: {path}")

    items: list[ChapterPlanItem] = []
    warnings: list[str] = []
    suggested_series = ""
    suggested_chapter = "1"
    hint: ModeHint | None = None

    if is_archive(path):
        try:
            _, info = archive_info(path)
            src = describe(path)
        except (zipfile.BadZipFile, OSError) as exc:
            return InputPlan(kind="empty", error=f"Could not read archive {path.name}: {exc}")
        if not src.pages:
            return InputPlan(kind="empty", error=f"No page images found in {path.name}.")
        kind = "single_archive"
        suggested_series = info.series.strip() or _series_from_name(path.stem)
        suggested_chapter = src.chapter
        hint = suggest_for_input(path)
        items = [ChapterPlanItem(source=src)]
    elif path.is_dir():
        try:
            entries = list(path.iterdir())
        except OSError as exc:
            return InputPlan(kind="empty", error=f"Could not read folder {path.name}: {exc}")

        def _is_child_chapter(entry: Path) -> bool:
            try:
                return is_archive(entry) or (entry.is_dir() and bool(folder_pages(entry)))
            except OSError:
                return False

        has_child_chapters = any(_is_child_chapter(p) for p in entries)
        if has_child_chapters:
            from .chapter_queue import check_plan

            found: list[ChapterSource] = []
            for p in entries:
                if not _is_child_chapter(p):
                    continue
                try:
                    found.append(describe(p))
                except (zipfile.BadZipFile, OSError) as exc:
                    warnings.append(f"Skipped {p.name}: {exc}")
            if not found:
                msg = (
                    f"No readable chapters found in {path.name}: {'; '.join(warnings)}"
                    if warnings
                    else "No page images or chapters found in this folder."
                )
                return InputPlan(kind="empty", warnings=warnings, error=msg)
            found.sort(key=ChapterSource.sort_key)
            kind = "series_folder"
            suggested_series = "" if path.name.lower() in GENERIC_PARENTS else path.name
            warnings.extend(check_plan(found))
            hint = suggest_for_input(found[0].path)
            items = [ChapterPlanItem(source=c) for c in found]
        else:
            try:
                root_pages = folder_pages(path)
            except OSError as exc:
                return InputPlan(kind="empty", error=f"Could not read folder {path.name}: {exc}")
            if root_pages:
                src = describe(path)
                kind = "single_chapter_folder"
                parsed = parse_chapter(path.name)
                parent = path.parent
                parent_ok = (
                    bool(parent.name)
                    and parent != parent.parent
                    and parent.name.lower() not in GENERIC_PARENTS
                )
                if parsed and parent_ok:
                    suggested_series = parent.name
                    suggested_chapter = parsed
                else:
                    suggested_series = _series_from_name(path.name)
                    suggested_chapter = parsed or "1"
                hint = suggest_for_input(path)
                items = [ChapterPlanItem(source=src)]
            else:
                return InputPlan(
                    kind="empty", error="No page images or chapters found in this folder."
                )
    else:
        return InputPlan(
            kind="empty", error=f"Unsupported input (expected folder or .cbz/.zip): {path.name}"
        )

    plan = InputPlan(
        kind=kind,
        chapters=items,
        suggested_series=suggested_series,
        suggested_chapter=suggested_chapter,
        mode_hint=hint,
        warnings=warnings,
    )
    target_series = series_override.strip() or suggested_series
    if work_dir and target_series and items:
        refresh_plan_statuses(
            plan,
            work_dir=work_dir,
            series=target_series,
            active_chapters=active_chapters,
            skip_checkpoints=skip_checkpoints,
        )
    return plan
