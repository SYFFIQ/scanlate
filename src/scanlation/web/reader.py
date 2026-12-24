"""The reader (phase 6): a finished chapter as a reader sees it.

- One page, or a two-page spread with the cover alone and the right page first for a
  right-to-left book.
- Vertical scrolling for manhwa and webtoon strips.
- ← turns to the next page in a right-to-left book (→ in a left-to-right one).
- A thumbnail strip, a held key (R) that shows the raw page under the cursor's page, and
  "open this page in Review".

Pages are shown with plain <img> tags pointing at Gradio's file route, so the browser
loads and caches them itself and the held key is handled in the browser alone.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from urllib.parse import quote

from ..cbz import reads_right_to_left
from ..gui import services
from ..gui.services import ChapterView

FILE_ROUTE = "/gradio_api/file="
LAYOUTS = ("One page", "Two-page spread", "Vertical scroll")


@dataclass
class ReaderPage:
    page_id: str
    shown: str  # typeset, else clean, else raw
    raw: str


def reader_pages(view: ChapterView) -> list[ReaderPage]:
    out = []
    for page in sorted(view.pages, key=lambda p: p.index):
        raw = services.image_path(view.ws, page, "raw")
        shown = next(
            (
                p
                for kind in ("typeset", "clean", "raw")
                if (p := services.image_path(view.ws, page, kind))
            ),
            None,
        )
        if shown is not None:
            out.append(ReaderPage(page.page_id, str(shown), str(raw or shown)))
    return out


def right_to_left(view: ChapterView) -> bool:
    return bool(view.pages) and reads_right_to_left(view.pages[0])


def default_layout(view: ChapterView) -> str:
    """Vertical scroll for manhwa and tall strips, else one page."""
    if not view.pages:
        return LAYOUTS[0]
    if view.pages[0].mode == "manhwa":
        return LAYOUTS[2]
    ratios = [p.height / p.width for p in view.pages if p.width]
    return LAYOUTS[2] if ratios and median(ratios) > 2.2 else LAYOUTS[0]


def spread_of(index: int, count: int) -> list[int]:
    """The pages shown together with page `index` in a two-page spread: the cover alone,
    then 2-3, 4-5, ... (in page order; the caller puts them right to left)."""
    if count <= 0:
        return []
    index = max(0, min(index, count - 1))
    if index == 0:
        return [0]
    first = index if index % 2 == 1 else index - 1
    return [i for i in (first, first + 1) if i < count]


def shown_indices(index: int, count: int, layout: str) -> list[int]:
    if count <= 0:
        return []
    if layout == LAYOUTS[2]:
        return list(range(count))
    if layout == LAYOUTS[1]:
        return spread_of(index, count)
    return [max(0, min(index, count - 1))]


def turn(index: int, count: int, layout: str, forward: bool) -> int:
    """The page to show after turning forward or back."""
    if count <= 0:
        return 0
    if layout == LAYOUTS[1]:
        shown = spread_of(index, count)
        target = shown[-1] + 1 if forward else shown[0] - 1
    else:
        target = index + (1 if forward else -1)
    return max(0, min(target, count - 1))


def key_turn(index: int, count: int, layout: str, key: str, rtl: bool) -> int:
    """An arrow key: ← is the next page in a right-to-left book, → in a left-to-right one."""
    forward = (key == "ArrowLeft") == rtl
    return turn(index, count, layout, forward)


def file_url(path: str) -> str:
    """The URL Gradio serves a local file at (the work folder is in allowed_paths). The
    file's time is added so an edited page is not shown from the browser's cache."""
    target = Path(path)
    stamp = int(target.stat().st_mtime) if target.exists() else 0
    return f"{FILE_ROUTE}{quote(target.resolve().as_posix(), safe='/:')}?v={stamp}"


def reader_html(pages: list[ReaderPage], indices: list[int], layout: str, rtl: bool) -> str:
    """The pages to show. Each page carries its raw page under it; holding R shows the raw
    (the page's script adds the class while the key is down)."""
    if not pages or not indices:
        return "<div class='reader-empty'>No pages to read yet.</div>"
    order = list(indices)
    if layout == LAYOUTS[1] and rtl:
        order.reverse()  # the right page first: drawn on the right
    figures = []
    for i in order:
        page = pages[i]
        figures.append(
            f"<figure class='reader-page' data-page='{i}'>"
            f"<img class='typeset' src='{html.escape(file_url(page.shown))}' alt='Page {i + 1}'>"
            f"<img class='raw' src='{html.escape(file_url(page.raw))}' alt='Raw page {i + 1}'>"
            f"</figure>"
        )
    kind = {LAYOUTS[0]: "single", LAYOUTS[1]: "spread", LAYOUTS[2]: "scroll"}[layout]
    return f"<div class='reader reader-{kind}' id='reader'>{''.join(figures)}</div>"


def position_text(index: int, count: int, layout: str) -> str:
    if count <= 0:
        return ""
    if layout == LAYOUTS[2]:
        return f"{count} page(s)"
    shown = shown_indices(index, count, layout)
    pages = "–".join(str(i + 1) for i in shown)
    return f"Page {pages} of {count}"


def thumbnails(pages: list[ReaderPage]) -> list[tuple[str, str]]:
    return [(p.shown, str(i + 1)) for i, p in enumerate(pages)]


# The page's keyboard: arrows click the hidden turn buttons; R held shows the raw pages.
READER_JS = """
() => {
  if (window.__readerKeys) return;
  window.__readerKeys = true;
  const inReader = () => {
    const tab = document.querySelector('#reader-tab');
    return tab && tab.offsetParent !== null;
  };
  const typing = (e) => ['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName);
  document.addEventListener('keydown', (e) => {
    if (typing(e)) return;
    if (inReader() && (e.key === 'ArrowLeft' || e.key === 'ArrowRight')) {
      const id = e.key === 'ArrowLeft' ? '#reader-left' : '#reader-right';
      const button = document.querySelector(id);
      if (button) { button.click(); e.preventDefault(); }
    }
    if (inReader() && (e.key === 'r' || e.key === 'R')) {
      document.querySelectorAll('.reader').forEach((el) => el.classList.add('show-raw'));
    }
    const review = document.querySelector('#review-tab');
    if (review && review.offsetParent !== null && (e.key === 'j' || e.key === 'k')) {
      const button = document.querySelector(e.key === 'j' ? '#risky-next' : '#risky-prev');
      if (button) { button.click(); e.preventDefault(); }
    }
  });
  document.addEventListener('keyup', (e) => {
    if (e.key === 'r' || e.key === 'R') {
      document.querySelectorAll('.reader').forEach((el) => el.classList.remove('show-raw'));
    }
  });
}
"""

READER_CSS = """
.reader { display: flex; justify-content: center; gap: 0; background: #1e1e22; padding: 8px; }
.reader-scroll { flex-direction: column; align-items: center; gap: 0; }
.reader-page { position: relative; margin: 0; }
.reader-page img { display: block; max-height: 88vh; max-width: 100%; }
.reader-spread .reader-page img { max-width: 48vw; }
.reader-scroll .reader-page img { max-height: none; width: min(800px, 100%); }
.reader-page img.raw { display: none; }
.reader.show-raw .reader-page img.raw { display: block; }
.reader.show-raw .reader-page img.typeset { display: none; }
.reader-empty { padding: 3em; text-align: center; opacity: .7; }
#reader-left, #reader-right { min-width: 4em; }
"""
