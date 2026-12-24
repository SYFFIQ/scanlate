"""Raw prep (the raw provider): normalise input images into numbered PNG pages.

Small raws are upscaled first (`vision.upscale`: Lanczos, or a Real-ESRGAN model), so
the detector, OCR and lettering work at a useful resolution. Tall webtoon strips are then
cut at blank rows so the detector sees page-sized images.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..chapters import STAGE_DIR, is_archive, stage_pages
from ..deps import Deps
from ..vision.upscale import target_size
from ..workspace import IMAGE_EXTS, natural_key


def find_gutter_bands(
    gray: np.ndarray, min_height: int = 12, std_threshold: float = 3.5
) -> list[tuple[int, int]]:
    """Contiguous horizontal bands of uniform rows (blank gutters between webtoon panels).

    Requires both low per-row standard deviation and minimal row-to-row brightness jump so
    vertical gradients or thin gaps between text lines inside a bubble are not treated as
    gutters (D53)."""
    height = gray.shape[0]
    if height < min_height:
        return []
    row_std = gray.std(axis=1)
    row_mean = gray.mean(axis=1)
    same_prev = np.ones(height, dtype=bool)
    same_prev[1:] = np.abs(np.diff(row_mean)) < std_threshold
    uniform = (row_std < std_threshold) & same_prev
    bands: list[tuple[int, int]] = []
    start: int | None = None
    for y, ok in enumerate(uniform):
        if ok and start is None:
            start = y
        elif not ok and start is not None:
            if y - start >= min_height:
                bands.append((start, y))
            start = None
    if start is not None and height - start >= min_height:
        bands.append((start, height))
    return bands


def choose_gutter_cut(
    gray: np.ndarray,
    target: int,
    min_height: int = 12,
    std_threshold: float = 3.5,
    tolerance: float = 0.45,
    max_ratio: float = 2.2,
    *,
    force: bool = False,
) -> int | None:
    """Pick a cut row inside a blank gutter near `target` height (D53).

    Returns None when no gutter is found yet and the strip is still shorter than
    `target * max_ratio` (so the caller can append the next slice instead of cutting
    through a bubble). Falls back to the lowest-variance row only when the strip exceeds
    `target * max_ratio` with no blank gutter at all."""
    height = gray.shape[0]
    if height <= int(target * (1 + tolerance)):
        return None
    bands = find_gutter_bands(gray, min_height, std_threshold)
    mids = [(a + b) // 2 for a, b in bands]
    pref_lo = max(min_height, int(target * (1 - tolerance)))
    pref_hi = min(height - min_height, int(target * (1 + tolerance)))
    preferred = [m for m in mids if pref_lo <= m <= pref_hi]
    if preferred:
        return min(preferred, key=lambda m: abs(m - target))
    wide_lo = max(min_height, int(target * 0.45))
    wide_hi = min(height - min_height, int(target * max_ratio))
    wider = [m for m in mids if wide_lo <= m <= wide_hi]
    if wider:
        return min(wider, key=lambda m: abs(m - target))
    if not force and height <= int(target * max_ratio):
        return None
    # No blank gutter exists in range: cut at the quietest row near target rather than stall.
    lo = max(1, int(target * 0.65))
    hi = min(height - 1, int(target * 1.35))
    if hi <= lo:
        return min(target, height - 1)
    row_std = gray[lo:hi].std(axis=1)
    return lo + int(np.argmin(row_std))


def _vstack(top: Image.Image, bottom: Image.Image) -> Image.Image:
    joined = Image.new("RGB", (top.width, top.height + bottom.height))
    joined.paste(top, (0, 0))
    joined.paste(bottom, (0, top.height))
    return joined


def stitch_and_split(
    images: Iterable[Image.Image],
    target: int,
    min_gutter: int = 12,
    std_threshold: float = 3.5,
    max_ratio: float = 2.2,
) -> list[Image.Image]:
    """D53: stitch consecutive equal-width webtoon slices and cut only at blank gutters.

    Streams slices through a rolling vertical buffer so long chapters stay small in RAM
    while bubbles split across slice edges are rejoined before cutting."""
    pages: list[Image.Image] = []
    buf: Image.Image | None = None

    def drain(final: bool) -> None:
        nonlocal buf
        while buf is not None:
            gray = np.asarray(buf.convert("L"))
            cut = choose_gutter_cut(
                gray,
                target,
                min_height=min_gutter,
                std_threshold=std_threshold,
                max_ratio=max_ratio,
                force=final,
            )
            if cut is None:
                break
            pages.append(buf.crop((0, 0, buf.width, cut)))
            buf = buf.crop((0, cut, buf.width, buf.height))
            if buf.height == 0:
                buf = None
        if final and buf is not None:
            pages.append(buf)
            buf = None

    for image in images:
        if buf is not None and image.width != buf.width:
            drain(final=True)
        buf = image if buf is None else _vstack(buf, image)
        drain(final=False)
    drain(final=True)
    return pages


def find_cut_rows(gray: np.ndarray, target: int, tolerance: float = 0.35) -> list[int]:
    """Row indices where a tall strip can be cut: uniform rows closest to each target height."""
    height = gray.shape[0]
    blank = gray.std(axis=1) < 3.0
    cuts: list[int] = []
    start = 0
    while height - start > target * (1 + tolerance):
        low = start + int(target * (1 - tolerance))
        high = min(start + int(target * (1 + tolerance)), height - 1)
        candidates = np.nonzero(blank[low:high])[0] + low
        if len(candidates):
            cut = int(candidates[np.argmin(np.abs(candidates - (start + target)))])
        else:
            cut = start + target  # no gutter in range: cut anyway rather than stall
        cuts.append(cut)
        start = cut
    return cuts


def split_tall(image: Image.Image, target: int) -> list[Image.Image]:
    if image.height <= max(target * 1.6, image.width * 3):
        return [image]
    cuts = find_cut_rows(np.asarray(image.convert("L")), target)
    bounds = [0, *cuts, image.height]
    return [image.crop((0, a, image.width, b)) for a, b in zip(bounds, bounds[1:], strict=False)]


def scale_truth(items: list[dict[str, Any]], sx: float, sy: float) -> list[dict[str, Any]]:
    """Ground-truth boxes (demo, OpenMantra sidecars) moved onto an upscaled page."""
    out = []
    for item in items:
        box = item["bbox"]
        scaled = {
            "x1": round(box["x1"] * sx),
            "y1": round(box["y1"] * sy),
            "x2": round(box["x2"] * sx),
            "y2": round(box["y2"] * sy),
        }
        out.append({**item, "bbox": scaled})
    return out


def upscale(deps: Deps, image: Image.Image) -> Image.Image:
    vision = deps.cfg.vision
    if vision.upscale == "none":
        return image
    size = target_size(image.size, vision.upscale_min_width, vision.upscale_max_factor)
    upscaler = deps.upscaler
    if size == image.size or upscaler is None:
        return image
    return upscaler.upscale(image, size)


def list_images(input_dir: Path) -> list[Path]:
    files = [p for p in input_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS]
    return sorted(files, key=natural_key)


def run(deps: Deps, input_dir: str | Path) -> list[str]:
    """Copy raws into the workspace. Returns page ids in reading order. The input is a
    folder of images or a `.cbz`/`.zip` archive, which is unpacked into the chapter's
    `source/` folder first."""
    src_dir = Path(input_dir)
    if is_archive(src_dir):
        deps.ws.save_run_settings(source=src_dir.stem)
        src_dir = stage_pages(src_dir, deps.ws.root / STAGE_DIR)
    elif src_dir.is_dir() and src_dir.resolve() != (deps.ws.root / STAGE_DIR).resolve():
        deps.ws.save_run_settings(source=src_dir.name)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Input folder not found: {src_dir}")
    files = list_images(src_dir)
    if not files:
        raise FileNotFoundError(f"No images ({', '.join(sorted(IMAGE_EXTS))}) in {src_dir}")
    # A run from scratch starts from an empty chapter: a rerun with fewer pages used to
    # leave the old run's last page scripts behind, and every later stage read them (D6).
    deps.ws.reset_pages(keep=src_dir)
    deps.ws.ensure()
    vision = deps.cfg.vision
    page_ids: list[str] = []
    has_truth = any(f.with_suffix(".truth.json").exists() for f in files)
    if vision.stitch_strips and vision.split_tall_pages and not has_truth:
        stitched = stitch_and_split(
            (upscale(deps, Image.open(f).convert("RGB")) for f in files),
            target=vision.split_target_height,
            min_gutter=vision.gutter_min_height,
            std_threshold=vision.gutter_std_threshold,
        )
        for part in stitched:
            page_id = f"p{len(page_ids) + 1:03d}"
            part.save(deps.ws.image_path("raw", page_id))
            page_ids.append(page_id)
        return page_ids
    for file in files:
        image = Image.open(file).convert("RGB")
        original = image.size
        image = upscale(deps, image)
        parts = (
            split_tall(image, vision.split_target_height) if vision.split_tall_pages else [image]
        )
        truth = file.with_suffix(".truth.json")
        for part in parts:
            page_id = f"p{len(page_ids) + 1:03d}"
            dest = deps.ws.image_path("raw", page_id)
            part.save(dest)
            if truth.exists() and len(parts) == 1:  # demo/test ground truth travels with the page
                items = json.loads(truth.read_text(encoding="utf-8"))
                if image.size != original:
                    sx, sy = image.width / original[0], image.height / original[1]
                    items = scale_truth(items, sx, sy)
                dest.with_suffix(".truth.json").write_text(
                    json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            page_ids.append(page_id)
    return page_ids
