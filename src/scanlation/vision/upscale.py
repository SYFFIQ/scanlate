"""Upscalers for raw prep: small raws are enlarged before detection, OCR and lettering.

LanczosUpscaler: plain resampling, no model. Sharper text boxes for the detector but no
    new detail.
EsrganUpscaler: any Real-ESRGAN-family .pth (for example RealESRGAN_x4plus_anime_6B or a
    manga-specific 2x model) loaded with spandrel, which detects the architecture from the
    weights. Runs in tiles so a long webtoon strip fits in VRAM.

Both return an image of exactly the requested size: a model's fixed scale (2x, 4x) is
followed by a Lanczos resize to the target.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .base import free_cuda, pick_device


def target_size(size: tuple[int, int], min_width: int, max_factor: float) -> tuple[int, int]:
    """The size a page should be upscaled to: width at least `min_width`, aspect kept,
    never more than `max_factor` times. Pages already wide enough keep their size."""
    width, height = size
    if width <= 0 or width >= min_width:
        return size
    factor = min(min_width / width, max_factor)
    return round(width * factor), round(height * factor)


class LanczosUpscaler:
    def upscale(self, image: Image.Image, size: tuple[int, int]) -> Image.Image:
        if image.size == size:
            return image.copy()
        return image.convert("RGB").resize(size, Image.Resampling.LANCZOS)

    def close(self) -> None:
        return None


def tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    """Start offsets of tiles of `tile` px covering `length` px, overlapping by `overlap`."""
    if length <= tile:
        return [0]
    stride = tile - overlap
    starts = list(range(0, length - tile, stride))
    starts.append(length - tile)
    return starts


def run_tiled(
    model: Any, array: np.ndarray, scale: int, tile: int, overlap: int, to_tensor: Any
) -> np.ndarray:
    """Upscale an H x W x 3 float32 [0, 1] array tile by tile with `model`, which maps a
    (1, 3, h, w) tensor to (1, 3, h*scale, w*scale). Overlaps are cropped half and half, so
    the seams fall inside tiles where the model saw context on both sides."""
    height, width = array.shape[:2]
    out = np.zeros((height * scale, width * scale, 3), dtype=np.float32)
    half = overlap // 2
    for y in tile_starts(height, tile, overlap):
        for x in tile_starts(width, tile, overlap):
            patch = array[y : y + tile, x : x + tile]
            result = model(to_tensor(patch))
            h, w = patch.shape[:2]
            # keep the inner part of the tile except at the image border
            top = 0 if y == 0 else half
            left = 0 if x == 0 else half
            bottom = h if y + h >= height else h - half
            right = w if x + w >= width else w - half
            out[
                (y + top) * scale : (y + bottom) * scale,
                (x + left) * scale : (x + right) * scale,
            ] = result[top * scale : bottom * scale, left * scale : right * scale]
    return out


class EsrganUpscaler:
    def __init__(
        self, model_path: str | Path, device: str = "auto", tile: int = 384, overlap: int = 32
    ):
        import torch
        from spandrel import ImageModelDescriptor, ModelLoader  # type: ignore[import-not-found]

        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Upscaler weights not found at {path}. Download a Real-ESRGAN .pth (see "
                "README) or set vision.upscale: lanczos."
            )
        self._torch = torch
        self.device = pick_device(device)
        self.tile, self.overlap = tile, overlap
        model = ModelLoader(device=self.device).load_from_file(str(path))
        if not isinstance(model, ImageModelDescriptor):
            raise ValueError(f"{path} is not an image-to-image (upscaling) model")
        self.model: Any = model.eval()
        self.scale = int(model.scale)

    def _to_tensor(self, patch: np.ndarray) -> Any:
        tensor = self._torch.from_numpy(np.ascontiguousarray(patch.transpose(2, 0, 1)))
        return tensor[None].to(self.device)

    def _run(self, tensor: Any) -> np.ndarray:
        with self._torch.no_grad():
            result = self.model(tensor)
        return result[0].permute(1, 2, 0).float().cpu().numpy()

    def upscale(self, image: Image.Image, size: tuple[int, int]) -> Image.Image:
        if image.size == size:
            return image.copy()
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        out = run_tiled(self._run, array, self.scale, self.tile, self.overlap, self._to_tensor)
        result = Image.fromarray((np.clip(out, 0, 1) * 255).round().astype(np.uint8))
        if result.size != size:
            result = result.resize(size, Image.Resampling.LANCZOS)
        return result

    def close(self) -> None:
        self.model = None
        free_cuda()
