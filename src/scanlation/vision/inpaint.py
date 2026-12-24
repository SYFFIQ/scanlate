"""Inpainters for the cleaner.

OpenCVInpainter: cv2.inpaint, no model. Fine for small regions on simple art.
LamaInpainter: TorchScript LaMa. Point `vision.lama_path` at anime-manga-big-lama.pt
(the AnimeMangaInpainting fine-tune exported by the IOPaint project).
DiffusionInpainter: Stable Diffusion inpainting (diffusers). Redraws text that sits on
detailed art, where LaMa smears. Slower, and it invents detail, so check its pages.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .base import free_cuda, pick_device


def mask_regions(
    binary: np.ndarray, context: int, join: int = 15
) -> Iterator[tuple[int, int, int, int]]:
    """(x1, y1, x2, y2) crops around each group of masked pixels, with room for context.

    Masked areas closer than `join` px are handled as one region. Each crop extends at
    least `context` px (or half the region's size) past the region on every side."""
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(binary, np.ones((join, join), np.uint8)), connectivity=8
    )
    height, width = binary.shape
    for i in range(1, count):
        x, y, w, h = (int(v) for v in stats[i][:4])
        margin = max(context, max(w, h) // 2)
        yield (
            max(0, x - margin),
            max(0, y - margin),
            min(width, x + w + margin),
            min(height, y + h + margin),
        )


class OpenCVInpainter:
    def __init__(self, radius: int = 5):
        self.radius = radius

    def inpaint(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if not mask.any():
            return image.copy()
        return cv2.inpaint(image, (mask > 0).astype(np.uint8) * 255, self.radius, cv2.INPAINT_TELEA)

    def close(self) -> None:
        return None


class LamaInpainter:
    """Runs LaMa on a crop around each masked region instead of the whole page.

    The model was trained at 512 px, and crops keep VRAM use small on a 10 GB card.
    """

    def __init__(self, model_path: str | Path, device: str = "auto", context: int = 96):
        import torch

        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"LaMa weights not found at {path}. Download anime-manga-big-lama.pt "
                "(link in README) or set vision.inpainter: opencv."
            )
        self._torch = torch
        self.device = pick_device(device)
        self.context = context
        self.model: Any = torch.jit.load(str(path), map_location=self.device).eval()

    def inpaint(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        out = image.copy()
        binary = (mask > 0).astype(np.uint8)
        if not binary.any():
            return out
        for x1, y1, x2, y2 in mask_regions(binary, self.context):
            region_mask = binary[y1:y2, x1:x2]
            result = self._run(out[y1:y2, x1:x2], region_mask)
            keep = region_mask.astype(bool)
            out[y1:y2, x1:x2][keep] = result[keep]
        return out

    def _run(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        torch = self._torch
        h, w = mask.shape
        pad_h, pad_w = (8 - h % 8) % 8, (8 - w % 8) % 8
        img = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="symmetric")
        msk = np.pad(mask, ((0, pad_h), (0, pad_w)), mode="symmetric")
        img_t = torch.from_numpy(img.transpose(2, 0, 1).astype(np.float32) / 255.0)
        msk_t = torch.from_numpy((msk > 0).astype(np.float32))[None]
        with torch.no_grad():
            res = self.model(img_t[None].to(self.device), msk_t[None].to(self.device))
        arr = res[0].permute(1, 2, 0).detach().cpu().numpy()
        return np.clip(arr * 255, 0, 255).astype(np.uint8)[:h, :w]

    def close(self) -> None:
        self.model = None
        free_cuda()


def model_size(width: int, height: int, side: int = 512) -> tuple[int, int]:
    """Size to run the diffusion model at: longest side `side`, both multiples of 8."""
    scale = side / max(width, height)
    return (
        max(8, int(round(width * scale / 8)) * 8),
        max(8, int(round(height * scale / 8)) * 8),
    )


def is_grey(image: np.ndarray, tolerance: int = 6) -> bool:
    """True for a black-and-white page (every pixel has R, G and B within `tolerance`)."""
    spread = image.max(axis=2).astype(np.int16) - image.min(axis=2).astype(np.int16)
    return bool((spread <= tolerance).mean() > 0.98)


class DiffusionInpainter:
    """Inpaints a crop around each masked region with Stable Diffusion, then pastes back only
    the masked pixels. Crops are run at 512 px (the model's size) and resized back; results
    on black-and-white pages are converted to grey so no colour tint creeps in."""

    def __init__(
        self,
        repo: str = "stable-diffusion-v1-5/stable-diffusion-inpainting",
        device: str = "auto",
        steps: int = 25,
        prompt: str = "",
        negative_prompt: str = "",
        seed: int = 0,
        context: int = 64,
        pipe: Any = None,  # an already loaded pipeline (tests pass a stand-in)
    ):
        self.device = pick_device(device)
        if pipe is None:
            import torch
            from diffusers import AutoPipelineForInpainting  # type: ignore[import-not-found]

            dtype = torch.float16 if self.device == "cuda" else torch.float32
            pipe = AutoPipelineForInpainting.from_pretrained(repo, torch_dtype=dtype).to(
                self.device
            )
            pipe.set_progress_bar_config(disable=True)
        self.pipe: Any = pipe
        self.steps, self.seed, self.context = steps, seed, context
        self.prompt, self.negative_prompt = prompt, negative_prompt

    def inpaint(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        out = image.copy()
        binary = (mask > 0).astype(np.uint8)
        if not binary.any():
            return out
        grey = is_grey(image)
        for x1, y1, x2, y2 in mask_regions(binary, self.context):
            crop, region_mask = out[y1:y2, x1:x2], binary[y1:y2, x1:x2]
            result = self._run(crop, region_mask, grey)
            keep = region_mask.astype(bool)
            out[y1:y2, x1:x2][keep] = result[keep]
        return out

    def _run(self, crop: np.ndarray, mask: np.ndarray, grey: bool) -> np.ndarray:
        height, width = mask.shape
        size = model_size(width, height)
        result = self.pipe(
            prompt=self.prompt,
            negative_prompt=self.negative_prompt,
            image=Image.fromarray(crop).resize(size, Image.Resampling.LANCZOS),
            mask_image=Image.fromarray(mask * 255).resize(size, Image.Resampling.NEAREST),
            width=size[0],
            height=size[1],
            num_inference_steps=self.steps,
            generator=self._generator(),
        ).images[0]
        result = result.resize((width, height), Image.Resampling.LANCZOS)
        if grey:
            result = result.convert("L")
        return np.asarray(result.convert("RGB"))

    def _generator(self) -> Any:
        """A seeded generator, so a rerun redraws the same pixels."""
        try:
            import torch
        except ImportError:
            return None
        return torch.Generator(device=self.device).manual_seed(self.seed)

    def close(self) -> None:
        self.pipe = None
        free_cuda()
