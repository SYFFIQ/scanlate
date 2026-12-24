"""Factories that turn the vision config into detector / OCR / inpainter objects.

Heavy imports (torch, transformers, manga_ocr) happen inside the constructors, so the
rest of the pipeline and the tests run without them.
"""

from __future__ import annotations

from pathlib import Path

from ..config import Config, paddle_python, tools_python
from ..router import Router
from .base import Detector, Inpainter, Ocr, PanelDetector, SpeakerFinder, Upscaler


def build_detector(
    cfg: Config,
    router: Router | None = None,
    *,
    log_path: Path | None = None,
    paddle_process: object | None = None,
) -> Detector:
    vision = cfg.vision
    if vision.detector == "contour":
        from .detector import ContourDetector

        return ContourDetector()
    if vision.detector == "vlm":
        if router is None:
            raise ValueError("vision.detector: vlm requires a model router")
        from .detector import VlmGroundingDetector

        return VlmGroundingDetector(router)
    if vision.detector == "paddle":
        from .paddle import PaddleLineDetector

        return PaddleLineDetector(
            cfg.pipeline.source_lang,
            vision.device,
            vision.paddle_lang,
            python=paddle_python(cfg),
            log_path=log_path,
            process=paddle_process,  # type: ignore[arg-type]
            explicit_python=bool(cfg.paddle_python),
        )
    from .detector import RTDetrDetector

    return RTDetrDetector(vision.detector_repo, vision.det_threshold, vision.device)


def build_ocr(
    cfg: Config,
    router: Router,
    *,
    log_path: Path | None = None,
    paddle_process: object | None = None,
) -> Ocr:
    vision = cfg.vision
    if vision.ocr == "sidecar":
        from .ocr import SidecarOcr

        return SidecarOcr()
    if vision.ocr == "vlm":
        from .ocr import VlmOcr

        return VlmOcr(router, cfg.pipeline.source_lang)
    if vision.ocr == "paddle":
        from .ocr import PaddleOcrReader

        return PaddleOcrReader(
            cfg.pipeline.source_lang,
            vision.device,
            vision.paddle_lang,
            python=paddle_python(cfg),
            log_path=log_path,
            process=paddle_process,
            explicit_python=bool(cfg.paddle_python),
        )
    if cfg.pipeline.source_lang != "ja":
        raise ValueError(
            f"manga-ocr only reads Japanese, but pipeline.source_lang is "
            f"'{cfg.pipeline.source_lang}'. Set vision.ocr: paddle (Korean, Chinese) "
            "or vision.ocr: vlm."
        )
    from .ocr import MangaOcrReader

    return MangaOcrReader()


def build_panel_detector(cfg: Config) -> PanelDetector | None:
    """None when panel ordering is off (`vision.reading_order: rows`)."""
    if cfg.vision.reading_order != "panels":
        return None
    from .panels import XYCutPanels

    return XYCutPanels()


def build_magi(cfg: Config, log_path: Path | None = None):
    """Magi v2 (panels, text boxes, speaker links), loaded once for every step that uses it,
    in the tools venv's Python (transformers 4, D7). Its output goes to `log_path`."""
    from .magi import MagiV2

    vision = cfg.vision
    return MagiV2(
        vision.magi_repo,
        vision.device,
        vision.magi_character_bank,
        python=tools_python(cfg),
        log_path=log_path,
    )


def build_upscaler(cfg: Config) -> Upscaler | None:
    """None when raw prep does not upscale (`vision.upscale: none`)."""
    vision = cfg.vision
    if vision.upscale == "none":
        return None
    if vision.upscale == "lanczos":
        from .upscale import LanczosUpscaler

        return LanczosUpscaler()
    from .upscale import EsrganUpscaler

    return EsrganUpscaler(vision.upscaler_path, vision.device)


def build_inpainter(cfg: Config) -> Inpainter:
    vision = cfg.vision
    if vision.inpainter == "opencv":
        from .inpaint import OpenCVInpainter

        return OpenCVInpainter()
    if vision.inpainter == "diffusion":
        from .inpaint import DiffusionInpainter

        return DiffusionInpainter(
            vision.diffusion_repo,
            vision.device,
            steps=vision.diffusion_steps,
            prompt=vision.diffusion_prompt,
            negative_prompt=vision.diffusion_negative,
        )
    from .inpaint import LamaInpainter

    return LamaInpainter(vision.lama_path, vision.device)


__all__ = [
    "Detector",
    "Inpainter",
    "Ocr",
    "PanelDetector",
    "SpeakerFinder",
    "Upscaler",
    "build_detector",
    "build_inpainter",
    "build_magi",
    "build_ocr",
    "build_panel_detector",
    "build_upscaler",
]
