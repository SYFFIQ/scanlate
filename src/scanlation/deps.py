"""Everything the agents share for one chapter run, with lazy model loading.

Vision models load on first use and are released between phases, so the detector,
OCR and LaMa never sit in VRAM next to an LLM (stage batching on a 10 GB card).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import Config, resolve_models
from .memory import SeriesMemory
from .router import Router, build_router
from .vision import (
    Detector,
    Inpainter,
    Ocr,
    PanelDetector,
    SpeakerFinder,
    Upscaler,
    build_detector,
    build_inpainter,
    build_magi,
    build_ocr,
    build_panel_detector,
    build_upscaler,
)
from .workspace import Workspace


@dataclass
class Deps:
    cfg: Config
    ws: Workspace
    router: Router
    memory: SeriesMemory
    _detector: Detector | None = field(default=None, repr=False)
    _ocr: Ocr | None = field(default=None, repr=False)
    _inpainter: Inpainter | None = field(default=None, repr=False)
    _panels: PanelDetector | None = field(default=None, repr=False)
    _upscaler: Upscaler | None = field(default=None, repr=False)
    _magi: Any = field(default=None, repr=False)  # one Magi v2 model for every step using it
    _paddle: Any = field(default=None, repr=False)  # shared PaddleProcess when detector+ocr=paddle

    def _shared_paddle(self) -> Any:
        if self.cfg.vision.detector != "paddle" or self.cfg.vision.ocr != "paddle":
            return None
        if self._paddle is None:
            import sys

            from .config import paddle_python
            from .vision.ocr import PADDLE_LANGS
            from .vision.paddle import PaddleProcess, _same_python

            py = paddle_python(self.cfg)
            use_proc = bool(self.cfg.paddle_python) and not _same_python(py)
            if not use_proc and not _same_python(py):
                use_proc = "paddleocr" not in sys.modules
                if use_proc:
                    try:
                        __import__("paddleocr")
                        use_proc = False
                    except ImportError:
                        pass
            if use_proc:
                lang = self.cfg.vision.paddle_lang or PADDLE_LANGS.get(
                    self.cfg.pipeline.source_lang
                )
                if lang:
                    self._paddle = PaddleProcess(
                        py, lang, self.cfg.vision.device, self.ws.root / "paddle.log"
                    )
        return self._paddle

    @property
    def detector(self) -> Detector:
        if self._detector is None:
            if self.cfg.vision.detector == "paddle":
                self._detector = build_detector(
                    self.cfg,
                    self.router,
                    log_path=self.ws.root / "paddle.log",
                    paddle_process=self._shared_paddle(),
                )
            else:
                self._detector = build_detector(self.cfg, self.router)
        return self._detector

    @property
    def ocr(self) -> Ocr:
        if self._ocr is None:
            if self.cfg.vision.ocr == "paddle":
                self._ocr = build_ocr(
                    self.cfg,
                    self.router,
                    log_path=self.ws.root / "paddle.log",
                    paddle_process=self._shared_paddle(),
                )
            else:
                self._ocr = build_ocr(self.cfg, self.router)
        return self._ocr

    @property
    def inpainter(self) -> Inpainter:
        if self._inpainter is None:
            self._inpainter = build_inpainter(self.cfg)
        return self._inpainter

    @property
    def magi(self) -> Any:
        if self._magi is None:
            self._magi = build_magi(self.cfg, self.ws.root / "magi.log")
        return self._magi

    @property
    def panels(self) -> PanelDetector | None:
        if self.cfg.vision.reading_order == "panels" and self.cfg.vision.panel_detector == "magi":
            return self.magi
        if self._panels is None:
            self._panels = build_panel_detector(self.cfg)
        return self._panels

    @property
    def fallback_detector(self) -> Detector | None:
        """The detector run when the first one misses text (`vision.detector_fallback`)."""
        if self.cfg.vision.detector_fallback == "magi":
            return self.magi
        if self.cfg.vision.detector_fallback == "vlm":
            from .vision.detector import VlmGroundingDetector

            return VlmGroundingDetector(self.router)
        return None

    @property
    def speakers(self) -> SpeakerFinder | None:
        return self.magi if self.cfg.vision.speakers == "magi" else None

    @property
    def upscaler(self) -> Upscaler | None:
        if self._upscaler is None:
            self._upscaler = build_upscaler(self.cfg)
        return self._upscaler

    def release_vision(self) -> None:
        for name in ("_detector", "_ocr", "_inpainter", "_panels", "_upscaler", "_magi", "_paddle"):
            model = getattr(self, name)
            if model is not None:
                model.close()
                setattr(self, name, None)

    def release_llms(self) -> None:
        self.router.unload_all()

    def close(self) -> None:
        self.release_vision()
        self.memory.close()


def build_deps(
    cfg: Config,
    series: str,
    chapter: str,
    *,
    router: Router | None = None,
    memory: SeriesMemory | None = None,
    detector: Detector | None = None,
    ocr: Ocr | None = None,
    inpainter: Inpainter | None = None,
) -> Deps:
    cfg = resolve_models(cfg)  # translator choice and the cross-family QC rule (D9)
    ws = Workspace(cfg.work_dir, series, chapter)
    ws.ensure()
    if memory is None:
        if not cfg.pipeline.use_memory:
            path = ":memory:"  # the "no memory" ablation runs against an empty database
        elif ws.pinned_memory_db.exists():
            path = ws.pinned_memory_db  # rerun pinned to an "after chapter N" snapshot
        else:
            path = ws.memory_db
        memory = SeriesMemory(path)
    memory.ensure_series(series, cfg.pipeline.source_lang, cfg.pipeline.target_lang, cfg.mode)
    from .modes import default_style_guide, is_retired_style_guide

    # A new series starts from its mode's style guide; one still on a retired default (D39:
    # example names that leaked into speakers) moves to the current default.
    stored = memory.style_guide()
    if not stored or is_retired_style_guide(cfg.mode, stored):
        guide = default_style_guide(cfg.mode)
        if guide:
            memory.set_style_guide(guide)
    return Deps(
        cfg=cfg,
        ws=ws,
        router=router or build_router(cfg, ws.calls_log),
        memory=memory,
        _detector=detector,
        _ocr=ocr,
        _inpainter=inpainter,
    )
