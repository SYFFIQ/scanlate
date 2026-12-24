"""PaddleOCR subprocess worker (`.venv-ko`), `PaddleLineDetector` (General image),
and `doctor.check_paddle_python`. No GPU and no real Paddle installation needed."""

from __future__ import annotations

import functools
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from scanlation import doctor
from scanlation.config import Config, fake_config, paddle_python
from scanlation.deps import build_deps
from scanlation.modes import apply_mode, get_mode
from scanlation.schema import BBox
from scanlation.vision import build_detector, build_ocr
from scanlation.vision import paddle as paddle_module
from scanlation.vision.ocr import PaddleOcrReader
from scanlation.vision.paddle import PaddleError, PaddleLineDetector, PaddleProcess

from .conftest import SERIES


def test_paddle_python_prefers_config_then_venv_ko_then_current(tmp_path: Path):
    cfg = Config()
    assert paddle_python(cfg, root=tmp_path) == sys.executable

    fake_py = tmp_path / ".venv-ko" / ("Scripts" if sys.platform == "win32" else "bin")
    fake_py.mkdir(parents=True)
    exe = fake_py / ("python.exe" if sys.platform == "win32" else "python")
    exe.write_text("", encoding="utf-8")
    assert paddle_python(cfg, root=tmp_path) == str(exe)

    cfg.paddle_python = "/custom/ko/python"
    assert paddle_python(cfg, root=tmp_path) == "/custom/ko/python"


def test_paddle_process_runs_scripted_worker_and_logs_stdout_noise(tmp_path: Path):
    log = tmp_path / "paddle.log"
    proc = PaddleProcess(
        sys.executable,
        "korean",
        "cpu",
        log_path=log,
        extra_args=("--scripted",),
    )
    try:
        assert proc.info["scripted"] is True
        assert proc.info["lang"] == "korean"
        texts, scores, boxes = proc.predict(Image.new("RGB", (200, 120), "white"))
        assert texts == ["하나 선배!", "기다려요,"]
        assert len(scores) == 2 and len(boxes) == 2
    finally:
        proc.close()

    with pytest.raises(PaddleError, match="closed"):
        proc.predict(Image.new("RGB", (60, 60), "white"))
    log_text = log.read_text("utf-8")
    assert "paddle_worker.py" in log_text and "noisy paddle stdout line" in log_text


def test_paddle_ocr_reader_uses_subprocess_worker_when_paddleocr_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    scripted = functools.partial(PaddleProcess, extra_args=("--scripted",))
    monkeypatch.setattr(paddle_module, "PaddleProcess", scripted)
    # Pretend `.venv-ko` is a different interpreter path while running this Python.
    monkeypatch.setattr(paddle_module, "_same_python", lambda py: False)
    monkeypatch.setitem(sys.modules, "paddleocr", None)

    reader = PaddleOcrReader("ko", device="cpu", python=sys.executable, log_path=tmp_path / "p.log")
    try:
        res = reader.read(Image.new("RGB", (200, 200), "white"), BBox(x1=10, y1=10, x2=180, y2=140))
        assert res.text == "기다려요, 하나 선배!"
        assert res.conf is not None and res.conf > 0.9
    finally:
        reader.close()


def test_paddle_line_detector_groups_stacked_lines_into_blocks(tmp_path: Path):
    proc = PaddleProcess(
        sys.executable,
        "en",
        "cpu",
        log_path=tmp_path / "det.log",
        extra_args=("--scripted",),
    )
    try:
        detector = PaddleLineDetector("en", process=proc)
        dets = detector.detect(Image.new("RGB", (500, 400), "white"))
        # First two stacked lines (y=40..70 and y=80..110) merge; third (y=320..350) stays separate.
        assert len(dets) == 2
        assert all(d.label == "text_free" and d.source == "paddle" for d in dets)
        assert dets[0].bbox == BBox(x1=100, y1=40, x2=380, y2=110)
        assert dets[1].bbox == BBox(x1=100, y1=320, x2=280, y2=350)
    finally:
        proc.close()


def test_deps_shares_single_paddle_process_for_general_mode_detector_and_ocr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    started: list[PaddleProcess] = []
    real_cls = PaddleProcess

    def make_proc(*args: Any, **kwargs: Any) -> PaddleProcess:
        proc = real_cls(*args, extra_args=("--scripted",), **kwargs)
        started.append(proc)
        return proc

    monkeypatch.setattr(paddle_module, "PaddleProcess", make_proc)
    monkeypatch.setattr(paddle_module, "_same_python", lambda py: False)
    monkeypatch.setitem(sys.modules, "paddleocr", None)

    cfg = fake_config(str(tmp_path / "work"))
    cfg.pipeline.source_lang = "en"
    cfg.vision.detector = "paddle"
    cfg.vision.ocr = "paddle"
    cfg.paddle_python = sys.executable

    deps = build_deps(cfg, SERIES, "1")
    try:
        det = deps.detector
        ocr = deps.ocr
        assert isinstance(det, PaddleLineDetector) and isinstance(ocr, PaddleOcrReader)
        assert len(started) == 1  # shared one worker process
        assert det._process is ocr._process
        dets = det.detect(Image.new("RGB", (500, 400), "white"))
        assert len(dets) == 2
    finally:
        deps.close()
    assert deps._paddle is None and started[0]._closed is True


def test_paddle_line_detector_in_process_engine():
    class StubEngine:
        def predict(self, image: np.ndarray) -> list[dict[str, Any]]:
            return [
                {
                    "rec_texts": ["Headline", "Subline"],
                    "rec_scores": [0.98, 0.91],
                    "rec_boxes": [[20, 20, 200, 50], [25, 58, 195, 88]],
                }
            ]

    det = PaddleLineDetector("en", engine=StubEngine())
    found = det.detect(Image.new("RGB", (300, 200), "white"))
    assert len(found) == 1
    assert found[0].bbox == BBox(x1=20, y1=20, x2=200, y2=88)


def test_doctor_checks_paddle_venv_when_paddle_is_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    standin = tmp_path / "standin"
    for name, src in (
        ("paddle", "__version__ = '3.2.2'\n"),
        ("paddleocr", "__version__ = '3.3.3'\n"),
    ):
        (standin / name).mkdir(parents=True)
        (standin / name / "__init__.py").write_text(src, encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(standin))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")

    ok, text = doctor.check_paddle_python(sys.executable)
    assert ok and "3.2.2 3.3.3" in text

    cfg = fake_config(str(tmp_path / "work"))
    cfg.pipeline.source_lang = "ko"
    cfg.vision.ocr = "paddle"
    cfg.paddle_python = sys.executable
    monkeypatch.setattr(doctor, "_same_python", lambda py: False)
    checks = doctor.run_checks(cfg)
    assert any(c.level == "ok" and "PaddleOCR venv:" in c.text for c in checks)
    assert not any(c.level == "fail" and "paddle" in c.text.lower() for c in checks)


def test_general_mode_profile_uses_paddle_detector_and_language_pairs():
    profile = get_mode("general")
    pairs = {(p.source, p.target) for p in profile.allowed_pairs()}
    assert {("ja", "en"), ("ko", "en"), ("en", "ms"), ("ms", "en")} <= pairs
    resolved = apply_mode(Config(), profile, source_lang="ko", target_lang="en")
    assert resolved.vision.detector == "paddle" and resolved.vision.ocr == "paddle"
    assert (resolved.pipeline.source_lang, resolved.pipeline.target_lang) == ("ko", "en")


def test_build_detector_and_build_ocr_paddle_unknown_lang_errors(tmp_path: Path):
    cfg = fake_config(str(tmp_path / "work"))
    cfg.pipeline.source_lang = "xx"
    cfg.vision.detector = "paddle"
    with pytest.raises(ValueError, match="paddle_lang"):
        build_detector(cfg)
    cfg.vision.ocr = "paddle"
    with pytest.raises(ValueError, match="paddle_lang"):
        build_ocr(cfg, None)  # type: ignore[arg-type]
