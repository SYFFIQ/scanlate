"""Phase 3: Korean pages. PaddleOCR adapter (with a stand-in module), left-to-right order,
Hangul checks and prompt notes, and a full Korean run with scripted models."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from scanlation.agents import qc
from scanlation.cli import main
from scanlation.config import Config, fake_config
from scanlation.demo import demo_router, write_sample_chapter
from scanlation.doctor import run_checks
from scanlation.graph import run_chapter
from scanlation.schema import BBox, PageScript, TextBlock
from scanlation.vision import build_ocr
from scanlation.vision.ocr import PaddleOcrReader, join_lines

from .conftest import SERIES, make_deps

# ---- line joining ------------------------------------------------------------------------


def test_join_lines_reads_rows_top_to_bottom_then_left_to_right():
    boxes = [[10, 50, 60, 70], [70, 10, 120, 30], [10, 12, 60, 31]]
    result = join_lines(["선배!", "빨리", "늦겠어,"], [0.9, 0.8, 1.0], boxes, "ko")
    assert result.text == "늦겠어, 빨리 선배!"
    expected = (4 * 1.0 + 2 * 0.8 + 3 * 0.9) / 9  # weighted by characters
    assert result.conf == pytest.approx(expected)


def test_join_lines_without_spaces_for_japanese():
    assert join_lines(["まって", "先輩"], [1, 1], [[0, 0, 9, 9], [0, 20, 9, 29]], "ja").text == (
        "まって先輩"
    )


def test_join_lines_with_nothing_found():
    result = join_lines(["", "  "], [0.1, 0.2], [[0, 0, 1, 1], [0, 0, 1, 1]], "ko")
    assert (result.text, result.conf) == ("", None)


# ---- PaddleOCR adapter with a stand-in module --------------------------------------------


class FakePaddle:
    instances: list[FakePaddle] = []

    def __init__(self, **kwargs: Any):
        self.kwargs = kwargs
        self.inputs: list[np.ndarray] = []
        FakePaddle.instances.append(self)

    def predict(self, image: np.ndarray) -> list[Any]:
        self.inputs.append(image)
        return [
            {
                "rec_texts": ["하나 선배!", "기다려요,"],
                "rec_scores": np.array([0.9, 0.95]),
                "rec_boxes": np.array([[5, 40, 80, 60], [5, 5, 80, 25]]),
            }
        ]


@pytest.fixture
def fake_paddle(monkeypatch: pytest.MonkeyPatch) -> type[FakePaddle]:
    module = types.ModuleType("paddleocr")
    module.PaddleOCR = FakePaddle  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "paddleocr", module)
    FakePaddle.instances = []
    return FakePaddle


def test_paddle_reader_joins_lines_and_sends_bgr(fake_paddle: type[FakePaddle]):
    reader = PaddleOcrReader("ko", device="cuda")
    engine = fake_paddle.instances[0]
    assert engine.kwargs == {
        "lang": "korean",
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "use_textline_orientation": False,
        "device": "gpu",
    }
    image = Image.new("RGB", (200, 200), (255, 0, 0))
    result = reader.read(image, BBox(x1=50, y1=50, x2=150, y2=120))
    assert result.text == "기다려요, 하나 선배!"
    sent = engine.inputs[0]
    assert sent.shape == (82, 112, 3)  # the box plus 6 px on each side
    assert tuple(sent[0, 0]) == (0, 0, 255)  # red in BGR order
    reader.close()


def test_paddle_reader_lets_paddle_pick_the_device(fake_paddle: type[FakePaddle]):
    PaddleOcrReader("zh", device="auto")
    assert "device" not in fake_paddle.instances[0].kwargs
    assert fake_paddle.instances[0].kwargs["lang"] == "ch"


def test_paddle_reader_reads_result_objects_with_a_json_view(
    fake_paddle: type[FakePaddle], monkeypatch: pytest.MonkeyPatch
):
    class Result:
        json = {"res": {"rec_texts": ["어?"], "rec_scores": [0.7], "rec_boxes": [[0, 0, 9, 9]]}}

        def __getitem__(self, key: str) -> Any:
            raise KeyError(key)

    monkeypatch.setattr(FakePaddle, "predict", lambda self, image: [Result()])
    result = PaddleOcrReader("ko").read(Image.new("RGB", (40, 40)), BBox(x1=0, y1=0, x2=40, y2=40))
    assert (result.text, result.conf) == ("어?", 0.7)


def korean_config(tmp_path: Path, ocr: str = "paddle") -> Config:
    cfg = fake_config(str(tmp_path / "work"))
    cfg.pipeline.source_lang = "ko"
    cfg.vision.ocr = ocr  # type: ignore[assignment]
    return cfg


def test_build_ocr_picks_paddle(tmp_path: Path, fake_paddle: type[FakePaddle]):
    cfg = korean_config(tmp_path)
    assert isinstance(build_ocr(cfg, demo_router()), PaddleOcrReader)
    cfg.pipeline.source_lang = "th"
    with pytest.raises(ValueError, match="paddle_lang"):
        build_ocr(cfg, demo_router())
    cfg.vision.paddle_lang = "th"
    build_ocr(cfg, demo_router())
    assert fake_paddle.instances[-1].kwargs["lang"] == "th"


def test_manga_ocr_on_korean_points_to_paddle(tmp_path: Path):
    cfg = korean_config(tmp_path, ocr="manga_ocr")
    with pytest.raises(ValueError, match="vision.ocr: paddle"):
        build_ocr(cfg, demo_router())
    checks = run_checks(cfg)
    assert any(c.level == "fail" and "set vision.ocr: paddle" in c.text for c in checks)


# ---- Hangul checks and prompts -----------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "flagged"),
    [("Hi, Jiwoo!", False), ("Hi, 지우!", True), ("ㅋㅋ so funny", True), ("ᄀ", True)],
)
def test_hangul_left_in_a_translation_is_flagged(text: str, flagged: bool):
    assert qc.has_source_script(text, "ko") is flagged


def test_text_check_tickets_untranslated_laughter():
    page = PageScript(page_id="p001", series=SERIES, chapter="1", index=0, source_lang="ko")
    page.blocks = [
        TextBlock(
            id="b01", bbox=BBox(x1=0, y1=0, x2=9, y2=9), source_text="ㅋㅋㅋ", translation="ㅋㅋㅋ"
        ),
        TextBlock(
            id="b02", bbox=BBox(x1=0, y1=0, x2=9, y2=9), source_text="ㅋㅋ", translation="Haha"
        ),
    ]
    qc.check_text(page, qc.TicketMaker(page, 0))
    assert [(t.block_id, t.category) for t in page.tickets] == [("b01", "untranslated")]


# ---- a whole Korean chapter --------------------------------------------------------------


def test_korean_chapter_end_to_end(tmp_path: Path):
    cfg = korean_config(tmp_path, ocr="sidecar")
    raws = write_sample_chapter(tmp_path / "raws_ko", lang="ko")
    router = demo_router()
    deps = make_deps(cfg, router)
    try:
        result = run_chapter(cfg, SERIES, "1", str(raws), deps=deps)
        assert not result.waiting and result.report is not None
        assert result.report["blocks"] == 8 and result.report["qc_rounds"] == 1
        first = deps.ws.load("p001")
        assert [b.source_text for b in first.ordered()] == [
            "안녕, 지우야!",  # top panel, left bubble first: manhwa read left to right
            "늦겠어, 빨리 와!",
            "별빛고등학교에 온 걸 환영해.",  # then the bottom-left panel
            "기다려요, 하나 선배!",
            "어?",
        ]
        assert [b.panel for b in first.ordered()] == [0, 0, 1, 2, 2]
        huh = first.ordered()[-1]
        assert huh.translation == "Huh?!" and huh.render is not None and not huh.render.overflow

        translate = next(c for c in router.calls if c.role == "translator")
        assert "Korean source notes" in translate.system and "a Korean comic" in translate.system
        qc_call = next(c for c in router.calls if c.role == "qc")
        assert "Korean source notes" in qc_call.system
        assert {c.name for c in deps.memory.characters()} == {"Hana", "Jiwoo"}
        assert {g.term for g in deps.memory.glossary()} >= {"별빛고등학교", "하나", "지우"}
    finally:
        deps.close()


def test_japanese_prompts_have_no_korean_notes(deps, raws, router):
    run_chapter(deps.cfg, SERIES, "1", str(raws), deps=deps)
    translate = next(c for c in router.calls if c.role == "translator")
    assert "Korean source notes" not in translate.system
    assert "Japanese source notes" in translate.system  # reading order, interjections


def test_cli_korean_demo(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    assert main(["demo", "--lang", "ko", "--out", str(tmp_path)]) == 0
    assert "Done." in capsys.readouterr().out
    assert (tmp_path / "raw_ko" / "001.png").exists()
    assert list((tmp_path / "work" / "Demo_Series_ko" / "1" / "typeset").glob("*.png"))
