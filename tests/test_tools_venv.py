"""D7, D16: transformers 5 and Gradio 6 in the main venv; Magi v2, xCOMET and MetricX-24 in
the tools venv (transformers 4), each run as a separate process (decided 4 Dec). xCOMET and
MetricX are tested in test_neural.py. No GPU: the Magi worker runs with this Python and its
stand-in model (`--scripted`); stand-in packages on PYTHONPATH play the tools venv.
"""

from __future__ import annotations

import functools
import io
import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

from scanlation import doctor
from scanlation.config import Config
from scanlation.deps import build_deps
from scanlation.schema import BBox
from scanlation.vision import magi as magi_module
from scanlation.vision import magi_worker
from scanlation.vision.magi import MagiError, MagiProcess
from scanlation.workspace import IMAGE_EXTS

from .conftest import SERIES

ROOT = Path(__file__).resolve().parents[1]
TEXT_BOX = BBox(x1=310, y1=10, x2=590, y2=133)  # the stand-in's one text box on page()


def page() -> Image.Image:
    image = Image.new("RGB", (600, 400), "white")
    ImageDraw.Draw(image).line((300, 0, 300, 400), fill="black", width=4)
    return image


def project() -> dict[str, Any]:
    tomllib = pytest.importorskip("tomllib")  # Python 3.11+
    return tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]


def stand_ins(root: Path, monkeypatch: pytest.MonkeyPatch, **modules: str) -> Path:
    """Packages with the given source, first on a subprocess's path."""
    for name, source in modules.items():
        (root / name).mkdir(parents=True, exist_ok=True)
        (root / name / "__init__.py").write_text(source, "utf-8")
    monkeypatch.setenv("PYTHONPATH", str(root))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")  # rewritten files, same size
    return root


# ---- the pins ----------------------------------------------------------------------------------


def test_d7_d16_the_main_venv_has_transformers_5_and_gradio_6():
    extras = project()["optional-dependencies"]
    assert "transformers>=5.25,<6" in extras["vision"]
    assert "manga-ocr>=0.1.16" in extras["vision"]  # the first to load its tokenizer on 5
    assert extras["ui"] == ["gradio>=6.33,<7"]
    every = [r for reqs in extras.values() for r in reqs] + project()["dependencies"]
    assert not [r for r in every if r.startswith("unbabel-comet")]  # needs transformers 4
    assert "neural" not in extras


def test_d7_the_tools_venv_has_transformers_4_and_what_the_tools_import():
    text = (ROOT / "requirements-tools.txt").read_text("utf-8")
    lines = [line.split("#")[0].strip() for line in text.splitlines()]
    reqs = {re.split(r"[<>=!~ ]", line)[0].lower(): line for line in lines if line}
    assert reqs["transformers"] == "transformers>=4.49,<5"
    assert reqs["numpy"] == "numpy<2"  # unbabel-comet
    for name in ("unbabel-comet", "datasets", "sentencepiece"):  # xCOMET, MetricX
        assert name in reqs, name
    for name in ("timm", "einops", "pulp", "shapely", "scipy", "networkx", "matplotlib"):
        assert name in reqs, name  # Magi v2
        assert name in doctor.TOOLS_IMPORTS, name


def test_the_worker_knows_the_same_image_files():
    assert magi_worker.IMAGE_EXTS == IMAGE_EXTS


# ---- Magi v2 in the tools venv's Python --------------------------------------------------------


@pytest.fixture
def scripted(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> Config:
    """MagiV2 starts the real worker, with this Python and the stand-in model."""
    scripted = functools.partial(MagiProcess, extra_args=("--scripted",))
    monkeypatch.setattr(magi_module, "MagiProcess", scripted)
    cfg.tools_python = sys.executable
    cfg.vision.speakers = "magi"
    return cfg


def test_d7_magi_runs_in_the_tools_python(scripted: Config):
    deps = build_deps(scripted, SERIES, "1")
    try:
        magi = deps.magi
        assert deps.speakers is magi and magi.process is not None
        assert magi.process.info["scripted"] is True
        assert magi.process.log_path == deps.ws.root / "magi.log"
        image = page()
        assert magi.detect_panels(image, rtl=True) == [
            BBox(x1=300, y1=0, x2=600, y2=400),
            BBox(x1=0, y1=0, x2=300, y2=400),
        ]
        assert [d.label for d in magi.detect(image)] == ["text_bubble"]
        assert magi.speakers(image, [TEXT_BOX]) == ["#1"]  # no bank: a page-local label
        answer = magi.analyse(image)
        assert answer["text_character_associations"] == [[0, 0]]  # numpy, sent as JSON
        assert answer["is_essential_text"] == [True]
    finally:
        deps.close()  # release_vision stops the worker
    assert deps._magi is None
    log = (deps.ws.root / "magi.log").read_text("utf-8")
    assert "magi_worker.py" in log and "--scripted" in log
    assert "Optimal solution found" in log  # the solver's chatter went to the log, not a reply


def test_magi_names_speakers_from_the_bank_in_the_worker(scripted: Config, tmp_path: Path):
    bank = tmp_path / "bank"
    bank.mkdir()
    Image.new("RGB", (32, 32), "grey").save(bank / "Rudo.png")
    scripted.vision.magi_character_bank = str(bank)
    deps = build_deps(scripted, SERIES, "1")
    try:
        magi = deps.magi
        assert magi.process.info["bank"] == 1 and magi.bank is None  # loaded in the worker
        assert magi.speakers(page(), [TEXT_BOX]) == ["Rudo"]
    finally:
        deps.close()


def test_magi_says_why_it_cannot_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    with pytest.raises(MagiError, match="Cannot start .*requirements-tools.txt"):
        MagiProcess(str(tmp_path / "no-python.exe"), "repo", log_path=tmp_path / "a.log")
    # A Python with transformers 5: the worker refuses before loading anything (D7).
    stand_ins(tmp_path / "stubs", monkeypatch, transformers="__version__ = '5.25.1'\n")
    with pytest.raises(MagiError, match="needs transformers 4.*tools venv"):
        MagiProcess(sys.executable, "ragavsachdeva/magiv2", "cpu", log_path=tmp_path / "b.log")
    assert "RuntimeError" in (tmp_path / "b.log").read_text("utf-8")  # the traceback


def test_the_worker_answers_each_request_and_carries_on_after_a_bad_one(tmp_path: Path):
    good = tmp_path / "p.png"
    page().save(good)
    asks = ["not json", {"image": str(tmp_path / "gone.png")}, {"image": str(good)}]
    asks += [{"quit": True}, {"image": str(good)}]  # nothing after quit is read
    requests = io.StringIO(
        "".join((a if isinstance(a, str) else json.dumps(a)) + "\n" for a in asks)
    )
    out = io.StringIO()
    magi_worker.serve(magi_worker.ScriptedMagi(), None, requests, out)
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert len(replies) == 3
    assert replies[0]["error"].startswith("bad request")
    assert "FileNotFoundError" in replies[1]["error"]
    assert replies[2]["result"]["panels"] == [[300, 0, 600, 400], [0, 0, 300, 400]]
    assert replies[2]["result"]["character_names"] is None


# ---- scanlate doctor ---------------------------------------------------------------------------


def test_doctor_checks_the_tools_venv_when_magi_is_on(
    cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    assert not doctor.uses_magi(cfg)
    cfg.vision.detector_fallback = "magi"
    assert doctor.uses_magi(cfg)
    names = ("timm", "einops", "pulp", "shapely", "scipy", "networkx", "matplotlib")
    stubs = tmp_path / "stubs"
    stand_ins(stubs, monkeypatch, **dict.fromkeys(names, ""))
    stand_ins(stubs, monkeypatch, transformers="__version__ = '4.57.6'\n")
    ok, text = doctor.check_tools_python(sys.executable)
    assert ok and "transformers 4.57.6" in text
    stand_ins(stubs, monkeypatch, transformers="__version__ = '5.25.1'\n")
    ok, text = doctor.check_tools_python(sys.executable)
    assert not ok and "Magi v2 needs 4" in text
    stand_ins(stubs, monkeypatch, pulp="raise ImportError('No module named pulp')\n")
    ok, text = doctor.check_tools_python(sys.executable)
    assert not ok and "pulp" in text and "requirements-tools.txt" in text
    ok, text = doctor.check_tools_python(str(tmp_path / "no-python.exe"))
    assert not ok and "does not run" in text
