"""xCOMET and MetricX-24 (`scanlate neural`), without a GPU or the real packages.

Both run as subprocesses with the tools venv's Python (D7, D16); here that is this Python.
xCOMET runs the real `xcomet_worker.py` against a stand-in `comet` package (the same two
functions and the same `predict` result shape) put on the subprocess's PYTHONPATH.
MetricX-24 is a stand-in `metricx24.predict` module with the same command line and JSONL
format.
"""

from __future__ import annotations

import json
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from scanlation import ablate
from scanlation.cli import main
from scanlation.config import Config, ModelSpec
from scanlation.eval import neural
from scanlation.graph import run_chapter
from scanlation.workspace import Workspace

from .conftest import SERIES

METRICX_STAND_IN = textwrap.dedent(
    """
    \"\"\"Stand-in for google-research/metricx `python -m metricx24.predict`.\"\"\"
    import argparse
    import json

    parser = argparse.ArgumentParser()
    for name in ("tokenizer", "model_name_or_path", "input_file", "output_file"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--max_input_length", type=int, required=True)
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--qe", action="store_true")
    args = parser.parse_args()
    rows = [json.loads(line) for line in open(args.input_file, encoding="utf-8")]
    with open(args.output_file, "w") as out:
        for row in rows:
            assert args.qe == (row["reference"] == ""), (args.qe, row)
            row["prediction"] = float(len(row["hypothesis"]) % 25)
            out.write(json.dumps(row) + "\\n")
    print("predicted", len(rows), "qe" if args.qe else "ref")
    """
)


COMET_STAND_IN = textwrap.dedent(
    """
    \"\"\"Stand-in for unbabel-comet. It writes what it was asked to a JSON file.\"\"\"
    import json
    import os
    import types

    record = {}


    def save():
        with open(os.environ["COMET_STAND_IN_RECORD"], "w", encoding="utf-8") as fh:
            json.dump(record, fh, ensure_ascii=False)


    class Model:
        def half(self):
            record["half"] = True
            return self

        def predict(self, data, batch_size, gpus):
            record.update(data=data, batch_size=batch_size, gpus=gpus)
            save()
            scores = [0.5 if "ref" in item else 0.8 for item in data]
            spans = [
                [{"text": item["mt"][:3], "severity": "minor", "confidence": 0.41234}]
                for item in data
            ]
            return types.SimpleNamespace(
                scores=scores,
                system_score=sum(scores) / len(scores),
                metadata=types.SimpleNamespace(error_spans=spans),
            )


    def download_model(name):
        if os.environ.get("COMET_STAND_IN_GATED"):
            raise OSError("401 Client Error")
        record["model"] = name
        return "/cache/" + name + "/checkpoints/model.ckpt"


    def load_from_checkpoint(path):
        return Model()
    """
)


def put_comet_on_the_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str) -> Path:
    """A `comet` package for the xCOMET subprocess; returns its record file."""
    package = tmp_path / "comet_stand_in" / "comet"
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").write_text(source, "utf-8")
    record = tmp_path / "comet_record.json"
    monkeypatch.setenv("PYTHONPATH", str(package.parent))
    monkeypatch.setenv("COMET_STAND_IN_RECORD", str(record))
    return record


@pytest.fixture
def metricx_repo(tmp_path: Path) -> Path:
    package = tmp_path / "metricx" / "metricx24"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", "utf-8")
    (package / "predict.py").write_text(METRICX_STAND_IN, "utf-8")
    return package.parent


@pytest.fixture
def real_cfg(cfg: Config, metricx_repo: Path) -> Config:
    """A copy of the fake config with the real (not scripted) metric classes. The runs
    themselves are made with `cfg`, so they still use the scripted LLMs."""
    real = cfg.model_copy(deep=True)
    real.models = {"default": ModelSpec(model="not-fake")}
    real.neural.metricx_repo = str(metricx_repo)
    real.neural.metricx_python = sys.executable
    real.tools_python = sys.executable  # the tools venv's Python, for xCOMET
    return real


@pytest.fixture
def fake_comet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[], dict[str, Any]]:
    """The stand-in `comet` on the subprocess's path; call the result for what it was asked."""
    record = put_comet_on_the_path(tmp_path, monkeypatch, COMET_STAND_IN)
    return lambda: json.loads(record.read_text("utf-8"))


@pytest.fixture
def run_ws(cfg: Config, raws: Path) -> Workspace:
    run_chapter(cfg, SERIES, "4", str(raws))
    return Workspace(cfg.work_dir, SERIES, "4")


# ---- lines -------------------------------------------------------------------------------


def test_run_lines_are_the_translated_blocks(run_ws: Workspace):
    lines = neural.run_lines(run_ws)
    blocks = [
        b for p in run_ws.pages() for b in p.ordered() if not b.skip and b.translation.strip()
    ]
    assert len(lines) == len(blocks) > 0
    assert all(line.reference is None and line.run == "4" for line in lines)


def write_aligned(ws: Workspace) -> None:
    rows = [
        {"page_id": "p001", "block_id": "b01", "source": "おはよう", "ocr": "おはよう",
         "hypothesis": "Morning.", "reference": "Good morning."},
        {"page_id": "p001", "block_id": None, "source": "え", "ocr": "",
         "hypothesis": "", "reference": "Huh?"},
    ]  # fmt: skip
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    (ws.root / neural.ALIGNED_FILE).write_text(text, "utf-8")


def test_reference_lines_come_from_the_mantra_alignment(run_ws: Workspace):
    with pytest.raises(neural.NeuralError, match="scanlate mantra"):
        neural.reference_lines(run_ws)
    write_aligned(run_ws)
    lines = neural.reference_lines(run_ws)
    assert [(x.block_id, x.reference) for x in lines] == [("b01", "Good morning.")]  # miss left out


# ---- xCOMET ------------------------------------------------------------------------------


def test_xcomet_reference_free(real_cfg: Config, run_ws: Workspace, fake_comet: Callable):
    reports = neural.score_runs(real_cfg, [run_ws], metrics=["xcomet"], log=lambda _: None)
    report = reports["4"]
    asked = fake_comet()
    assert asked["model"] == "Unbabel/XCOMET-XL" and asked["half"] is True
    assert asked["gpus"] == 1 and asked["batch_size"] == 8
    assert all(set(item) == {"src", "mt"} for item in asked["data"])  # no "ref" key
    assert report["mode"] == "reference-free" and report["xcomet"] == 0.8
    assert report["higher_is_better"] == {"xcomet": True}
    first = report["scores"][0]
    assert "reference" not in first
    assert first["xcomet_spans"][0] == {
        "text": first["hypothesis"][:3],
        "severity": "minor",
        "confidence": 0.412,
    }
    saved = json.loads((run_ws.root / "neural.json").read_text("utf-8"))
    assert saved["lines"] == len(neural.run_lines(run_ws))
    log = (run_ws.root / "xcomet.log").read_text("utf-8")  # D7: run with the tools Python
    assert "xcomet_worker.py" in log and f"scored {saved['lines']} lines" in log


def test_xcomet_with_references_on_the_cpu(
    real_cfg: Config, run_ws: Workspace, fake_comet: Callable
):
    real_cfg.neural.gpus = 0
    write_aligned(run_ws)
    report = neural.score_runs(
        real_cfg, [run_ws], metrics=["xcomet"], with_reference=True, log=lambda _: None
    )["4"]
    asked = fake_comet()
    assert "half" not in asked  # fp16 only on the GPU
    assert asked["data"] == [{"src": "おはよう", "mt": "Morning.", "ref": "Good morning."}]
    assert report["mode"] == "reference" and report["xcomet"] == 0.5
    assert (run_ws.root / "neural_ref.json").exists()


def test_xcomet_missing_or_gated(
    real_cfg: Config, run_ws: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    put_comet_on_the_path(tmp_path, monkeypatch, "raise ImportError('not installed')\n")
    with pytest.raises(neural.NeuralError, match="unbabel-comet in the tools venv"):
        neural.score_runs(real_cfg, [run_ws], metrics=["xcomet"], log=lambda _: None)
    put_comet_on_the_path(tmp_path, monkeypatch, COMET_STAND_IN)
    monkeypatch.setenv("COMET_STAND_IN_GATED", "1")
    with pytest.raises(neural.NeuralError, match="huggingface-cli login"):
        neural.score_runs(real_cfg, [run_ws], metrics=["xcomet"], log=lambda _: None)
    assert "401 Client Error" in (run_ws.root / "xcomet.log").read_text("utf-8")


def test_xcomet_and_metricx_use_the_tools_venv(cfg: Config, tmp_path: Path):
    """D7, D16: both run with the tools venv's Python: `tools_python`, else .venv-tools in
    the current folder, else this Python. `neural.metricx_python` still wins for MetricX."""
    from scanlation.config import tools_python

    assert tools_python(cfg, root=tmp_path) == sys.executable
    venv = tmp_path / ".venv-tools" / ("Scripts" if sys.platform == "win32" else "bin")
    venv.mkdir(parents=True)
    python = venv / ("python.exe" if sys.platform == "win32" else "python")
    python.write_text("", "utf-8")
    assert tools_python(cfg, root=tmp_path) == str(python)
    cfg.tools_python = "C:/tools/python.exe"
    assert tools_python(cfg, root=tmp_path) == "C:/tools/python.exe"
    x = neural.XComet(cfg, tmp_path)
    command = x.command(tmp_path / "in.jsonl", tmp_path / "out.jsonl")
    assert command[:2] == ["C:/tools/python.exe", str(neural.XCOMET_WORKER)]
    assert neural.MetricX(cfg, tmp_path).python == "C:/tools/python.exe"
    cfg.neural.metricx_python = "D:/metricx/python.exe"
    assert neural.MetricX(cfg, tmp_path).python == "D:/metricx/python.exe"


# ---- MetricX-24 --------------------------------------------------------------------------


def test_metricx_through_its_predict_script(real_cfg: Config, run_ws: Workspace):
    report = neural.score_runs(real_cfg, [run_ws], metrics=["metricx"], log=lambda _: None)["4"]
    lines = neural.run_lines(run_ws)
    assert [r["metricx"] for r in report["scores"]] == [
        float(len(x.hypothesis) % 25) for x in lines
    ]
    assert report["higher_is_better"] == {"metricx": False}
    log = (run_ws.root / "metricx.log").read_text("utf-8")
    assert "--qe" in log and f"predicted {len(lines)} qe" in log
    assert "google/metricx-24-hybrid-xl-v2p6-bfloat16" in log and "--max_input_length 1536" in log


def test_metricx_with_references(real_cfg: Config, run_ws: Workspace):
    write_aligned(run_ws)
    report = neural.score_runs(
        real_cfg, [run_ws], metrics=["metricx"], with_reference=True, log=lambda _: None
    )["4"]
    assert report["metricx"] == float(len("Morning.") % 25)
    assert "predicted 1 ref" in (run_ws.root / "metricx.log").read_text("utf-8")


def test_metricx_problems(real_cfg: Config, run_ws: Workspace):
    real_cfg.neural.metricx_repo = ""
    with pytest.raises(neural.NeuralError, match="metricx_repo"):
        neural.score_runs(real_cfg, [run_ws], metrics=["metricx"], log=lambda _: None)

    def crashes(command: list[str], cwd: Path, log_path: Path) -> int:
        return 1

    scorer = neural.MetricX(real_cfg, run_ws.root, runner=crashes)
    with pytest.raises(neural.NeuralError, match="exited with code 1"):
        neural.score_runs(real_cfg, [run_ws], scorers=[scorer], log=lambda _: None)

    def drops_a_line(command: list[str], cwd: Path, log_path: Path) -> int:
        out = Path(command[command.index("--output_file") + 1])
        out.write_text(json.dumps({"prediction": 1.0}) + "\n", "utf-8")
        return 0

    scorer = neural.MetricX(real_cfg, run_ws.root, runner=drops_a_line)
    with pytest.raises(neural.NeuralError, match="1 scores for"):
        neural.score_runs(real_cfg, [run_ws], scorers=[scorer], log=lambda _: None)


# ---- several runs, merging, scripted metrics ---------------------------------------------


class CountingScorer:
    def __init__(self, name: str):
        self.name = name
        self.model = f"{name}-model"
        self.calls = 0

    def score(self, lines: list[neural.Line], with_reference: bool) -> list[neural.Scored]:
        self.calls += 1
        return [neural.Scored(float(i)) for i in range(len(lines))]


def test_several_runs_load_each_model_once(cfg: Config, raws: Path, run_ws: Workspace):
    run_chapter(cfg, SERIES, "4-other", str(raws))
    other = Workspace(cfg.work_dir, SERIES, "4-other")
    xcomet, metricx = CountingScorer("xcomet"), CountingScorer("metricx")
    reports = neural.score_runs(cfg, [run_ws, other], scorers=[xcomet, metricx], log=lambda _: None)
    assert xcomet.calls == metricx.calls == 1
    n = len(neural.run_lines(run_ws))
    assert [r["xcomet"] for r in reports["4-other"]["scores"]] == [float(n + i) for i in range(n)]
    assert reports["4"]["models"] == {"xcomet": "xcomet-model", "metricx": "metricx-model"}


def test_a_later_metric_keeps_the_earlier_one(cfg: Config, run_ws: Workspace):
    neural.score_runs(cfg, [run_ws], scorers=[CountingScorer("metricx")], log=lambda _: None)
    report = neural.score_runs(
        cfg, [run_ws], scorers=[CountingScorer("xcomet")], log=lambda _: None
    )["4"]
    assert set(report["models"]) == {"metricx", "xcomet"}
    assert report["metricx"] is not None and "metricx" in report["scores"][0]
    assert neural.saved_scores(run_ws) == {"xcomet": report["xcomet"], "metricx": report["metricx"]}


def test_scripted_metrics_penalise_untranslated_text():
    lines = [
        neural.Line("4", "p001", "b01", "こんにちは", "Hello!"),
        neural.Line("4", "p001", "b02", "こんにちは", "こんにちは"),
    ]
    xcomet = neural.ScriptedXComet().score(lines, False)
    metricx = neural.ScriptedMetricX().score(lines, False)
    assert [s.value for s in xcomet] == [1.0, 0.1] and xcomet[1].spans
    assert [s.value for s in metricx] == [0.0, 25.0]


def test_unknown_metric(cfg: Config, tmp_path: Path):
    with pytest.raises(neural.NeuralError, match="Unknown metric"):
        neural.build_scorers(cfg, ["bleurt"], tmp_path)


# ---- command line and ablation -----------------------------------------------------------


def test_cli_neural(cfg: Config, raws: Path, capsys: pytest.CaptureFixture[str]):
    run_chapter(cfg, SERIES, "4", str(raws))
    run_chapter(cfg, SERIES, "4-b", str(raws))
    args = ["neural", "--fake", "--work-dir", cfg.work_dir, "--series", SERIES, "--chapter", "4"]
    assert main([*args, "--vs", "4-b"]) == 0
    out = capsys.readouterr().out
    assert "4: " in out and "4-b: " in out and "xCOMET" in out and "MetricX" in out
    assert main([*args, "--ref"]) == 1
    assert "scanlate mantra" in capsys.readouterr().out
    assert main([*args, "--metrics", "bleu"]) == 1
    missing = ["neural", "--fake", "--work-dir", cfg.work_dir, "--series", SERIES]
    assert main([*missing, "--chapter", "9"]) == 1


def test_ablation_with_neural_metrics(cfg: Config, raws: Path):
    summary = ablate.run_ablation(
        cfg, SERIES, "4", str(raws), presets=["full", "no_qc"], neural=True, log=lambda _: None
    )
    runs = {r["preset"]: r for r in summary["runs"]}
    assert runs["full"]["xcomet"] is not None and runs["no_qc"]["metricx"] is not None
    assert "xCOMET (QE)" in summary["markdown"]
    kept = ablate.run_ablation(
        cfg, SERIES, "4", str(raws), presets=["full", "no_qc"], log=lambda _: None
    )
    assert {r["preset"]: r["xcomet"] for r in kept["runs"]} == {
        p: runs[p]["xcomet"] for p in ("full", "no_qc")
    }


def test_ablation_survives_a_broken_metric(
    cfg: Config, raws: Path, monkeypatch: pytest.MonkeyPatch
):
    logs: list[str] = []

    def broken(*args, **kwargs):
        raise neural.NeuralError("no GPU")

    monkeypatch.setattr(neural, "score_runs", broken)
    summary = ablate.run_ablation(
        cfg, SERIES, "4", str(raws), presets=["full"], neural=True, log=logs.append
    )
    assert summary["runs"][0]["status"] == "ran" and summary["runs"][0]["xcomet"] is None
    assert any("neural metrics: FAILED (no GPU)" in line for line in logs)


# ---- D50: MetricX runs behind a torchvision shim --------------------------------------------


def test_metricx_runs_its_predict_script_through_the_worker_d50(real_cfg: Config, tmp_path: Path):
    command = neural.MetricX(real_cfg, tmp_path).command(tmp_path / "i", tmp_path / "o", qe=True)
    assert command[:2] == [sys.executable, str(neural.METRICX_WORKER)]
    assert "-m" not in command and command[-1] == "--qe"


def test_the_worker_gives_torchvision_a_video_reader_only_when_missing_d50(
    monkeypatch: pytest.MonkeyPatch,
):
    # 4 Dec on the 3080: datasets 3.x imports torchvision.io.VideoReader when it formats the
    # Trainer's batches, and torchvision 0.26 has none, so every MetricX run failed.
    import types

    from scanlation.eval import metricx_worker

    io = types.ModuleType("torchvision.io")
    package = types.ModuleType("torchvision")
    package.io = io  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torchvision", package)
    monkeypatch.setitem(sys.modules, "torchvision.io", io)
    assert metricx_worker.shim_torchvision() is True
    from torchvision.io import VideoReader  # type: ignore[import-not-found]

    assert not isinstance(object(), VideoReader)
    assert metricx_worker.shim_torchvision() is False  # one there already: left alone


def test_the_worker_runs_metricx_without_the_decoder_cache_d50(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 4 Dec on the 3080: MetricX's one-step decoder with use_cache on (the config default)
    # failed in mT5's attention on transformers 4.57 ("size of tensor a (24) ... (23)").
    from scanlation.eval import metricx_worker

    package = tmp_path / "metricx24"
    package.mkdir()
    (package / "__init__.py").write_text("", "utf-8")
    (package / "models.py").write_text(
        "class MT5ForRegression:\n"
        "    def forward(self, input_ids=None, use_cache=None):\n"
        "        return use_cache\n",
        "utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in ("metricx24", "metricx24.models"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    assert metricx_worker.no_decoder_cache() is True
    from metricx24 import models  # type: ignore[import-not-found]

    assert models.MT5ForRegression().forward(input_ids=[1], use_cache=True) is False
    # the Trainer picks the dataset's columns from forward's signature: it must survive
    import inspect

    assert list(inspect.signature(models.MT5ForRegression.forward).parameters) == [
        "self",
        "input_ids",
        "use_cache",
    ]
    assert metricx_worker.no_decoder_cache() is False  # patched once only
