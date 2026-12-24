"""Learned MT metrics: xCOMET and MetricX-24, per line, with or without references.

Two modes:
- reference-free (quality estimation): every translated line of a run is scored from its
  source and translation alone, so any run can be scored, including every ablation preset
  and B0. Both metrics support it: xCOMET falls back to its source-only input when no
  reference is given, and MetricX-24's hybrid checkpoints take `--qe`.
- with references: the lines `scanlate mantra` matched to OpenMantra references
  (`openmantra_aligned.jsonl` in the run folder) are scored against them.

Both run as subprocesses with the tools venv's Python (`tools_python`,
requirements-tools.txt): they need transformers 4, and the main venv has 5 (D7, D16).

xCOMET (Unbabel, `unbabel-comet`) runs `xcomet_worker.py` on a JSONL file of `src`, `mt`
and `ref`. Its score is 0 to 1, higher is better, and it also returns error spans (text,
severity, confidence). COMET never sets a precision, so on a 10 GB card the XL model is
cast to fp16 first (`neural.xcomet_half`). Its output goes to `xcomet.log`.

MetricX-24 (Google) has no pip package: its own `metricx24/predict.py` is run from a clone
of google-research/metricx, on a JSONL file of `source`, `hypothesis`, `reference`. Its
score is 0 to 25, lower is better. Its output goes to `metricx.log`.

One model is loaded at a time, and all runs being compared are scored in one pass per
metric, so each model loads once. Results go to `neural.json` (reference-free) or
`neural_ref.json` in each run's folder.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ..config import Config, tools_python
from ..workspace import Workspace

METRICS = ("xcomet", "metricx")
HIGHER_IS_BETTER = {"xcomet": True, "metricx": False}
ALIGNED_FILE = "openmantra_aligned.jsonl"


class NeuralError(RuntimeError):
    """A metric could not run; the message says what to install or set."""


@dataclass
class Line:
    run: str  # the chapter (run) the line belongs to
    page_id: str
    block_id: str
    source: str
    hypothesis: str
    reference: str | None = None

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.run, self.page_id, self.block_id)


@dataclass
class Scored:
    value: float
    spans: list[dict[str, Any]] = field(default_factory=list)


class Scorer(Protocol):
    name: str
    model: str

    def score(self, lines: list[Line], with_reference: bool) -> list[Scored]: ...


# ---- which lines ---------------------------------------------------------------------------


def run_lines(ws: Workspace) -> list[Line]:
    """Every translated line of a run, for reference-free scoring."""
    return [
        Line(ws.chapter, page.page_id, block.id, block.source_text, block.translation)
        for page in ws.pages()
        for block in page.ordered()
        if not block.skip and block.source_text.strip() and block.translation.strip()
    ]


def reference_lines(ws: Workspace) -> list[Line]:
    """The lines `scanlate mantra` matched to a reference, from `openmantra_aligned.jsonl`.
    Reference lines no block matched are left out (the mantra coverage counts them)."""
    path = ws.root / ALIGNED_FILE
    if not path.exists():
        raise NeuralError(
            f"No {ALIGNED_FILE} in {ws.root}. Run `scanlate mantra ... --series ... "
            "--chapter ...` first, or score without references."
        )
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        row = json.loads(raw)
        if row.get("block_id") and str(row.get("hypothesis", "")).strip():
            source = row.get("source") or row.get("ocr") or ""
            lines.append(
                Line(
                    ws.chapter,
                    row["page_id"],
                    row["block_id"],
                    source,
                    row["hypothesis"],
                    row["reference"],
                )
            )
    return lines


# ---- running a tool in the tools venv --------------------------------------------------------

# (command, working folder, log file) -> exit code
Runner = Callable[[list[str], Path, Path], int]


def _subprocess_runner(timeout_s: float, tool: str, setting: str) -> Runner:
    def run(command: list[str], cwd: Path, log_path: Path) -> int:
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
        with log_path.open("w", encoding="utf-8") as log:
            log.write("$ " + subprocess.list2cmdline(command) + "\n\n")
            log.flush()
            try:
                done = subprocess.run(
                    command,
                    cwd=cwd,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    timeout=timeout_s,
                    check=False,
                )
            except FileNotFoundError as exc:
                raise NeuralError(f"Cannot start {command[0]} ({setting})") from exc
            except subprocess.TimeoutExpired as exc:
                raise NeuralError(f"{tool} took longer than {timeout_s} s") from exc
        return done.returncode

    return run


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(raw) for raw in path.read_text(encoding="utf-8").splitlines() if raw.strip()]


# ---- xCOMET --------------------------------------------------------------------------------

XCOMET_WORKER = Path(__file__).with_name("xcomet_worker.py")
XCOMET_MISSING, XCOMET_CANNOT_LOAD = 2, 3  # xcomet_worker.py's exit codes


class XComet:
    name = "xcomet"

    def __init__(self, cfg: Config, work_dir: Path, runner: Runner | None = None):
        self.cfg = cfg.neural
        self.model = self.cfg.xcomet_model
        self.python = tools_python(cfg)
        self.work_dir = work_dir
        self.runner = runner

    def command(self, input_file: Path, output_file: Path) -> list[str]:
        c = self.cfg
        command = [
            self.python,
            str(XCOMET_WORKER),
            "--model",
            self.model,
            "--input",
            str(input_file.resolve()),
            "--output",
            str(output_file.resolve()),
            "--batch-size",
            str(c.xcomet_batch_size),
            "--gpus",
            str(c.gpus),
        ]
        return [*command, "--half"] if c.xcomet_half and c.gpus > 0 else command

    def score(self, lines: list[Line], with_reference: bool) -> list[Scored]:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        input_file = self.work_dir / "xcomet_input.jsonl"
        output_file = self.work_dir / "xcomet_output.jsonl"
        output_file.unlink(missing_ok=True)
        with input_file.open("w", encoding="utf-8") as fh:
            for line in lines:
                # All rows with "ref" or none: see xcomet_worker.py.
                row = {"src": line.source, "mt": line.hypothesis}
                if with_reference:
                    row["ref"] = line.reference or ""
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        log_path = self.work_dir / "xcomet.log"
        run = self.runner or _subprocess_runner(self.cfg.timeout_s, "xCOMET", "tools_python")
        code = run(self.command(input_file, output_file), Path("."), log_path)
        if code == XCOMET_MISSING:
            raise NeuralError(
                f"xCOMET needs unbabel-comet in the tools venv ({self.python}): "
                "pip install -r requirements-tools.txt there (scripts/install.ps1 -Tools). "
                f"See {log_path}"
            )
        if code == XCOMET_CANNOT_LOAD:
            raise NeuralError(
                f"Cannot load {self.model} (see {log_path}). It is gated: accept its licence "
                "on Hugging Face and run `huggingface-cli login` in the tools venv."
            )
        if code != 0:
            raise NeuralError(f"xCOMET exited with code {code}; see {log_path}")
        if not output_file.exists():
            raise NeuralError(f"xCOMET wrote no {output_file.name}; see {log_path}")
        rows = _read_jsonl(output_file)
        if len(rows) != len(lines):
            raise NeuralError(f"xCOMET returned {len(rows)} scores for {len(lines)} lines")
        return [Scored(float(row["score"]), list(row.get("spans") or [])) for row in rows]


# ---- MetricX-24 ----------------------------------------------------------------------------


METRICX_WORKER = Path(__file__).with_name("metricx_worker.py")


class MetricX:
    name = "metricx"

    def __init__(self, cfg: Config, work_dir: Path, runner: Runner | None = None):
        self.cfg = cfg.neural
        self.model = self.cfg.metricx_model
        self.python = self.cfg.metricx_python or tools_python(cfg)
        self.work_dir = work_dir
        self.runner = runner

    def command(self, input_file: Path, output_file: Path, qe: bool) -> list[str]:
        c = self.cfg
        command = [
            self.python,
            str(METRICX_WORKER),  # D50: metricx24.predict behind a torchvision shim
            "--tokenizer",
            c.metricx_tokenizer,
            "--model_name_or_path",
            c.metricx_model,
            "--max_input_length",
            str(c.metricx_max_input_length),
            "--batch_size",
            str(c.metricx_batch_size),
            "--input_file",
            str(input_file.resolve()),
            "--output_file",
            str(output_file.resolve()),
        ]
        return [*command, "--qe"] if qe else command

    def score(self, lines: list[Line], with_reference: bool) -> list[Scored]:
        repo = self.cfg.metricx_repo
        if self.runner is None and not (repo and (Path(repo) / "metricx24").is_dir()):
            raise NeuralError(
                "MetricX-24: set neural.metricx_repo to a clone of "
                "https://github.com/google-research/metricx (see requirements-tools.txt)."
            )
        self.work_dir.mkdir(parents=True, exist_ok=True)
        input_file = self.work_dir / "metricx_input.jsonl"
        output_file = self.work_dir / "metricx_output.jsonl"
        output_file.unlink(missing_ok=True)
        with input_file.open("w", encoding="utf-8") as fh:
            for line in lines:
                row = {
                    "source": line.source,
                    "hypothesis": line.hypothesis,
                    "reference": (line.reference or "") if with_reference else "",
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        log_path = self.work_dir / "metricx.log"
        run = self.runner or _subprocess_runner(
            self.cfg.timeout_s, "MetricX", "neural.metricx_python or tools_python"
        )
        command = self.command(input_file, output_file, qe=not with_reference)
        code = run(command, Path(repo or "."), log_path)
        if code != 0:
            raise NeuralError(f"MetricX exited with code {code}; see {log_path}")
        if not output_file.exists():
            raise NeuralError(f"MetricX wrote no {output_file.name}; see {log_path}")
        rows = _read_jsonl(output_file)
        if len(rows) != len(lines):
            raise NeuralError(f"MetricX returned {len(rows)} scores for {len(lines)} lines")
        return [Scored(float(row["prediction"])) for row in rows]


# ---- scripted metrics for --fake -----------------------------------------------------------


def _untranslated_share(text: str) -> float:
    """Share of letters still in Japanese, Chinese or Korean script."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 1.0
    cjk = sum(1 for ch in letters if "぀" <= ch <= "ヿ" or "一" <= ch <= "鿿" or "가" <= ch <= "힣")
    return cjk / len(letters)


class ScriptedXComet:
    """No model: a line scores 1 when fully translated, less for untranslated script."""

    name = "xcomet"
    model = "scripted"

    def score(self, lines: list[Line], with_reference: bool) -> list[Scored]:
        out = []
        for line in lines:
            value = round(0.9 * (1 - _untranslated_share(line.hypothesis)) + 0.1, 3)
            spans = [] if value > 0.5 else [{"text": line.hypothesis, "severity": "major"}]
            out.append(Scored(value, spans))
        return out


class ScriptedMetricX:
    name = "metricx"
    model = "scripted"

    def score(self, lines: list[Line], with_reference: bool) -> list[Scored]:
        return [Scored(round(25 * _untranslated_share(line.hypothesis), 3)) for line in lines]


# ---- scoring runs --------------------------------------------------------------------------


def is_fake(cfg: Config) -> bool:
    return bool(cfg.models) and all(spec.provider == "fake" for spec in cfg.models.values())


def build_scorers(
    cfg: Config, metrics: list[str] | None, work_dir: Path, runner: Runner | None = None
) -> list[Scorer]:
    chosen = list(dict.fromkeys(metrics or METRICS))
    unknown = [m for m in chosen if m not in METRICS]
    if unknown:
        raise NeuralError(f"Unknown metric(s): {', '.join(unknown)}. Choose from xcomet, metricx")
    fake = is_fake(cfg)
    scorers: list[Scorer] = []
    for name in chosen:
        if name == "xcomet":
            scorers.append(ScriptedXComet() if fake else XComet(cfg, work_dir, runner))
        else:
            scorers.append(ScriptedMetricX() if fake else MetricX(cfg, work_dir, runner))
    return scorers


def result_path(ws: Workspace, with_reference: bool) -> Path:
    return ws.root / ("neural_ref.json" if with_reference else "neural.json")


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def score_runs(
    cfg: Config,
    workspaces: list[Workspace],
    *,
    metrics: list[str] | None = None,
    with_reference: bool = False,
    work_dir: Path | None = None,
    scorers: list[Scorer] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, dict[str, Any]]:
    """Score the lines of several runs, one model load per metric. Writes `neural.json`
    (or `neural_ref.json`) into each run's folder and returns those reports by chapter."""
    if not workspaces:
        return {}
    work_dir = work_dir or workspaces[0].root
    scorers = scorers if scorers is not None else build_scorers(cfg, metrics, work_dir)
    pick = reference_lines if with_reference else run_lines
    per_run = {ws.chapter: pick(ws) for ws in workspaces}
    lines = [line for run in per_run.values() for line in run]
    values: dict[str, dict[tuple[str, str, str], Scored]] = {}
    models: dict[str, str] = {}
    for scorer in scorers:
        log(f"{scorer.name}: scoring {len(lines)} lines with {scorer.model}")
        scored = scorer.score(lines, with_reference) if lines else []
        values[scorer.name] = {line.key: s for line, s in zip(lines, scored, strict=True)}
        models[scorer.name] = scorer.model
    reports = {}
    for ws in workspaces:
        reports[ws.chapter] = _write_report(ws, per_run[ws.chapter], values, models, with_reference)
    return reports


def _write_report(
    ws: Workspace,
    lines: list[Line],
    values: dict[str, dict[tuple[str, str, str], Scored]],
    models: dict[str, str],
    with_reference: bool,
) -> dict[str, Any]:
    path = result_path(ws, with_reference)
    rows = []
    for line in lines:
        row: dict[str, Any] = {k: v for k, v in asdict(line).items() if k != "run"}
        if not with_reference:
            row.pop("reference")
        for name, by_key in values.items():
            scored = by_key[line.key]
            row[name] = round(scored.value, 4)
            if scored.spans:
                row[f"{name}_spans"] = scored.spans
        rows.append(row)
    # keep a metric scored in an earlier call (say MetricX yesterday, xCOMET today) when
    # it covered exactly the same lines
    old: dict[str, Any] = json.loads(path.read_text("utf-8")) if path.exists() else {}
    old_rows = old.get("scores", [])
    same_lines = [(r["page_id"], r["block_id"], r["hypothesis"]) for r in old_rows] == [
        (r["page_id"], r["block_id"], r["hypothesis"]) for r in rows
    ]
    kept_models = {}
    if same_lines:
        for name, model in (old.get("models") or {}).items():
            if name in values:
                continue
            kept_models[name] = model
            for row, old_row in zip(rows, old_rows, strict=True):
                for key in (name, f"{name}_spans"):
                    if key in old_row:
                        row[key] = old_row[key]
    all_models = {**kept_models, **models}
    report: dict[str, Any] = {
        "series": ws.series,
        "chapter": ws.chapter,
        "mode": "reference" if with_reference else "reference-free",
        "lines": len(rows),
        "models": all_models,
    }
    for name in METRICS:
        if name in all_models:
            report[name] = _mean([r[name] for r in rows if name in r])
    report["higher_is_better"] = {k: HIGHER_IS_BETTER[k] for k in all_models}
    report["scores"] = rows
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf-8")
    return report


def saved_scores(ws: Workspace, with_reference: bool = False) -> dict[str, float | None]:
    """System scores from an earlier `score_runs`, or {} if the run was never scored."""
    path = result_path(ws, with_reference)
    if not path.exists():
        return {}
    data = json.loads(path.read_text("utf-8"))
    return {name: data.get(name) for name in METRICS if name in (data.get("models") or {})}
