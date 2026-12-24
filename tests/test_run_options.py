"""Phase 5, run options: temperature, thinking, QC rounds, context length and the review
policy, set per run on the command line and saved in run_settings.json. Every model server
is a mock transport or the scripted stand-in: no GPU, no network."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from scanlation.chapter_queue import run_queue
from scanlation.chapters import find_chapters
from scanlation.cli import build_parser, main
from scanlation.config import Config, ModelSpec, apply_preset, resolve_models
from scanlation.demo import write_sample_chapter
from scanlation.gui import services
from scanlation.router import OpenAICompatRouter, RouterError
from scanlation.run_options import (
    RunOptions,
    apply_run_options,
    effective_options,
    review_policy,
    save_options,
)
from scanlation.workspace import Workspace

from .conftest import SERIES
from .test_chapter_queue import runner_for
from .test_translators import two_translators

OPTIONS = RunOptions(
    temperature=0.5, thinking=True, max_qc_rounds=1, context_length=16384, review="always"
)


# ---- what the options change -------------------------------------------------------------


def test_options_reach_the_translators_models_and_qc_keeps_its_temperature():
    cfg = resolve_models(apply_run_options(two_translators("qwen3.5-9b"), OPTIONS))
    for role in ("translator", "proofreader", "director"):
        spec = cfg.models[role]
        assert (spec.temperature, spec.reasoning_effort) == (0.5, "medium"), role
    qc = cfg.models["qc"]
    assert (qc.temperature, qc.reasoning_effort) == (0.0, "medium")  # QC stays deterministic
    pipeline = cfg.pipeline
    assert (pipeline.max_qc_rounds, pipeline.human_review, pipeline.context_length) == (
        1,
        "always",
        16384,
    )
    assert resolve_models(cfg).models == cfg.models  # still safe to resolve twice


def test_thinking_uses_each_servers_own_switch():
    # Gemma 4 26B on llama.cpp: chat_template_kwargs, never a reasoning_effort it may reject
    on = resolve_models(apply_run_options(two_translators("gemma4-26b"), OPTIONS))
    gemma = on.models["translator"]
    assert gemma.extra_body["chat_template_kwargs"] == {"enable_thinking": True}
    assert gemma.reasoning_effort is None
    assert on.models["qc"].reasoning_effort == "medium"  # Qwen QC on Ollama
    off = resolve_models(
        apply_run_options(two_translators("gemma4-26b"), RunOptions(thinking=False))
    )
    assert off.models["translator"].extra_body["chat_template_kwargs"]["enable_thinking"] is False
    assert off.models["qc"].reasoning_effort == "none"
    assert off.models["translator"].temperature == 0.2  # not given: the model's own


def test_no_options_change_nothing():
    cfg = two_translators("gemma4-26b")
    assert resolve_models(apply_run_options(cfg, RunOptions())) == resolve_models(cfg)
    assert apply_run_options(cfg, None) is cfg


def test_the_review_policy_needs_qc_as_before():
    b1 = apply_run_options(apply_preset(two_translators(), "b1"), RunOptions(review="always"))
    assert b1.pipeline.human_review == "never"  # b1 has no QC, so it never pauses


def test_the_report_records_what_the_run_used():
    cfg = resolve_models(apply_run_options(two_translators("qwen3.5-9b"), OPTIONS))
    assert effective_options(cfg) == {
        "temperature": 0.5,
        "thinking": True,
        "max_qc_rounds": 1,
        "review": "always",
        "context_length": 16384,
        "sfx": "off",  # phase 7 subtitles, off unless asked
    }
    plain = effective_options(resolve_models(two_translators("gemma4-26b")))
    assert (plain["temperature"], plain["thinking"], plain["context_length"]) == (0.2, False, None)


# ---- saved in run_settings.json ----------------------------------------------------------


def test_options_round_trip_through_run_settings(tmp_path: Path):
    ws = Workspace(str(tmp_path), SERIES, "1")
    save_options(ws, OPTIONS)
    assert ws.load_run_settings() == {
        "temperature": "0.5",
        "thinking": "on",
        "max_qc_rounds": "1",
        "context_length": "16384",
        "review": "always",
    }
    assert RunOptions.from_saved(ws.load_run_settings()) == OPTIONS
    # a fresh run without options removes the earlier run's, so a resume cannot pick them up
    ws.save_run_settings(preset="full")
    save_options(ws, RunOptions(thinking=False))
    assert ws.load_run_settings() == {"thinking": "off", "preset": "full"}


def test_saved_values_that_do_not_parse_are_ignored():
    saved = {"temperature": "warm", "thinking": "maybe", "max_qc_rounds": "", "review": "later"}
    assert RunOptions.from_saved(saved) == RunOptions()
    # the app saves its menu label; both forms are read
    assert review_policy("Never pause") == "never"
    assert review_policy("As in the config file") is None
    assert RunOptions.from_saved({"review": "Always pause before closing"}).review == "always"


def test_the_command_line_wins_over_the_saved_options():
    given = RunOptions(temperature=0.7)
    assert given.over(OPTIONS) == RunOptions(
        temperature=0.7, thinking=True, max_qc_rounds=1, context_length=16384, review="always"
    )
    assert RunOptions().describe() == ""
    assert given.describe() == "temperature 0.7"


@pytest.mark.parametrize(
    "flags",
    [
        ["--temperature", "3"],
        ["--temperature", "-0.1"],
        ["--max-qc-rounds", "-1"],
        ["--context-length", "lots"],
        ["--thinking", "maybe"],
        ["--review", "sometimes"],
    ],
)
def test_out_of_range_options_are_refused(flags: list[str]):
    args = ["run", "--series", SERIES, "--chapter", "1", "--input", "x", *flags]
    with pytest.raises(SystemExit):
        build_parser().parse_args(args)


def test_run_saves_its_options_and_resume_uses_them(tmp_path: Path, capsys):
    raws = write_sample_chapter(tmp_path / "raws")
    work = str(tmp_path / "work")
    base = ["--fake", "--work-dir", work, "--series", SERIES, "--chapter", "1"]
    run = ["run", *base, "--input", str(raws)]
    options = ["--temperature", "0.4", "--max-qc-rounds", "0", "--review", "always"]
    assert main([*run, *options]) == 2  # "always": paused for a person even with no tickets
    ws = Workspace(work, SERIES, "1")
    saved = ws.load_run_settings()
    assert (saved["temperature"], saved["max_qc_rounds"], saved["review"]) == ("0.4", "0", "always")
    assert "thinking" not in saved and "context_length" not in saved
    assert "Run options: temperature 0.4, max qc rounds 0, review always" in capsys.readouterr().out

    assert main(["resume", *base]) == 0
    out = capsys.readouterr().out
    assert "max qc rounds 0" in out and "review always" in out
    report = json.loads(ws.report_path.read_text(encoding="utf-8"))
    assert report["qc_rounds"] == 0
    assert (report["run_options"]["max_qc_rounds"], report["run_options"]["review"]) == (
        0,
        "always",
    )


def test_the_queue_saves_its_options_with_each_chapter(cfg: Config, router, tmp_path: Path):
    folder = tmp_path / "Demo"
    write_sample_chapter(folder / "Demo c1")
    items = run_queue(
        apply_run_options(cfg, RunOptions(max_qc_rounds=0, review="never")),
        SERIES,
        find_chapters(folder),
        options=RunOptions(max_qc_rounds=0, review="never"),
        runner=runner_for(router),
        log=lambda _: None,
    )
    assert [i.status for i in items] == ["closed"]
    saved = Workspace(cfg.work_dir, SERIES, "1").load_run_settings()
    assert (saved["max_qc_rounds"], saved["review"]) == ("0", "never")


def test_the_app_clears_old_options_and_reuses_saved_ones(cfg: Config):
    ws = Workspace(cfg.work_dir, SERIES, "1")
    save_options(ws, OPTIONS)
    resumed = services.with_saved_options(cfg, SERIES, "1")
    assert (resumed.pipeline.temperature, resumed.pipeline.max_qc_rounds) == (0.5, 1)
    assert resumed.pipeline.human_review == cfg.pipeline.human_review  # the menu decides
    # a run started from the app sets no options: the command line's are removed
    services.save_run_settings(ws, "full", "Never pause")
    assert ws.load_run_settings() == {"preset": "full", "review": "Never pause"}


# ---- the context window is checked, not set ----------------------------------------------


class ContextServer:
    """Ollama's /api/ps and llama-server's /props, with one loaded model each."""

    def __init__(self, ollama_ctx: int = 4096, llamacpp_ctx: int = 8192):
        self.ollama_ctx, self.llamacpp_ctx = ollama_ctx, llamacpp_ctx
        self.paths: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.paths.append(request.url.path)
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
        if request.url.path == "/api/ps":
            loaded = {"name": "qwen3.5:9b", "model": "qwen3.5:9b"}
            return httpx.Response(
                200, json={"models": [{**loaded, "context_length": self.ollama_ctx}]}
            )
        if request.url.path == "/props":
            assert request.url.params["model"] == "gemma-4-26b-a4b"
            settings = {"n_ctx": self.llamacpp_ctx}
            return httpx.Response(200, json={"default_generation_settings": settings})
        return httpx.Response(200, json={})


def _router(cfg: Config, server: ContextServer, log: Path | None = None) -> OpenAICompatRouter:
    client = httpx.Client(transport=httpx.MockTransport(server))
    return OpenAICompatRouter(resolve_models(cfg), log_path=log, client=client)


def test_a_model_loaded_with_too_small_a_context_stops_the_run():
    cfg = apply_run_options(two_translators("qwen3.5-9b"), RunOptions(context_length=16384))
    with pytest.raises(RouterError, match="OLLAMA_CONTEXT_LENGTH=16384"):
        _router(cfg, ContextServer(ollama_ctx=4096)).chat("translator", "s", "u")
    gemma = apply_run_options(two_translators("gemma4-26b"), RunOptions(context_length=16384))
    with pytest.raises(RouterError, match="-c 16384"):
        _router(gemma, ContextServer(llamacpp_ctx=8192)).chat("translator", "s", "u")


def test_a_big_enough_context_is_checked_once_and_logged(tmp_path: Path):
    cfg = apply_run_options(two_translators("qwen3.5-9b"), RunOptions(context_length=16384))
    server = ContextServer(ollama_ctx=32768)
    log = tmp_path / "calls.jsonl"
    router = _router(cfg, server, log)
    router.chat("translator", "s", "u")
    router.chat("proofreader", "s", "u")  # the same model: not asked again
    assert server.paths.count("/api/ps") == 1
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [r.get("context_length") for r in records] == [32768, None]


def test_no_minimum_or_a_server_that_does_not_say_never_stops_a_run():
    server = ContextServer(ollama_ctx=2048)
    _router(two_translators("qwen3.5-9b"), server).chat("translator", "s", "u")
    assert "/api/ps" not in server.paths  # context_length 0: not checked at all
    hosted = Config(models={"translator": ModelSpec(base_url="https://x.invalid/v1", model="m")})
    hosted.pipeline.context_length = 16384
    _router(hosted, ContextServer()).chat("translator", "s", "u")  # a hosted API: unknown


def test_thinking_on_raises_max_tokens_headroom_d54():
    from scanlation.config import THINKING_MIN_MAX_TOKENS

    on = resolve_models(apply_run_options(two_translators("qwen3.5-9b"), RunOptions(thinking=True)))
    off = resolve_models(
        apply_run_options(two_translators("qwen3.5-9b"), RunOptions(thinking=False))
    )
    assert on.model_for("translator").max_tokens >= THINKING_MIN_MAX_TOKENS
    assert on.model_for("qc").max_tokens >= THINKING_MIN_MAX_TOKENS
    assert off.model_for("translator").max_tokens == 2048


def test_thinking_cutoff_disables_thinking_on_retry_d54(tmp_path: Path):
    from scanlation.schema import OcrOut

    efforts: list[str | None] = []

    def server(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/chat/completions"):
            body = json.loads(request.content)
            efforts.append(body.get("reasoning_effort"))
            if len(efforts) == 1:
                return httpx.Response(
                    200, json={"choices": [{"message": {"content": ""}, "finish_reason": "length"}]}
                )
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"text": "ok"}'}, "finish_reason": "stop"}]
                },
            )
        return httpx.Response(200, json={"models": []})

    cfg = apply_run_options(two_translators("qwen3.5-9b"), RunOptions(thinking=True))
    client = httpx.Client(transport=httpx.MockTransport(server))
    router = OpenAICompatRouter(
        resolve_models(cfg), log_path=tmp_path / "calls.jsonl", client=client
    )
    res = router.chat("translator", "sys", "usr", schema=OcrOut)
    assert isinstance(res.parsed, OcrOut) and res.parsed.text == "ok"
    assert efforts == ["medium", "none"]
