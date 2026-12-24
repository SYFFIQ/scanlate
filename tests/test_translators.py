"""Phase 3, translator choice: router backends (D8), the cross-family QC rule (D9), the
same_family_qc ablation, Gemma 4's thought block and the --translator switch. Every server
is a mock transport: no Ollama, no llama.cpp, no network."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from scanlation import backends
from scanlation.cli import main
from scanlation.config import (
    Config,
    ModelSpec,
    TranslatorChoice,
    apply_preset,
    family_from_name,
    load_config,
    qc_family_problem,
    resolve_models,
)
from scanlation.doctor import run_checks
from scanlation.router import OpenAICompatRouter, extract_json
from scanlation.schema import TranslationOut

REPO = Path(__file__).resolve().parent.parent
QWEN = ModelSpec(model="qwen3.5:9b", vision=True, label="Qwen3.5-9B (Ollama)")
GEMMA_E4B = ModelSpec(model="gemma4:e4b", vision=True, temperature=0.0)
GEMMA_26B = ModelSpec(
    backend="llamacpp",
    base_url="http://localhost:8080/v1",
    model="gemma-4-26b-a4b",
    family="gemma",
    vision=True,
    reasoning_effort=None,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)


def two_translators(choice: str = "") -> Config:
    cfg = Config(
        models={
            "translator": QWEN,
            "proofreader": QWEN.model_copy(update={"vision": False}),
            "director": QWEN.model_copy(update={"vision": False}),
            "qc": GEMMA_E4B,
        },
        translators=[
            TranslatorChoice(name="qwen3.5-9b", model=QWEN),
            TranslatorChoice(name="gemma4-26b", model=GEMMA_26B),
        ],
    )
    cfg.pipeline.translator = choice
    return cfg


# ---- families and the QC rule (D9) -------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "family"),
    [
        ("qwen3.5:9b", "qwen"),
        ("gemma4:e4b", "gemma"),
        ("ggml-org/gemma-4-26b-a4b-it-GGUF:Q4_K_M", "gemma"),
        ("gemini-2.5-flash", "gemini"),
        ("mistral-small3.2:24b", "mistral"),
        ("somethingnew-7b", "somethingnew"),
    ],
)
def test_model_family_from_its_name(model: str, family: str):
    assert family_from_name(model) == family


def test_qwen_translator_keeps_gemma_qc():
    cfg = resolve_models(two_translators("qwen3.5-9b"))
    assert cfg.models["translator"].model == "qwen3.5:9b"
    assert cfg.models["qc"].model == "gemma4:e4b"
    assert qc_family_problem(two_translators("qwen3.5-9b")) is None


def test_gemma_translator_gets_qwen_qc():
    cfg = resolve_models(two_translators("gemma4-26b"))
    for role in ("translator", "proofreader", "director"):
        assert cfg.models[role].model == "gemma-4-26b-a4b"
    assert cfg.models["translator"].vision and not cfg.models["proofreader"].vision
    qc = cfg.models["qc"]
    assert qc.model == "qwen3.5:9b" and qc.vision and qc.temperature == 0.0
    assert resolve_models(cfg).models == cfg.models  # safe to resolve twice


def test_no_choice_leaves_the_models_as_written():
    cfg = two_translators()
    assert resolve_models(cfg).models == cfg.models


def test_same_family_qc_preset_puts_qc_on_the_translator():
    cfg = resolve_models(apply_preset(two_translators("gemma4-26b"), "same_family_qc"))
    assert cfg.models["qc"].model == "gemma-4-26b-a4b"
    assert qc_family_problem(apply_preset(two_translators("gemma4-26b"), "same_family_qc")) is None


def test_same_family_with_no_alternative_is_reported():
    cfg = Config(models={"translator": GEMMA_26B, "qc": GEMMA_E4B})
    assert resolve_models(cfg).models["qc"].model == "gemma4:e4b"  # nothing else to use
    problem = qc_family_problem(cfg)
    assert problem is not None and "same model family" in problem


def test_gemma_4_12b_runs_on_ollama_with_qwen_qc():
    cfg = load_config(REPO / "config" / "pipeline.yaml")
    choice = cfg.translator_choice("gemma4-12b")
    assert choice.display() == "Balanced: Gemma 4 12B (Ollama)"
    assert (choice.model.model, choice.model.backend, choice.model.vision) == (
        "gemma4:12b-it-qat",
        "ollama",
        True,
    )
    assert choice.model.reasoning_effort == "none"  # thinking off on Ollama
    cfg.pipeline.translator = "gemma4-12b"
    resolved = resolve_models(cfg)
    assert resolved.models["translator"].model == "gemma4:12b-it-qat"
    assert resolved.models["director"].vision is False
    assert resolved.models["qc"].model == "qwen3.5:9b"  # QC on the other family


def test_a_choice_without_speed_shows_its_label_only():
    assert TranslatorChoice(name="x", model=QWEN).display() == "Qwen3.5-9B (Ollama)"


def test_unknown_translator_names_the_choices():
    with pytest.raises(KeyError, match="qwen3.5-9b, gemma4-26b"):
        resolve_models(two_translators("llama"))


def test_pipeline_yaml_translators_follow_the_rule():
    cfg = load_config(REPO / "config" / "pipeline.yaml")
    assert [c.name for c in cfg.translators] == ["qwen3.5-9b", "gemma4-12b", "gemma4-26b"]
    assert [c.speed for c in cfg.translators] == ["fast", "balanced", "best"]
    assert resolve_models(cfg).models == cfg.models  # no choice: today's default run
    for name, qc_family in (
        ("qwen3.5-9b", "gemma"),
        ("gemma4-12b", "qwen"),
        ("gemma4-26b", "qwen"),
    ):
        cfg.pipeline.translator = name
        assert resolve_models(cfg).models["qc"].family_name() == qc_family
        assert qc_family_problem(cfg) is None


# ---- router backends: unload on every server (D8) -------------------------------------------


def _reply(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


class Recorder:
    def __init__(self, content: str = "ok"):
        self.content = content
        self.requests: list[tuple[str, str, dict]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        self.requests.append(
            (request.url.host + ":" + str(request.url.port), request.url.path, body)
        )
        if request.url.path.endswith("/chat/completions"):
            return _reply(self.content)
        return httpx.Response(200, json={"success": True})


def test_switching_models_unloads_on_the_right_server():
    """Gemma translator on llama.cpp, Qwen QC on Ollama: each switch frees the other."""
    record = Recorder()
    cfg = resolve_models(two_translators("gemma4-26b"))
    router = OpenAICompatRouter(cfg, client=httpx.Client(transport=httpx.MockTransport(record)))
    router.chat("translator", "s", "u")
    router.chat("proofreader", "s", "u")  # same model on the same server: no unload
    router.chat("qc", "s", "u")  # unload Gemma on llama.cpp first
    router.chat("translator", "s", "u")  # unload Qwen on Ollama first
    router.unload_all()
    assert [(host, path) for host, path, _ in record.requests] == [
        ("localhost:8080", "/v1/chat/completions"),
        ("localhost:8080", "/v1/chat/completions"),
        ("localhost:8080", "/models/unload"),
        ("localhost:11434", "/v1/chat/completions"),
        ("localhost:11434", "/api/generate"),
        ("localhost:8080", "/v1/chat/completions"),
        ("localhost:8080", "/models/unload"),
    ]
    assert record.requests[2][2] == {"model": "gemma-4-26b-a4b"}
    assert record.requests[4][2] == {"model": "qwen3.5:9b", "keep_alive": 0}


def test_ollama_on_another_port_is_unloaded_too():
    record = Recorder()
    moved = QWEN.model_copy(update={"backend": "ollama", "base_url": "http://gpu-box:9000/v1"})
    cfg = Config(models={"translator": moved, "qc": GEMMA_E4B})
    router = OpenAICompatRouter(cfg, client=httpx.Client(transport=httpx.MockTransport(record)))
    router.chat("translator", "s", "u")
    router.chat("qc", "s", "u")
    assert ("gpu-box:9000", "/api/generate") in [(h, p) for h, p, _ in record.requests]


def test_a_hosted_api_is_never_unloaded():
    record = Recorder()
    gemini = ModelSpec(base_url="https://example.invalid/v1beta/openai", model="gemini-x")
    cfg = Config(models={"translator": gemini, "qc": QWEN})
    router = OpenAICompatRouter(cfg, client=httpx.Client(transport=httpx.MockTransport(record)))
    router.chat("translator", "s", "u")
    router.chat("qc", "s", "u")
    assert [p for _, p, _ in record.requests] == [
        "/v1beta/openai/chat/completions",
        "/v1/chat/completions",
    ]


def test_backend_is_guessed_from_the_url():
    assert backends.backend_name(QWEN) == "ollama"
    assert backends.backend_name(ModelSpec(base_url="http://127.0.0.1:8080/v1")) == "llamacpp"
    assert backends.backend_name(ModelSpec(base_url="https://openrouter.ai/api/v1")) == "openai"
    assert backends.backend_name(GEMMA_26B) == "llamacpp"


# ---- Gemma 4 on llama.cpp: request extras and the thought block ------------------------------


def test_extra_body_reaches_the_request():
    record = Recorder('{"lines": [], "new_terms": []}')
    cfg = Config(models={"translator": GEMMA_26B})
    router = OpenAICompatRouter(cfg, client=httpx.Client(transport=httpx.MockTransport(record)))
    router.chat("translator", "s", "u", schema=TranslationOut)
    body = record.requests[0][2]
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in body


def test_gemma_empty_thought_block_is_stripped():
    reply = '<|channel>thought\n<channel|>{"lines": [{"id": "b01", "translation": "Hi"}]}'
    assert json.loads(extract_json(reply))["lines"][0]["translation"] == "Hi"
    thinking = '<|channel>thought\nThe user wants {json}.<channel|>{"issues": []}'
    assert json.loads(extract_json(thinking)) == {"issues": []}
    record = Recorder(reply)
    cfg = Config(models={"translator": GEMMA_26B})
    router = OpenAICompatRouter(cfg, client=httpx.Client(transport=httpx.MockTransport(record)))
    parsed = router.chat("translator", "s", "u", schema=TranslationOut).parsed
    assert isinstance(parsed, TranslationOut) and parsed.lines[0].translation == "Hi"


# ---- doctor and CLI -----------------------------------------------------------------------------


def servers(request: httpx.Request) -> httpx.Response:
    """Ollama with both models pulled; llama.cpp not running."""
    if request.url.port == 11434 and request.url.path == "/api/tags":
        return httpx.Response(
            200, json={"models": [{"name": "qwen3.5:9b"}, {"name": "gemma4:e4b"}]}
        )
    raise httpx.ConnectError("refused")


def test_doctor_checks_each_translator():
    client = httpx.Client(transport=httpx.MockTransport(servers))
    cfg = two_translators()
    cfg.vision.detector, cfg.vision.ocr, cfg.vision.inpainter = "contour", "sidecar", "opencv"
    rows = {c.text.split(":")[0]: c for c in run_checks(cfg, client) if c.section == "Translators"}
    assert rows["qwen3.5-9b"].level == "ok" and "QC will use gemma4:e4b" in rows["qwen3.5-9b"].text
    gemma = rows["gemma4-26b"]
    assert gemma.level == "note"  # not in use: llama.cpp not set up yet is not a failure
    assert "cannot reach http://localhost:8080/v1" in gemma.text
    assert "QC will use Qwen3.5-9B (Ollama)" in gemma.text
    cfg.pipeline.translator = "gemma4-26b"
    failed = [c.text for c in run_checks(cfg, client) if c.level == "fail"]
    assert any(t.startswith("gemma4-26b") and t.endswith("(in use)") for t in failed)


def test_cli_rejects_an_unknown_translator(capsys: pytest.CaptureFixture[str], tmp_path: Path):
    assert main(["doctor", "--fake", "--translator", "nope", "--work-dir", str(tmp_path)]) == 1
    assert "Unknown translator 'nope'" in capsys.readouterr().out


def test_same_family_qc_is_an_ablation_preset():
    from scanlation.ablate import ordered_presets

    assert "same_family_qc" in ordered_presets(["full", "same_family_qc"])
