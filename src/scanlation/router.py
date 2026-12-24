"""Model router: every agent talks to a role name, never to a specific model.

The real router speaks the OpenAI-compatible chat API (Ollama, llama.cpp server,
Gemini's OpenAI endpoint, OpenRouter). The fake router runs the whole pipeline in
tests with no GPU and no network.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, TypeVar

import httpx
from PIL import Image
from pydantic import BaseModel, ValidationError

from . import backends
from .config import Config, ModelSpec, thinking_update

T = TypeVar("T", bound=BaseModel)
ImageInput = Path | str | Image.Image
REPLY_LOG_CHARS = 8000  # replies longer than this are cut in calls.jsonl


class RouterError(RuntimeError):
    pass


class ReplyError(RouterError):
    """The model answered, but no attempt matched the schema. `replies` holds each attempt's
    text, so a caller can keep what is usable (D33: a QC reply cut off at max_tokens)."""

    def __init__(self, message: str, replies: Sequence[str] = ()):
        super().__init__(message)
        self.replies = list(replies)


@dataclass
class ChatResult:
    text: str
    parsed: BaseModel | None = None
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0


class Router(Protocol):
    def chat(
        self,
        role: str,
        system: str,
        user: str,
        *,
        images: Sequence[ImageInput] = (),
        schema: type[BaseModel] | None = None,
        payload: dict[str, Any] | None = None,
        tag: str = "",
    ) -> ChatResult: ...

    def unload_all(self) -> None: ...


# ---- helpers -----------------------------------------------------------------------------

# Qwen's <think>...</think>, and Gemma 4's thought channel, which it writes even with
# thinking off (an empty "<|channel>thought\n<channel|>" before the answer).
_THINK_RE = re.compile(
    r"<think>.*?</think>|<\|channel>\s*thought.*?<channel\|>", re.DOTALL | re.IGNORECASE
)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json(text: str) -> str:
    """Pull the JSON object out of a model reply (drops think blocks and code fences)."""
    text = _THINK_RE.sub("", text).strip()
    fenced = _FENCE_RE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in model reply")
    return text[start : end + 1]


def parse_reply(text: str, schema: type[T]) -> T:
    return schema.model_validate_json(extract_json(text))


def salvage_items(text: str, key: str) -> list[dict[str, Any]]:
    """The complete objects of the list `key` in a JSON reply that was cut off part way
    (D33): '{"issues": [{...}, {...}, {"block_id": "b0' gives the first two."""
    text = _THINK_RE.sub("", text)
    found = re.search(r'"' + re.escape(key) + r'"\s*:\s*\[', text)
    if found is None:
        return []
    decoder = json.JSONDecoder()
    pos, items = found.end(), []
    while True:
        while pos < len(text) and text[pos] in " \t\r\n,":
            pos += 1
        if pos >= len(text) or text[pos] != "{":
            break
        try:
            item, pos = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            break  # the object the reply was cut in
        if isinstance(item, dict):
            items.append(item)
    return items


def encode_image(image: ImageInput, max_side: int = 1280) -> str:
    """Return a base64 JPEG data URL, downscaled so the longest side is at most max_side."""
    img = image if isinstance(image, Image.Image) else Image.open(image)
    img = img.convert("RGB")
    longest = max(img.size)
    if longest > max_side:
        scale = max_side / longest
        img = img.resize(
            (round(img.width * scale), round(img.height * scale)), Image.Resampling.LANCZOS
        )
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class CallLog:
    """Append-only JSONL of LLM calls. The evaluation reads cost and time per page from it."""

    def __init__(self, path: Path | None):
        self.path = path

    def write(self, record: dict[str, Any]) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---- real router -------------------------------------------------------------------------


class OpenAICompatRouter:
    def __init__(
        self,
        cfg: Config,
        log_path: Path | None = None,
        client: httpx.Client | None = None,
    ):
        self.cfg = cfg
        self.log = CallLog(log_path)
        self.client = client or httpx.Client()
        self._loaded: tuple[str, str] | None = None  # (base_url, model) last used
        self._no_schema: set[tuple[str, str]] = set()  # servers that rejected json_schema
        self._context_checked: set[tuple[str, str]] = set()  # see _check_context

    def chat(
        self,
        role: str,
        system: str,
        user: str,
        *,
        images: Sequence[ImageInput] = (),
        schema: type[BaseModel] | None = None,
        payload: dict[str, Any] | None = None,
        tag: str = "",
    ) -> ChatResult:
        spec = self.cfg.model_for(role)
        self._swap_to(spec)
        content: Any = user
        if images and spec.vision:
            content = [{"type": "text", "text": user}] + [
                {"type": "image_url", "image_url": {"url": encode_image(i, spec.max_image_side)}}
                for i in images
            ]
        # No system message when there is none: a model trained on one exact user prompt
        # (TranslateGemma, the B-MT baseline) must get that prompt alone.
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": content})
        asked = len(messages)
        last_error = ""
        replies: list[str] = []
        for attempt in range(2):
            started = time.perf_counter()
            data = self._post(spec, messages, schema)
            latency = time.perf_counter() - started
            context = self._check_context(spec)  # the model is loaded now
            choice = data["choices"][0]
            text = (choice["message"].get("content") or "").strip()
            cut_off = choice.get("finish_reason") == "length"
            replies.append(text)
            usage = data.get("usage") or {}
            result = ChatResult(
                text=text,
                model=spec.model,
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
                latency_s=latency,
            )
            ok = True
            if schema is not None:
                try:
                    result.parsed = parse_reply(text, schema)
                except (ValueError, ValidationError) as exc:
                    ok = False
                    last_error = str(exc)[:500]
            self.log.write(
                {
                    "ts": time.time(),
                    "role": role,
                    "model": spec.model,
                    "tag": tag,
                    "attempt": attempt,
                    "ok": ok,
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    "latency_s": round(latency, 3),
                    "cut_off": cut_off,
                    **({"context_length": context} if context else {}),
                    # the raw reply, so a false QC ticket can be traced to what the model said
                    "reply": text[:REPLY_LOG_CHARS],
                }
            )
            if ok:
                return result
            if cut_off:  # D33: hit max_tokens; asking again as is gets the same cut
                if not text:
                    # D54: model spent the whole token budget inside thinking and emitted
                    # empty content; turn thinking off on retry so the call can finish.
                    spec = spec.model_copy(update=thinking_update(spec, False))
                retry = (
                    f"That reply was cut off at the {spec.max_tokens}-token limit. Reply again, "
                    "much shorter: only the items that matter, short messages, one valid "
                    "JSON object only."
                )
            else:
                retry = (
                    "That reply did not match the required JSON schema "
                    f"({last_error}). Reply again with one valid JSON object only."
                )
            messages = messages[:asked] + [
                {"role": "assistant", "content": text},
                {"role": "user", "content": retry},
            ]
        raise ReplyError(
            f"{role}: model reply was not valid JSON after a retry: {last_error}", replies
        )

    def _post(
        self, spec: ModelSpec, messages: list[dict[str, Any]], schema: type[BaseModel] | None
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": spec.model,
            "messages": messages,
            "temperature": spec.temperature,
            "max_tokens": spec.max_tokens,
            "stream": False,
        }
        if spec.seed is not None:
            body["seed"] = spec.seed
        if spec.reasoning_effort:
            body["reasoning_effort"] = spec.reasoning_effort
        body.update(spec.extra_body)  # per-server extras (llama.cpp chat_template_kwargs)
        server = (spec.base_url, spec.model)
        if schema is not None and spec.json_schema and server not in self._no_schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
            }
        headers = {"Content-Type": "application/json"}
        if spec.api_key_env:
            key = os.environ.get(spec.api_key_env)
            if not key:
                raise RouterError(f"Environment variable {spec.api_key_env} is not set")
            headers["Authorization"] = f"Bearer {key}"
        url = spec.base_url.rstrip("/") + "/chat/completions"
        try:
            resp = self.client.post(url, json=body, headers=headers, timeout=spec.timeout_s)
            if resp.status_code == 400 and "response_format" in body:
                # This server does not accept a JSON schema: rely on the prompt instead.
                self._no_schema.add(server)
                body.pop("response_format")
                resp = self.client.post(url, json=body, headers=headers, timeout=spec.timeout_s)
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:400]
            raise RouterError(
                f"{spec.model} at {url}: HTTP {exc.response.status_code}: {detail}"
            ) from exc
        except httpx.HTTPError as exc:
            raise RouterError(
                f"Could not reach {url} ({exc}). Is the model server running? "
                "For Ollama: `ollama serve` and `ollama pull " + spec.model + "`."
            ) from exc
        return resp.json()

    def _check_context(self, spec: ModelSpec) -> int | None:
        """The `context_length` run option: once per model, after its first call (when the
        server has loaded it), the context window it was loaded with. A window smaller than
        the run asks for stops the run, since the server would cut long prompts (the chapter
        close, D35) without saying so. None: not checked, or the server does not say."""
        need = self.cfg.pipeline.context_length
        server = (spec.base_url, spec.model)
        if need <= 0 or server in self._context_checked:
            return None
        self._context_checked.add(server)
        have = backends.context_length(self.client, spec)
        if have is not None and have < need:
            raise RouterError(
                f"{spec.model} is loaded with a {have}-token context window, but this run asks "
                f"for at least {need} (--context-length). The server sets it when it loads "
                f"the model: for Ollama set OLLAMA_CONTEXT_LENGTH={need} and restart it (or "
                f"give the model num_ctx {need} in a Modelfile); start llama-server with "
                f"-c {need}."
            )
        return have

    # -- VRAM: keep one LLM resident at a time on a 10 GB card
    def _swap_to(self, spec: ModelSpec) -> None:
        current = (spec.base_url, spec.model)
        if self._loaded and self._loaded != current:
            self._unload(*self._loaded)
        self._loaded = current

    def _unload(self, base_url: str, model: str) -> None:
        """Free the model on its server, whatever the backend (D8: this used to work only
        for Ollama on port 11434)."""
        specs = [s for s in self.cfg.models.values() if (s.base_url, s.model) == (base_url, model)]
        if not specs or not specs[0].ollama_unload:
            return
        backends.unload(self.client, specs[0])

    def unload_all(self) -> None:
        if self._loaded:
            self._unload(*self._loaded)
            self._loaded = None


# ---- fake router -------------------------------------------------------------------------


@dataclass
class FakeCall:
    role: str
    system: str
    user: str
    images: int
    schema: type[BaseModel] | None
    payload: dict[str, Any]
    tag: str


FakeHandler = Callable[[FakeCall], "BaseModel | dict[str, Any] | str"]


@dataclass
class FakeRouter:
    """Scripted stand-in for the LLMs. Handlers get the structured payload the agent built."""

    handlers: dict[str, FakeHandler] = field(default_factory=dict)
    log_path: Path | None = None
    calls: list[FakeCall] = field(default_factory=list)

    def chat(
        self,
        role: str,
        system: str,
        user: str,
        *,
        images: Sequence[ImageInput] = (),
        schema: type[BaseModel] | None = None,
        payload: dict[str, Any] | None = None,
        tag: str = "",
    ) -> ChatResult:
        call = FakeCall(role, system, user, len(images), schema, payload or {}, tag)
        self.calls.append(call)
        handler = self.handlers.get(role)
        if handler is None:
            raise RouterError(f"FakeRouter has no handler for role '{role}'")
        out = handler(call)
        if isinstance(out, BaseModel):
            text = out.model_dump_json()
        elif isinstance(out, dict):
            text = json.dumps(out, ensure_ascii=False)
        else:
            text = out
        try:
            parsed = parse_reply(text, schema) if schema is not None else None
        except (ValueError, ValidationError) as exc:
            # as the real router after its retry, so tests can script a bad reply
            raise ReplyError(f"{role}: model reply was not valid JSON: {exc}", [text]) from exc
        CallLog(self.log_path).write(
            {
                "ts": time.time(),
                "role": role,
                "model": "fake",
                "tag": tag,
                "ok": True,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "latency_s": 0.0,
            }
        )
        return ChatResult(text=text, parsed=parsed, model="fake")

    def unload_all(self) -> None:
        return None

    def count(self, role: str) -> int:
        return sum(1 for c in self.calls if c.role == role)


def build_router(cfg: Config, log_path: Path | None = None) -> Router:
    providers = {spec.provider for spec in cfg.models.values()}
    if providers == {"fake"}:
        from .demo import demo_router

        return demo_router(log_path)
    if "fake" in providers:
        raise RouterError("Mixing fake and real models in one config is not supported")
    return OpenAICompatRouter(cfg, log_path)
