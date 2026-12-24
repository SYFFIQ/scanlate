"""Model server backends: how to check, and how to unload, a model on each kind of server.

Every backend speaks the OpenAI-compatible chat API, so chat requests are the same for all
of them (`router.py`). What differs is the rest:

| Backend  | Health check                              | Unload (free VRAM)                    |
| -------- | ----------------------------------------- | ------------------------------------- |
| ollama   | GET <root>/api/tags: is the model pulled? | POST <root>/api/generate keep_alive 0 |
| llamacpp | GET <root>/health, GET <root>/models      | POST <root>/models/unload             |
| openai   | GET <base_url>/models (Gemini, ...)       | nothing to unload: not our GPU        |

A loaded model's context window (the `context_length` run option) comes from Ollama's
GET <root>/api/ps (`context_length`) and llama-server's GET <root>/props?model=...
(`default_generation_settings.n_ctx`); a hosted API does not say.

`<root>` is the base URL without its `/v1`. Before D8 the router only unloaded Ollama, and
only on port 11434, so a llama.cpp server (Gemma 4 26B-A4B with `--n-cpu-moe`) would have
stayed in VRAM next to the next model. The backend is `ModelSpec.backend`, or guessed from
the URL when it is not set (Ollama's port 11434, llama-server's 8080).

llama.cpp router mode (`llama-server --models-preset models.ini`) loads a model on the
first chat request that names it, and `/models/unload` frees it. Endpoints from the
llama.cpp server README.
"""

from __future__ import annotations

import contextlib
import os
from typing import Literal, Protocol

import httpx

from .config import ModelSpec

BackendName = Literal["ollama", "llamacpp", "openai"]


def server_root(base_url: str) -> str:
    return base_url.rstrip("/").removesuffix("/v1")


def backend_name(spec: ModelSpec) -> BackendName:
    if spec.backend:
        return spec.backend
    url = spec.base_url.lower()
    if ":11434" in url or "ollama" in url:
        return "ollama"
    if ":8080" in url or "llama" in url:
        return "llamacpp"
    return "openai"


def auth_headers(spec: ModelSpec) -> dict[str, str]:
    key = os.environ.get(spec.api_key_env) if spec.api_key_env else None
    return {"Authorization": f"Bearer {key}"} if key else {}


class Backend(Protocol):
    name: BackendName

    def health(self, client: httpx.Client, spec: ModelSpec) -> tuple[bool, str]:
        """(ready?, what was found), without loading the model."""
        ...

    def unload(self, client: httpx.Client, spec: ModelSpec) -> None:
        """Free the model's memory on the server (best effort)."""
        ...

    def context_length(self, client: httpx.Client, spec: ModelSpec) -> int | None:
        """The context window the server loaded the model with, or None if it does not say
        (or the model is not loaded)."""
        ...


class OllamaBackend:
    name: BackendName = "ollama"

    def health(self, client: httpx.Client, spec: ModelSpec) -> tuple[bool, str]:
        resp = client.get(server_root(spec.base_url) + "/api/tags", timeout=5)
        resp.raise_for_status()
        names = {m.get("name") for m in resp.json().get("models", [])}
        if spec.model in names or f"{spec.model}:latest" in names:
            return True, "pulled"
        return False, f"not pulled  ->  ollama pull {spec.model}"

    def unload(self, client: httpx.Client, spec: ModelSpec) -> None:
        # Ollama unloads a model when it gets a request with keep_alive 0
        client.post(
            server_root(spec.base_url) + "/api/generate",
            json={"model": spec.model, "keep_alive": 0},
            timeout=30,
        )

    def context_length(self, client: httpx.Client, spec: ModelSpec) -> int | None:
        resp = client.get(server_root(spec.base_url) + "/api/ps", timeout=5)
        resp.raise_for_status()
        names = {spec.model, f"{spec.model}:latest"}
        for loaded in resp.json().get("models", []):
            if names & {loaded.get("name"), loaded.get("model")}:
                value = loaded.get("context_length")
                return int(value) if value else None
        return None


class LlamaCppBackend:
    name: BackendName = "llamacpp"

    def health(self, client: httpx.Client, spec: ModelSpec) -> tuple[bool, str]:
        root = server_root(spec.base_url)
        health = client.get(root + "/health", timeout=5)
        if health.status_code not in (200, 503):  # 503: a model is still loading
            health.raise_for_status()
        resp = client.get(root + "/models", timeout=5)
        resp.raise_for_status()
        models = {m.get("id"): m for m in resp.json().get("data", [])}
        if spec.model not in models:
            return False, "not in the server's models (check the --models-preset file)"
        status = (models[spec.model].get("status") or {}).get("value", "")
        return True, f"in the router's models ({status or 'single-model server'})"

    def unload(self, client: httpx.Client, spec: ModelSpec) -> None:
        client.post(
            server_root(spec.base_url) + "/models/unload", json={"model": spec.model}, timeout=60
        )

    def context_length(self, client: httpx.Client, spec: ModelSpec) -> int | None:
        # router mode picks the model from the query; a single-model server ignores it
        resp = client.get(
            server_root(spec.base_url) + "/props", params={"model": spec.model}, timeout=5
        )
        resp.raise_for_status()
        value = (resp.json().get("default_generation_settings") or {}).get("n_ctx")
        return int(value) if value else None


class OpenAIBackend:
    name: BackendName = "openai"

    def health(self, client: httpx.Client, spec: ModelSpec) -> tuple[bool, str]:
        if spec.api_key_env and not os.environ.get(spec.api_key_env):
            return False, f"environment variable {spec.api_key_env} is not set"
        resp = client.get(
            spec.base_url.rstrip("/") + "/models", headers=auth_headers(spec), timeout=10
        )
        resp.raise_for_status()
        ids = {str(m.get("id", "")) for m in resp.json().get("data", [])}
        if not ids or spec.model in ids or f"models/{spec.model}" in ids:
            return True, "reachable"
        return False, "model not listed by the server"

    def unload(self, client: httpx.Client, spec: ModelSpec) -> None:
        return None  # a hosted API: nothing of ours to free

    def context_length(self, client: httpx.Client, spec: ModelSpec) -> int | None:
        return None  # a hosted API does not say


BACKENDS: dict[str, Backend] = {
    "ollama": OllamaBackend(),
    "llamacpp": LlamaCppBackend(),
    "openai": OpenAIBackend(),
}


def backend_for(spec: ModelSpec) -> Backend:
    return BACKENDS[backend_name(spec)]


def check(client: httpx.Client, spec: ModelSpec) -> tuple[bool, str]:
    """Health check that never raises: (ok, description with the backend's name)."""
    backend = backend_for(spec)
    try:
        ok, what = backend.health(client, spec)
    except (httpx.HTTPError, ValueError) as exc:
        return False, f"cannot reach {spec.base_url} ({backend.name}: {type(exc).__name__})"
    return ok, f"{spec.model} at {spec.base_url} ({backend.name}): {what}"


def unload(client: httpx.Client, spec: ModelSpec) -> None:
    """Unload, ignoring a server that is gone (best effort, like Ollama's keep_alive 0)."""
    with contextlib.suppress(httpx.HTTPError):
        backend_for(spec).unload(client, spec)


def context_length(client: httpx.Client, spec: ModelSpec) -> int | None:
    """The loaded model's context window, or None if the server does not say. Never raises."""
    try:
        return backend_for(spec).context_length(client, spec)
    except (httpx.HTTPError, ValueError, TypeError, AttributeError):
        return None
