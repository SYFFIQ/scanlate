"""Run options: how the LLMs run for one chapter, chosen per run rather than in the config.

| Option           | What it changes                                                        |
| ---------------- | ---------------------------------------------------------------------- |
| `temperature`    | the translator's model (translating, proofreading, closing); QC keeps  |
|                  | its own, 0.0 by default                                                |
| `thinking`       | on or off for every LLM role (Ollama: `reasoning_effort`; llama.cpp:   |
|                  | `chat_template_kwargs.enable_thinking` when the model sets it)         |
| `max_qc_rounds`  | QC fix rounds before the review pause                                  |
| `context_length` | the least context window each LLM must be loaded with. Ollama and      |
|                  | llama-server set it when they load a model, never per request          |
|                  | (`OLLAMA_CONTEXT_LENGTH` or a Modelfile's `num_ctx`; `llama-server     |
|                  | -c`), so the router checks it after a model's first call instead      |
| `review`         | when the run pauses for a person: on_tickets, always or never          |
| `sfx`            | SFX subtitles (phase 7): off or subtitle                               |

Set on the command line (`scanlate run --temperature 0.4 --thinking on`). A fresh run saves
the options it was given in the chapter's run_settings.json and removes the rest, so
`--continue`, `scanlate resume` and the app's Approve use the same ones and a run can be
repeated. Options not given keep the config's values. Evaluation runs (ablate, context, b0)
take no options: they always run on the config's values.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

from .config import Config

OPTION_KEYS = ("temperature", "thinking", "max_qc_rounds", "context_length", "review", "sfx")
SFX_MODES = ("off", "subtitle")
REVIEW_POLICIES = ("on_tickets", "always", "never")
# The app's review menu. It saves the label in run_settings.json, so both forms are read.
REVIEW_CHOICES: dict[str, str | None] = {
    "As in the config file": None,
    "Pause only when tickets remain": "on_tickets",
    "Always pause before closing": "always",
    "Never pause": "never",
}


def review_policy(value: str | None) -> str | None:
    """on_tickets, always or never, from a policy or the app's menu label; else None."""
    if value in REVIEW_POLICIES:
        return value
    return REVIEW_CHOICES.get(value or "")


@dataclass(frozen=True)
class RunOptions:
    temperature: float | None = None
    thinking: bool | None = None
    max_qc_rounds: int | None = None
    context_length: int | None = None
    review: str | None = None  # on_tickets | always | never
    sfx: str | None = None  # off | subtitle

    @classmethod
    def from_args(cls, args: Any) -> RunOptions:
        """From a parsed command line; a command without the flags gives no options."""
        thinking = getattr(args, "thinking", None)
        return cls(
            temperature=getattr(args, "temperature", None),
            thinking=None if thinking is None else thinking == "on",
            max_qc_rounds=getattr(args, "max_qc_rounds", None),
            context_length=getattr(args, "context_length", None),
            review=review_policy(getattr(args, "review", None)),
            sfx=getattr(args, "sfx", None),
        )

    @classmethod
    def from_saved(cls, saved: dict[str, Any]) -> RunOptions:
        """From run_settings.json. A value that does not parse counts as not given."""

        def number(key: str, kind: type) -> Any:
            try:
                return kind(saved[key]) if saved.get(key) not in (None, "") else None
            except (TypeError, ValueError):
                return None

        return cls(
            temperature=number("temperature", float),
            thinking={"on": True, "off": False}.get(str(saved.get("thinking", ""))),
            max_qc_rounds=number("max_qc_rounds", int),
            context_length=number("context_length", int),
            review=review_policy(saved.get("review")),
            sfx=saved.get("sfx") if saved.get("sfx") in SFX_MODES else None,
        )

    def over(self, other: RunOptions) -> RunOptions:
        """These options, with `other`'s where these give none (the command line over the
        saved ones)."""
        values = {}
        for f in fields(self):
            mine = getattr(self, f.name)
            values[f.name] = mine if mine is not None else getattr(other, f.name)
        return RunOptions(**values)

    def to_saved(self) -> dict[str, str | None]:
        """As run_settings.json stores them (strings); None for an option not given."""
        thinking = None if self.thinking is None else ("on" if self.thinking else "off")
        return {
            "temperature": None if self.temperature is None else f"{self.temperature:g}",
            "thinking": thinking,
            "max_qc_rounds": None if self.max_qc_rounds is None else str(self.max_qc_rounds),
            "context_length": None if self.context_length is None else str(self.context_length),
            "review": self.review,
            "sfx": self.sfx,
        }

    def describe(self) -> str:
        """'temperature 0.4, thinking on', or '' when no option is given."""
        given = [(k, v) for k, v in self.to_saved().items() if v is not None]
        return ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in given)


def apply_run_options(cfg: Config, options: RunOptions | None) -> Config:
    """The config with the options given; the rest stay as configured. The review policy
    applies only when QC runs (the b1 preset never pauses), as in `resolve_run_config`.
    Temperature and thinking reach the models in `config.resolve_models`, after the
    translator choice."""
    if options is None:
        return cfg
    out = cfg.model_copy(deep=True)
    pipeline = out.pipeline
    if options.temperature is not None:
        pipeline.temperature = options.temperature
    if options.thinking is not None:
        pipeline.thinking = options.thinking
    if options.max_qc_rounds is not None:
        pipeline.max_qc_rounds = options.max_qc_rounds
    if options.context_length is not None:
        pipeline.context_length = options.context_length
    if options.review is not None and pipeline.use_qc:
        pipeline.human_review = options.review  # type: ignore[assignment]
    if options.sfx is not None:
        out.sfx.mode = options.sfx  # type: ignore[assignment]
    return out


def save_options(ws: Any, options: RunOptions, keys: tuple[str, ...] = OPTION_KEYS) -> None:
    """Record a fresh run's options in run_settings.json: the ones given are saved and the
    others removed, so a resume never picks up an earlier run's options."""
    saved = options.to_saved()
    ws.save_run_settings(**{k: saved[k] for k in keys})
    ws.forget_run_settings(*(k for k in keys if saved[k] is None))


def effective_options(cfg: Config) -> dict[str, Any]:
    """What a run really used, for the chapter report: `cfg` after `resolve_models`."""
    try:
        translator = cfg.model_for("translator")
    except KeyError:
        translator = None
    return {
        "temperature": translator.temperature if translator else None,
        "thinking": thinking_of(translator) if translator else None,
        "max_qc_rounds": cfg.pipeline.max_qc_rounds,
        "review": cfg.pipeline.human_review,
        "context_length": cfg.pipeline.context_length or None,  # None: not checked
        "sfx": cfg.sfx.mode,
    }


def thinking_of(spec: Any) -> bool | None:
    """Whether a model's requests ask it to think: True, False, or None (left to the
    server's default)."""
    kwargs = spec.extra_body.get("chat_template_kwargs")
    if isinstance(kwargs, dict) and "enable_thinking" in kwargs:
        return bool(kwargs["enable_thinking"])
    if spec.reasoning_effort:
        return spec.reasoning_effort != "none"
    return None
