"""The B-MT baseline (`--preset bmt`, a row in `scanlate ablate`): a dedicated machine
translation model in place of the translator agent.

TranslateGemma 12B (Google, Gemma licence; `ollama pull translategemma:12b`, 8.1 GB)
translates each line the page reader found on its own, with the exact prompt its chat
template builds (`chat_template.jinja` on its model card): no image, no series memory, no
neighbouring lines, no proofreader and no QC. The pages are then cleaned and typeset as
usual, so the comparison with B1 and the full pipeline (B2) is about the translation only.

TranslateGemma's chat template takes one user message and no system message, and Ollama's
template for it passes the user message through as written, so the router sends this
prompt alone. The reply is plain text, not JSON.

Its technical report found Japanese to English worse than plain Gemma 3 in human
evaluation, mostly from names: that is what this baseline is for.
"""

from __future__ import annotations

from collections.abc import Iterable

from .agents import typesetter
from .agents.translator import fill_symbol_lines, model_lines
from .deps import Deps
from .router import RouterError
from .schema import PageScript
from .textrules import tidy_translation

# The languages this project uses, as TranslateGemma's template names them.
LANGUAGES = {
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
    "en": "English",
    "ms": "Malay",
    "id": "Indonesian",
}


def prompt(text: str, source_lang: str, target_lang: str) -> str:
    """The user turn TranslateGemma's chat template builds for a text item."""
    src = LANGUAGES.get(source_lang)
    tgt = LANGUAGES.get(target_lang)
    if src is None or tgt is None:
        raise ValueError(f"B-MT has no language name for {source_lang} or {target_lang}")
    return (
        f"You are a professional {src} ({source_lang}) to {tgt} ({target_lang}) translator. "
        f"Your goal is to accurately convey the meaning and nuances of the original {src} "
        f"text while adhering to {tgt} grammar, vocabulary, and cultural sensitivities.\n"
        f"Produce only the {tgt} translation, without any additional explanations or "
        f"commentary. Please translate the following {src} text into {tgt}:\n\n\n"
        f"{text.strip()}"
    )


def clean_reply(text: str) -> str:
    """The translation from a reply: one line, without quotes the model may add."""
    text = " ".join(text.split())
    if len(text) >= 2 and text[0] + text[-1] in ('""', "''", "“”", "「」", "『』"):
        text = text[1:-1].strip()
    return text


def translate_page(deps: Deps, page: PageScript) -> PageScript:
    fill_symbol_lines(page)
    typesetter.set_budgets(page, deps.cfg.typeset)
    for block in model_lines(page):
        result = deps.router.chat(
            "bmt",
            "",  # TranslateGemma takes no system message
            prompt(block.source_text, page.source_lang, page.target_lang),
            payload={"mode": "bmt", "text": block.source_text},
            tag=f"{page.page_id}:{block.id}:bmt",
        )
        reply = clean_reply(result.text)
        if reply:
            block.translation = block.draft = tidy_translation(block.source_text, reply)
    page.status = "translated"
    deps.ws.save(page)
    return page


def run(deps: Deps, page_ids: Iterable[str]) -> None:
    try:
        deps.cfg.model_for("bmt")
    except KeyError as exc:
        raise RouterError(
            "The bmt preset needs a `bmt` model under models: in pipeline.yaml "
            "(TranslateGemma 12B: `ollama pull translategemma:12b`)."
        ) from exc
    for page_id in page_ids:
        translate_page(deps, deps.ws.load(page_id))
