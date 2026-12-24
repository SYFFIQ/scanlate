"""Translator: one multimodal call per page, with the series memory slice.

Translating per page (never per bubble) is the design rule from the literature review:
short isolated lines are where LLM translation is weakest.

Only lines that get typeset are sent. Text left in the art (skipped free text, margin text,
SFX) is often OCR noise, and in Test 3 it fed nonsense to the translator and to QC (D19).
Lines that are only punctuation are filled in without a model call (D18), and a fix round
may not rename a glossary term on one page only (D22).
"""

from __future__ import annotations

from .. import prompts
from ..deps import Deps
from ..memory import MemorySlice, uses_term
from ..overlay import numbered_page
from ..schema import PageScript, TextBlock, Ticket, TranslationOut
from ..textrules import plausible_term, real_speaker, symbol_line, tidy_translation
from . import typesetter


def previous_lines(deps: Deps, page: PageScript, limit: int = 12) -> list[tuple[str, str]]:
    ids = deps.ws.page_ids()
    if page.page_id not in ids or ids.index(page.page_id) == 0:
        return []
    prev = deps.ws.load(ids[ids.index(page.page_id) - 1])
    pairs = [(b.source_text, b.translation) for b in prev.ordered() if b.translation]
    return pairs[-limit:]


def memory_slice(deps: Deps, page: PageScript) -> MemorySlice:
    if not deps.cfg.pipeline.use_memory:
        return MemorySlice()
    mem_cfg = deps.cfg.memory
    return deps.memory.retrieve(
        page.source_text(),
        chapter=page.chapter,
        speakers=[b.speaker for b in page.blocks if b.speaker],
        previous_page=previous_lines(deps, page),
        similar_k=mem_cfg.similar_lines,
        summaries_n=mem_cfg.summaries,
    )


def model_lines(page: PageScript) -> list[TextBlock]:
    """Lines the model translates: typeset, read by the OCR, and with words in them. A
    bubble with no read (D3) waits for a person: with nothing to translate, the model
    would invent a line."""
    return [
        b
        for b in page.ordered()
        if not b.skip and b.source_text.strip() and symbol_line(b.source_text) is None
    ]


def fill_symbol_lines(page: PageScript) -> None:
    """Punctuation-only lines ("！", "！？", "…") are rendered directly."""
    for block in page.blocks:
        if block.skip:
            continue
        fixed = symbol_line(block.source_text)
        if fixed is not None:
            block.translation = block.draft = fixed


def line_items(page: PageScript, with_translation: bool = False) -> list[dict]:
    items = []
    for block in model_lines(page):
        item = {
            "id": block.id,
            "kind": block.kind,
            "budget": block.char_budget,
            "text": block.source_text,
            "panel": block.panel,
        }
        if block.speaker:
            item["speaker"] = block.speaker
        if with_translation:
            item["translation"] = block.translation
        items.append(item)
    return items


def page_image(deps: Deps, page: PageScript) -> list:
    """The page the model looks at: the numbered copy (D10), or the raw page."""
    if not deps.cfg.pipeline.use_image:
        return []
    if deps.cfg.pipeline.numbered_image:
        typeset = [b for b in page.ordered() if not b.skip]
        return [numbered_page(deps.ws.root, page, typeset)]
    return [deps.ws.root / page.images["raw"]]


def image_note(deps: Deps) -> str:
    """The prompt's note about the numbered page, when the model gets one."""
    pipeline = deps.cfg.pipeline
    return prompts.NUMBERED_IMAGE_NOTE if pipeline.use_image and pipeline.numbered_image else ""


def apply(
    deps: Deps, page: PageScript, out: TranslationOut, first_pass: bool, allowed: set[str]
) -> None:
    for line in out.lines:
        block = page.block(line.id)
        if block is None or line.id not in allowed or not line.translation.strip():
            continue
        block.translation = tidy_translation(block.source_text, line.translation)
        if first_pass:
            block.draft = block.translation
        speaker = real_speaker(line.speaker)  # D43: never the string "null"
        if speaker:
            block.speaker = speaker
        if line.note:
            block.note = line.note
        if line.tl_note and line.tl_note.strip():
            block.tl_note = line.tl_note.strip()
    if deps.cfg.pipeline.use_memory:
        text = page.source_text()
        for term in out.new_terms:
            # Only real terms that appear in a typeset line of this page (Test 3 proposed
            # "なっ．．" => "Natsu...", which then kept a QC fix from correcting the line).
            if term.term.strip() not in text:
                continue
            if not plausible_term(term.term, term.translation, page.source_lang, term.type):
                continue
            deps.memory.propose_term(
                term.term, term.translation, term.type, term.note, page.chapter
            )


def keep_terms(deps: Deps, page: PageScript, before: dict[str, str]) -> list[str]:
    """Undo a revision that dropped a glossary term the line used before (D22: a QC fix
    renamed ゴミ場荒らし on two pages while the rest of the chapter kept the first name).
    Returns the ids of the lines put back."""
    if not deps.cfg.pipeline.use_memory:
        return []
    restored = []
    for block_id, old in before.items():
        block = page.block(block_id)
        if block is None or block.translation == old:
            continue
        for entry in deps.memory.terms_in(block.source_text):
            agreed = entry.status == "locked" or (
                entry.status == "proposed"
                and plausible_term(entry.term, entry.translation, page.source_lang, entry.type)
            )
            if (
                agreed
                and uses_term(old, entry.translation)
                and not uses_term(block.translation, entry.translation)
            ):
                block.translation = old
                restored.append(block_id)
                break
    return restored


def translate_page(deps: Deps, page: PageScript) -> PageScript:
    cfg = deps.cfg
    fill_symbol_lines(page)
    typesetter.set_budgets(page, cfg.typeset)
    lines = line_items(page)
    if not lines:
        page.status = "translated"
        deps.ws.save(page)
        return page
    memory = memory_slice(deps, page)
    src, tgt = prompts.lang(page.source_lang), prompts.lang(page.target_lang)
    parts = []
    context = memory.render(cfg.memory.budget_tokens)
    if context:
        parts.append(context)
    parts.append(f"PAGE {page.index + 1} LINES (reading order)\n" + prompts.format_lines(lines))
    result = deps.router.chat(
        "translator",
        prompts.TRANSLATOR_SYSTEM.format(src=src, tgt=tgt)
        + prompts.language_notes(page.source_lang, page.target_lang)
        + image_note(deps),
        "\n\n".join(parts),
        images=page_image(deps, page),
        schema=TranslationOut,
        payload={
            "mode": "translate",
            "lines": lines,
            "locked": [(g.term, g.translation) for g in memory.locked],
        },
        tag=page.page_id,
    )
    assert isinstance(result.parsed, TranslationOut)
    apply(deps, page, result.parsed, first_pass=True, allowed={item["id"] for item in lines})
    page.status = "translated"
    deps.ws.save(page)
    return page


def revise_page(deps: Deps, page: PageScript, tickets: list[Ticket]) -> PageScript:
    """Fix round: rewrite only the lines QC ticketed."""
    lines = line_items(page, with_translation=True)
    on_page = {item["id"] for item in lines}
    targets = [t for t in tickets if t.block_id in on_page]
    if not targets:
        return page
    memory = memory_slice(deps, page)
    ticketed = {t.block_id for t in targets if t.block_id}
    src, tgt = prompts.lang(page.source_lang), prompts.lang(page.target_lang)
    script = "\n".join(
        f"{item['id']} [budget {item['budget']} chars] {item['text']}\n"
        f"    current: {item['translation']}"
        for item in lines
    )
    ticket_rows = "\n".join(
        f"- {t.block_id} ({t.category}, {t.severity}): {t.message}"
        + (f" Suggestion: {t.suggestion}" if t.suggestion else "")
        for t in targets
    )
    parts = []
    context = memory.render(deps.cfg.memory.budget_tokens)
    if context:
        parts.append(context)
    parts.append("PAGE SCRIPT\n" + script)
    parts.append("QC TICKETS TO FIX\n" + ticket_rows)
    result = deps.router.chat(
        "translator",
        prompts.REVISER_SYSTEM.format(src=src, tgt=tgt)
        + prompts.language_notes(page.source_lang, page.target_lang)
        + image_note(deps),
        "\n\n".join(parts),
        images=page_image(deps, page),
        schema=TranslationOut,
        payload={
            "mode": "revise",
            "lines": [item for item in lines if item["id"] in ticketed],
            "tickets": [t.model_dump() for t in targets],
            "locked": [(g.term, g.translation) for g in memory.locked],
        },
        tag=f"{page.page_id}:revise",
    )
    assert isinstance(result.parsed, TranslationOut)
    before = {b.id: b.translation for b in page.blocks if b.id in ticketed}
    apply(deps, page, result.parsed, first_pass=False, allowed=ticketed)
    restored = keep_terms(deps, page, before)
    for ticket in targets:
        # D28: the glossary wins over an LLM reviewer. A ticket whose fix would rename an
        # agreed term (p017 in the fresh Test 3 rerun) stays as a note instead of blocking.
        if ticket.block_id in restored and ticket.source == "llm" and ticket.severity != "critical":
            ticket.severity = "minor"
            ticket.message += " (Kept as it was: the fix would have renamed a glossary term.)"
    deps.ws.save(page)
    return page


def retranslate_line(deps: Deps, page: PageScript, block_id: str) -> str:
    """A new translation for one line (the Review tab's "Re-translate this line", after a
    person corrected the OCR read). The model sees the whole page as usual; only this
    line's answer is used. Returns it without changing the page script: the app holds it as
    an edit for the person to accept."""
    block = page.block(block_id)
    if block is None or block.skip or not block.source_text.strip():
        return ""
    fixed = symbol_line(block.source_text)
    if fixed is not None:
        return fixed
    cfg = deps.cfg
    typesetter.set_budgets(page, cfg.typeset)
    lines = line_items(page)
    memory = memory_slice(deps, page)
    src, tgt = prompts.lang(page.source_lang), prompts.lang(page.target_lang)
    parts = []
    context = memory.render(cfg.memory.budget_tokens)
    if context:
        parts.append(context)
    parts.append(f"PAGE {page.index + 1} LINES (reading order)\n" + prompts.format_lines(lines))
    result = deps.router.chat(
        "translator",
        prompts.TRANSLATOR_SYSTEM.format(src=src, tgt=tgt)
        + prompts.language_notes(page.source_lang, page.target_lang)
        + image_note(deps),
        "\n\n".join(parts),
        images=page_image(deps, page),
        schema=TranslationOut,
        payload={"mode": "translate", "lines": lines, "locked": [], "only": block_id},
        tag=f"{page.page_id}:{block_id}:retranslate",
    )
    assert isinstance(result.parsed, TranslationOut)
    line = next((x for x in result.parsed.lines if x.id == block_id), None)
    return tidy_translation(block.source_text, line.translation) if line else ""


def run(deps: Deps, page_ids: list[str]) -> None:
    for page_id in page_ids:
        translate_page(deps, deps.ws.load(page_id))
