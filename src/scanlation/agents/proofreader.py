"""Proofreader: text-only polish and bubble length budget.

Uses the same model as the translator with a different prompt and no image. Its second
job is the fix round for overflow tickets: shorten the line until it fits its bubble.
"""

from __future__ import annotations

from .. import prompts
from ..deps import Deps
from ..schema import PageScript, ProofOut, Ticket
from ..textrules import symbol_line


def _glossary_block(deps: Deps, page: PageScript) -> str:
    if not deps.cfg.pipeline.use_memory:
        return ""
    locked = [g for g in deps.memory.terms_in(page.source_text()) if g.status == "locked"]
    if not locked:
        return ""
    return "LOCKED GLOSSARY\n" + "\n".join(f"- {g.term} => {g.translation}" for g in locked)


def _call(
    deps: Deps, page: PageScript, block_ids: list[str], extra: str, mode: str, tag: str
) -> None:
    blocks = [b for b in page.ordered() if b.id in block_ids and b.translation.strip()]
    if not blocks:
        return
    lines = [
        {
            "id": b.id,
            "source": b.source_text,
            "text": b.translation,
            "budget": b.char_budget,
            "length": len(b.translation),
        }
        for b in blocks
    ]
    script = "\n".join(
        f"{item['id']} [budget {item['budget']} chars, now {item['length']}]\n"
        f"    source: {item['source']}\n    draft: {item['text']}"
        for item in lines
    )
    parts = [p for p in (_glossary_block(deps, page), "PAGE DRAFT\n" + script, extra) if p]
    result = deps.router.chat(
        "proofreader",
        prompts.PROOFREADER_SYSTEM.format(tgt=prompts.lang(page.target_lang)),
        "\n\n".join(parts),
        schema=ProofOut,
        payload={"mode": mode, "lines": lines},
        tag=tag,
    )
    assert isinstance(result.parsed, ProofOut)
    allowed = {b.id for b in blocks}
    for line in result.parsed.lines:
        block = page.block(line.id)
        if block is not None and line.id in allowed and line.text.strip():
            block.translation = line.text.strip()
    deps.ws.save(page)


def proofread_page(deps: Deps, page: PageScript) -> PageScript:
    # punctuation-only lines ("!", "...") have nothing to polish
    ids = [b.id for b in page.blocks if not b.skip and symbol_line(b.source_text) is None]
    _call(deps, page, ids, "", "proofread", page.page_id)
    return page


def shorten_page(deps: Deps, page: PageScript, tickets: list[Ticket]) -> PageScript:
    ids = [t.block_id for t in tickets if t.block_id]
    notes = "\n".join(f"- {t.block_id}: {t.message}" for t in tickets if t.block_id)
    extra = (
        "QC TICKETS\nThese lines do not fit their bubbles or need polish. Shorten or fix "
        "them; keep the meaning.\n" + notes
    )
    _call(deps, page, ids, extra, "shorten", f"{page.page_id}:shorten")
    return page


def run(deps: Deps, page_ids: list[str]) -> None:
    for page_id in page_ids:
        proofread_page(deps, deps.ws.load(page_id))
