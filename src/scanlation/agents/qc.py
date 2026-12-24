"""QC: the checker that sends work back.

Five checks that do not depend on an LLM's opinion, plus one that does:
1. leftover text  - re-run the detector on the cleaned page
2. overflow       - the typesetter's own fit report
3. source text    - a bubble no OCR could read (D3), or a doubtful read: for a person
4. glossary       - every locked term on the page must appear in its locked form, and every
                    proposed term in the one wording the chapter settled on (D22)
5. text sanity    - missing translation, or source-script characters left in it
6. SFX labels     - with `sfx.mode: subtitle`: each label exists, is English, found room
7. LLM review     - MQM-style, on a different model family from the translator

Each finding becomes a ticket routed to the agent that can fix it.

The LLM review must converge (Test 3, D17): it only sees lines that get typeset, a
complaint about a line that has not changed since it was raised is not raised again, and
once a line has been revised for an LLM ticket (`pipeline.qc_line_revisions`), later LLM
findings on it are kept as minor notes unless they are critical. A finding whose message
clears the line ("No issue here") is dropped, and a major one with no suggested fix is a
minor note (D34).
"""

from __future__ import annotations

from collections import Counter, defaultdict

from PIL import Image
from pydantic import ValidationError

from .. import prompts
from ..deps import Deps
from ..memory import GlossaryEntry, uses_term
from ..router import ReplyError, salvage_items
from ..schema import (
    SEVERITY_RANK,
    PageScript,
    QCIssue,
    QCOut,
    Route,
    Severity,
    TextBlock,
    Ticket,
    TicketCategory,
)
from ..textrules import (
    has_source_script,
    has_words,
    left_in_source_language,
    plausible_term,
    same_text,
    says_fine,
    symbol_line,
    word_chars,
)
from . import sfx, translator

ROUTES: dict[str, Route] = {
    "source_text": "human",  # nobody but a person can read a bubble every OCR missed
    "accuracy": "translator",
    "omission": "translator",
    "terminology": "translator",
    "style": "translator",
    "untranslated": "translator",
    "fluency": "proofreader",
    "overflow": "proofreader",
    "leftover_text": "cleaner",
    "qc_unchecked": "human",
    "sfx_label": "human",  # minor notes: no fix round letters SFX
    "layout_drift": "human",  # general image mode: block drifted or collided
}


class TicketMaker:
    def __init__(self, page: PageScript, round_no: int):
        self.page = page
        self.round_no = round_no
        self.count = sum(1 for t in page.tickets if t.round == round_no)

    def add(
        self,
        category: TicketCategory,
        message: str,
        *,
        block_id: str | None,
        severity: str = "major",
        source: str = "llm",
        suggestion: str | None = None,
    ) -> Ticket:
        self.count += 1
        block = self.page.block(block_id) if block_id else None
        ticket = Ticket(
            id=f"{self.page.page_id}-r{self.round_no}-{self.count:02d}",
            page_id=self.page.page_id,
            block_id=block_id,
            category=category,
            severity=severity,  # type: ignore[arg-type]
            message=message,
            suggestion=suggestion,
            route=ROUTES[category],
            source=source,  # type: ignore[arg-type]
            round=self.round_no,
            text=block.translation if block is not None else "",
        )
        self.page.tickets.append(ticket)
        return ticket


def check_leftover(deps: Deps, page: PageScript, make: TicketMaker) -> None:
    clean_rel = page.images.get("clean")
    if not clean_rel:
        return
    clean = Image.open(deps.ws.root / clean_rel).convert("RGB")
    found = [d for d in deps.detector.detect(clean) if d.label != "bubble"]
    for block in page.blocks:
        if block.skip:
            continue
        for det in found:
            cx, cy = det.bbox.center
            if block.bbox.pad(4).contains_point(cx, cy) or block.bbox.iou(det.bbox) > 0.1:
                make.add(
                    "leftover_text",
                    "Source text is still visible after cleaning.",
                    block_id=block.id,
                    source="leftover_check",
                )
                break


def check_overflow(page: PageScript, make: TicketMaker) -> None:
    for block in page.blocks:
        render = block.render
        if render is None:
            continue
        if render.overflow:
            make.add(
                "overflow",
                f"Text does not fit the bubble even at the smallest size "
                f"({len(block.translation)} chars; about {block.char_budget} fit).",
                block_id=block.id,
                source="overflow_check",
                suggestion=f"Shorten to about {block.char_budget} characters.",
            )
        elif render.at_min_size and len(block.translation) > block.char_budget:
            make.add(
                "overflow",
                "Text only fits at the smallest font size.",
                block_id=block.id,
                severity="minor",
                source="overflow_check",
            )


def agreed_terms(deps: Deps, text: str, source_lang: str) -> list[GlossaryEntry]:
    """Locked entries, and proposed ones that look like real terms, found in the text."""
    return [
        e
        for e in deps.memory.terms_in(text)
        if e.status == "locked"
        or (e.status == "proposed" and plausible_term(e.term, e.translation, source_lang, e.type))
    ]


def settle_terms(deps: Deps, page_ids: list[str]) -> list[str]:
    """One wording per term in a chapter (D22). With an empty memory, the fresh Test 3 rerun
    proposed ゴミ場荒らし as "trashing the dump" (p009), "dump trasher" (p014, p017) and "dump
    trashing" (p019), and the term guard then protected each page's own wording. A term with
    several proposed wordings keeps the one most typeset lines of the chapter use (the first
    proposed on a tie, a locked one always); the others are deprecated. Runs before every
    QC round, so the glossary check below can hold every line to that wording. Returns
    "term => wording" for each term it settled."""
    if not deps.cfg.pipeline.use_memory or not page_ids:
        return []
    pages = [deps.ws.load(page_id) for page_id in page_ids]
    lang = pages[0].source_lang
    lines = [
        (b.source_text, b.translation)
        for page in pages
        for b in page.blocks
        if not b.skip and b.translation.strip()
    ]
    by_term: dict[str, list[GlossaryEntry]] = defaultdict(list)
    for entry in deps.memory.glossary():
        if entry.status == "locked" or (
            entry.status == "proposed"
            and plausible_term(entry.term, entry.translation, lang, entry.type)
        ):
            by_term[entry.term].append(entry)
    settled: list[str] = []
    for term, entries in by_term.items():
        if len(entries) < 2:
            continue
        locked = [e for e in entries if e.status == "locked"]
        uses = {
            e.id: sum(1 for src, tl in lines if term in src and uses_term(tl, e.translation))
            for e in entries
        }
        if locked:
            winner = locked[0]
        elif any(uses.values()):
            winner = max(entries, key=lambda e: (uses[e.id], -e.id))
        else:
            continue  # not in this chapter: no evidence to choose by
        deps.memory.settle_term(term, winner.id)
        settled.append(f"{term} => {winner.translation}")
    return settled


def check_glossary(deps: Deps, page: PageScript, make: TicketMaker) -> None:
    """Each locked term, and each proposed term the chapter settled on, in its one wording.
    Longer terms are checked first and hide the shorter terms inside them, so a line with
    ゴミ場荒らし is held to that term's wording, not to the wording of ゴミ."""
    if not deps.cfg.pipeline.use_memory:
        return
    for block in page.blocks:
        if block.skip or not block.translation:
            continue
        entries = agreed_terms(deps, block.source_text, page.source_lang)
        wordings = Counter(e.term for e in entries)
        text = block.source_text
        for entry in sorted(entries, key=lambda e: -len(e.term)):
            present = entry.term in text
            if present:
                text = text.replace(entry.term, "□" * len(entry.term))
            elif entry.status != "locked":
                continue  # inside a longer term already checked, or matched by an alias
            if wordings[entry.term] > 1 or uses_term(block.translation, entry.translation):
                continue  # not settled yet (no evidence), or used
            if entry.status == "locked":
                message = f"Locked term '{entry.term}' must be translated as '{entry.translation}'."
            else:
                message = (
                    f"Term '{entry.term}' is translated as '{entry.translation}' elsewhere in "
                    "this chapter; use the same wording."
                )
            make.add(
                "terminology",
                message,
                block_id=block.id,
                source="glossary_check",
                suggestion=f"Use '{entry.translation}'.",
            )


def check_source(page: PageScript, make: TicketMaker) -> None:
    """The page reader's doubts about its own reads (D3 and the OCR checks)."""
    for block in page.blocks:
        if block.skip:
            continue
        if not block.source_text.strip():
            if block.translation.strip():
                continue  # a person already typed this line in review
            make.add(
                "source_text",
                "The OCR could not read this bubble, so it was not translated. Type the "
                "translation in review.",
                block_id=block.id,
                severity="critical",
                source="text_check",
            )
        elif block.read_flags:
            # Flagged by the OCR checks and not cleared by a second engine. A doubt from one
            # engine is a note; two engines that disagree need a person.
            engines = sum(1 for entry in block.read_log if not entry.startswith("detected by"))
            make.add(
                "source_text",
                f"The OCR read may be wrong ({', '.join(block.read_flags)}): check the source "
                f"text '{block.source_text}' against the bubble.",
                block_id=block.id,
                severity="major" if engines > 1 else "minor",
                source="text_check",
            )


def check_text(page: PageScript, make: TicketMaker) -> None:
    for block in page.blocks:
        if block.skip or not block.source_text.strip():
            continue  # a bubble with no read has its own ticket (check_source)
        if not block.translation.strip():
            make.add(
                "untranslated",
                "No translation for this line.",
                block_id=block.id,
                severity="critical",
                source="text_check",
            )
        elif has_source_script(block.translation, page.source_lang):
            make.add(
                "untranslated",
                "The translation still contains source-language characters.",
                block_id=block.id,
                source="text_check",
            )
        elif left_in_source_language(
            block.source_text, block.translation, page.source_lang, page.target_lang
        ):
            # Comic mode: both languages use Latin script, so the check above finds nothing
            make.add(
                "untranslated",
                "The translation still reads as the source language.",
                block_id=block.id,
                source="text_check",
            )
        elif has_words(block.source_text) and not has_words(block.translation):
            # D18: "まさか…" came back as "!?" because the translator swapped two bubbles.
            make.add(
                "omission",
                "The translation has no words but the source line does; it may belong to "
                "another bubble.",
                block_id=block.id,
                severity="major" if word_chars(block.source_text) >= 3 else "minor",
                source="text_check",
            )


def review_lines(page: PageScript) -> list[TextBlock]:
    """Lines the LLM reviewer reads: typeset, translated, and not punctuation only."""
    return [
        b
        for b in page.ordered()
        if not b.skip and b.translation.strip() and symbol_line(b.source_text) is None
    ]


def llm_revisions(page: PageScript, block_id: str) -> list[Ticket]:
    """LLM tickets on this line that were fixed (the line changed after them)."""
    return [
        t
        for t in page.tickets
        if t.block_id == block_id and t.source == "llm" and t.status == "addressed"
    ]


def page_terms(deps: Deps, page: PageScript) -> list[GlossaryEntry]:
    """Locked and proposed glossary entries on the page (proposed ones only if they look
    like real terms). The reviewer is told these are agreed, so it does not ask a fix round
    to rename one on some pages only (D22)."""
    if not deps.cfg.pipeline.use_memory:
        return []
    return agreed_terms(deps, page.source_text(), page.source_lang)


def salvage_issues(replies: list[str]) -> list[QCIssue]:
    """The complete, valid issues of the best cut-off reply (D33)."""
    best: list[QCIssue] = []
    for reply in replies:
        kept = []
        for item in salvage_items(reply, "issues"):
            try:
                kept.append(QCIssue.model_validate(item))
            except ValidationError:
                continue
        if len(kept) > len(best):
            best = kept
    return best


def check_llm(deps: Deps, page: PageScript, make: TicketMaker) -> None:
    blocks = review_lines(page)
    if not blocks:
        return
    src, tgt = prompts.lang(page.source_lang), prompts.lang(page.target_lang)
    lines = []
    rows = []
    for b in blocks:
        item = {"id": b.id, "source": b.source_text, "translation": b.translation}
        row = f"{b.id}\n    source: {b.source_text}\n    translation: {b.translation}"
        fixed = llm_revisions(page, b.id)
        if fixed:
            item["revised_for"] = fixed[-1].message
            row += f"\n    (revised after QC: {fixed[-1].message})"
        lines.append(item)
        rows.append(row)
    parts = []
    terms = page_terms(deps, page)
    locked = [(g.term, g.translation) for g in terms if g.status == "locked"]
    if terms:
        parts.append(
            "GLOSSARY (agreed for this series; do not ask to change these)\n"
            + "\n".join(f"- {g.term} => {g.translation}" for g in terms)
        )
    parts.append("PAGE SCRIPT (reading order)\n" + "\n".join(rows))
    pipeline = deps.cfg.pipeline
    images: list = translator.page_image(deps, page)  # numbered (D10) or raw, or none
    system = (
        prompts.QC_SYSTEM.format(src=src, tgt=tgt)
        + prompts.language_notes(page.source_lang, page.target_lang)
        + translator.image_note(deps)
    )
    typeset = page.images.get("typeset")
    if images and pipeline.qc_typeset_image and typeset:
        images.append(deps.ws.root / typeset)  # what a reader will see (D11)
        system += prompts.TYPESET_IMAGE_NOTE.format(tgt=tgt)
    try:
        result = deps.router.chat(
            "qc",
            system,
            "\n\n".join(parts),
            images=images,
            schema=QCOut,
            payload={"mode": "qc", "lines": lines, "locked": locked, "round": make.round_no},
            tag=f"{page.page_id}:qc{make.round_no}",
        )
        assert isinstance(result.parsed, QCOut)
        found = result.parsed.issues
    except ReplyError as exc:
        # D33: one page's unusable reply must not stop the chapter. Keep the issues that
        # were complete before the cut and tell the reviewer the rest went unchecked.
        found = salvage_issues(exc.replies)
        make.add(
            "qc_unchecked",
            "The LLM reviewer's reply on this page was cut off or not valid JSON"
            + (
                f"; {len(found)} complete issue(s) kept, later lines may be unchecked."
                if found
                else "; the page was not reviewed by the LLM. The rule checks ran."
            ),
            block_id=None,
            severity="minor",
            source="llm",
        )
    valid = {b.id: b for b in blocks}
    max_revisions = deps.cfg.pipeline.qc_line_revisions
    flagged: set[str] = set()
    issues = sorted(found, key=lambda i: -SEVERITY_RANK[i.severity])
    for issue in issues:
        block = valid.get(issue.block_id or "")
        if block is None or not issue.message.strip():
            continue  # ignore findings that do not point at a line under review
        if block.id in flagged:
            continue  # one LLM ticket per line per round: the most severe
        if issue.suggestion and same_text(issue.suggestion, block.translation):
            continue  # the "fix" is the line as it stands
        if says_fine(issue.message):
            continue  # D34: "...is a direct and accurate rendering. No issue here."
        if any(
            t.block_id == block.id and t.source == "llm" and t.status == "open"
            for t in page.tickets
        ):
            continue  # raised before and the line has not changed since: not news
        severity = issue.severity
        if severity != "critical" and len(llm_revisions(page, block.id)) >= max_revisions:
            severity = "minor"  # already revised for QC: a note for the reviewer, not a fix
        if severity == "major" and not (issue.suggestion or "").strip():
            severity = "minor"  # D34: a reviewer with no fix to offer leaves a note, not a block
        flagged.add(block.id)
        make.add(
            issue.category,
            issue.message.strip(),
            block_id=block.id,
            severity=severity,
            source="llm",
            suggestion=issue.suggestion,
        )


def check_sfx(deps: Deps, page: PageScript, make: TicketMaker) -> None:
    """SFX subtitles (phase 7): minor notes for a person, never a fix round."""
    if deps.cfg.sfx.mode != "subtitle":
        return
    for block_id, message in sfx.problems(page):
        make.add("sfx_label", message, block_id=block_id, severity="minor", source="sfx_check")


def check_layout_drift(deps: Deps, page: PageScript, make: TicketMaker) -> None:
    """General image mode: flag rendered blocks that drifted far from their source box or
    collide with another rendered block."""
    if not (deps.cfg.typeset.match_style or page.mode == "general"):
        return
    rendered = [b for b in page.ordered() if not b.skip and b.render is not None]
    for block in rendered:
        assert block.render is not None
        rbox = block.render.box
        if block.bbox.area > 0 and block.bbox.iou(rbox) < 0.35:
            make.add(
                "layout_drift",
                f"Rendered text drifted from its source box (IoU {block.bbox.iou(rbox):.2f}).",
                block_id=block.id,
                severity="major",
                source="layout_check",
            )
    for i, a in enumerate(rendered):
        assert a.render is not None
        for b in rendered[i + 1 :]:
            assert b.render is not None
            if a.render.box.iou(b.render.box) > 0.05:
                make.add(
                    "layout_drift",
                    f"Rendered box overlaps block {a.id}.",
                    block_id=b.id,
                    severity="major",
                    source="layout_check",
                )


def settle_tickets(page: PageScript) -> None:
    """Close last round's tickets before this round's checks.

    Checks that do not use an LLM run again in full, so their tickets are closed and raised
    again if the problem is still there. An LLM ticket closes only when its line changed; on
    an unchanged line it stays open (still blocking if it was major) and the reviewer's
    repeat of it is not counted as new."""
    for ticket in page.tickets:
        if ticket.status != "open":
            continue
        if ticket.source != "llm":
            ticket.status = "addressed"
            continue
        block = page.block(ticket.block_id) if ticket.block_id else None
        if block is None or block.translation != ticket.text:
            ticket.status = "addressed"


def qc_page_rules(deps: Deps, page: PageScript, round_no: int) -> PageScript:
    """Deterministic QC checks (including vision leftover-text detection) without LLM calls."""
    settle_tickets(page)
    make = TicketMaker(page, round_no)
    check_leftover(deps, page, make)
    check_overflow(page, make)
    check_source(page, make)
    check_text(page, make)
    check_glossary(deps, page, make)
    check_sfx(deps, page, make)
    check_layout_drift(deps, page, make)
    page.status = "qc"
    deps.ws.save(page)
    return page


def qc_page(deps: Deps, page: PageScript, round_no: int) -> PageScript:
    """Settle last round's tickets and raise this round's. Returns the updated page."""
    qc_page_rules(deps, page, round_no)
    if deps.cfg.pipeline.use_llm_qc:
        make = TicketMaker(page, round_no)
        check_llm(deps, page, make)
        deps.ws.save(page)
    return page


def to_fix(page: PageScript, severity: Severity) -> list[Ticket]:
    """Open tickets at or above `severity` that no fix round has tried yet. Tickets routed
    to a person are never sent to a fix round: they wait for human review."""
    return [t for t in page.open_tickets(severity) if t.tries == 0 and t.route != "human"]


def run(deps: Deps, page_ids: list[str], round_no: int) -> tuple[list[str], list[str]]:
    """QC every page. Returns (pages with tickets that block release, the pages a fix round
    can still work on). A blocking ticket that a fix round already tried, and that left its
    line unchanged, is not sent again: it waits for a person.

    D55: Vision leftover-text checks run across all pages first (after unloading any resident
    LLM), then `deps.release_vision()` frees the detector before LLM QC loads, so vision and
    LLM models never share the 10 GB VRAM budget."""
    blocking: list[str] = []
    fixable: list[str] = []
    severity = deps.cfg.pipeline.fix_severity
    settle_terms(deps, page_ids)  # one wording per term before the glossary check (D22)
    # 1. Free any resident LLM before loading the detector for leftover-text checks (D55).
    deps.router.unload_all()
    pages = [qc_page_rules(deps, deps.ws.load(page_id), round_no) for page_id in page_ids]
    # 2. Release vision models before LLM QC loads (D55).
    deps.release_vision()
    # 3. LLM review on a clean GPU.
    for page in pages:
        if deps.cfg.pipeline.use_llm_qc:
            make = TicketMaker(page, round_no)
            check_llm(deps, page, make)
            deps.ws.save(page)
        if page.open_tickets(severity):
            blocking.append(page.page_id)
        if to_fix(page, severity):
            fixable.append(page.page_id)
    return blocking, fixable
