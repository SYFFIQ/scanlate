"""Phase 6, the "Risky lines only" review list: open tickets, OCR flags and minor notes, in
reading order, with next and previous for the keyboard. The logic lives in gui/services.py
for the Gradio Review tab. No GPU."""

from __future__ import annotations

from scanlation.gui import services
from scanlation.gui.services import RISK_NOTE, RISK_READ, RISK_TICKET
from scanlation.schema import BBox, PageScript, TextBlock, Ticket

from .conftest import SERIES


def page(page_id: str, index: int, n: int = 4) -> PageScript:
    return PageScript(
        page_id=page_id,
        series=SERIES,
        chapter="1",
        index=index,
        blocks=[
            TextBlock(
                id=f"b{i:02d}",
                order=i,
                bbox=BBox(x1=0, y1=100 * i, x2=100, y2=100 * i + 80),
                source_text="ルドだ",
                translation="It's Rudo",
            )
            for i in range(1, n + 1)
        ],
    )


def ticket(page_id: str, block_id: str | None, severity: str = "major", status: str = "open"):
    return Ticket(
        id=f"t-{page_id}-{block_id}-{severity}",
        page_id=page_id,
        block_id=block_id,
        category="accuracy",
        severity=severity,  # type: ignore[arg-type]
        message="wrong speaker",
        status=status,  # type: ignore[arg-type]
    )


def chapter() -> list[PageScript]:
    p1, p2 = page("p001", 0), page("p002", 1)
    p1.tickets = [
        ticket("p001", "b03", "minor"),  # a note
        ticket("p001", "b03", "major"),  # and a blocking ticket on the same line
        ticket("p001", "b01", "major", status="resolved"),  # done: not listed
        ticket("p001", "b02", "major", status="addressed"),  # fixed by a round: not listed
    ]
    p1.blocks[3].read_flags = ["no_source_script"]  # b04
    p1.blocks[1].skip = True  # b02 stays in the art
    p1.blocks[1].read_flags = ["ocr_empty"]  # so its flag is not listed
    p1.tickets.append(ticket("p001", "b02", "critical"))  # nor its ticket
    p2.tickets = [ticket("p002", None, "major", status="escalated")]  # the whole page
    p2.blocks[0].read_flags = ["ocr_empty", "needs_human"]
    p2.tickets.append(ticket("p002", "b01", "minor"))
    return [p2, p1]  # any order in, reading order out


def test_the_list_holds_tickets_ocr_flags_and_notes_in_reading_order():
    lines = services.risky_lines(chapter())
    assert [(line.label, line.level) for line in lines] == [
        ("p001/b03", RISK_TICKET),
        ("p001/b04", RISK_READ),
        ("p002", RISK_TICKET),
        ("p002/b01", RISK_READ),
    ]
    assert lines[0].reasons == (
        "major accuracy: wrong speaker",
        "note, minor accuracy: wrong speaker",
    )
    assert lines[1].reasons == ("OCR: no character of the source language",)
    assert lines[2].reasons == ("escalated accuracy: wrong speaker",)
    assert lines[3].reasons == (
        "OCR: nothing was read, a person must type it",
        "note, minor accuracy: wrong speaker",
    )


def test_notes_alone_are_listed_last_in_urgency_and_the_bar_follows_fix_severity():
    p = page("p001", 0)
    p.tickets = [ticket("p001", "b02", "minor")]
    (only,) = services.risky_lines([p])
    assert only.level == RISK_NOTE and only.reasons == ("note, minor accuracy: wrong speaker",)
    (strict,) = services.risky_lines([p], fix_severity="minor")
    assert strict.level == RISK_TICKET  # with fix_severity minor, a minor ticket blocks
    assert services.risky_summary(services.risky_lines(chapter())) == (
        "4 risky line(s): 2 with tickets, 2 with OCR flags"
    )
    assert services.risky_summary([]) == "No risky lines."


def test_next_and_previous_wrap_round_and_start_from_any_line():
    pages = chapter()
    lines = services.risky_lines(pages)
    labels = [line.label for line in lines]
    step = services.step_risky
    assert step(lines, None, 1).label == labels[0]  # type: ignore[union-attr]
    assert step(lines, None, -1).label == labels[-1]  # type: ignore[union-attr]
    here = lines[0].position
    walked = []
    for _ in range(len(lines)):
        line = step(lines, here, 1)
        assert line is not None
        walked.append(line.label)
        here = line.position
    assert walked == labels[1:] + labels[:1]  # all the way round
    assert step(lines, lines[0].position, -1).label == labels[-1]  # type: ignore[union-attr]
    # from a line that is not risky (p001/b01), next is the first risky line after it
    clicked = services.line_position(pages, "p001", "b01")
    assert step(lines, clicked, 1).label == "p001/b03"  # type: ignore[union-attr]
    assert step(lines, clicked, -1).label == "p002/b01"  # type: ignore[union-attr]
    assert step([], None, 1) is None
