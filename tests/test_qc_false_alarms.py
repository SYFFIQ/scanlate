"""D34 (run 8 continued on the 3080): Qwen3.5-9B as QC raised blocking tickets on lines its
own message called right ("...is a direct and accurate rendering. No issue here."): 51 of
76 blocking tickets, every line on some pages. Such a finding is dropped, and a major one
with no suggested fix becomes a minor note. The messages below have the shapes seen in
run 8 and run 7, with made-up lines."""

from __future__ import annotations

import pytest

from scanlation.agents import qc
from scanlation.deps import Deps
from scanlation.textrules import says_fine

from .test_test3_fixes import block, make_page, qc_deps


@pytest.mark.parametrize(
    "message",
    [
        "The translation 'We're family.' is a direct and accurate rendering of the source. "
        "No issue.",
        "The translation 'I'm home.' is grammatically correct and accurate for the source "
        "text. No issue here.",
        "Translation 'Let go!' is correct for source 'はなせ'. No issue.",
        "Source says 'Run!!', translation matches.",
        "Translation 'Who are you?!' matches source exactly; no issue.",
        "The translation is acceptable but could be punchier. However, since it is not "
        "wrong, so this line is fine.",
        "The line is accurate to the source. However, it sits in the left panel, which is "
        "read last. The placement is correct per manga layout rules.",
        "However, looking at the image again, the source and translation agree. This seems "
        "accurate.",
        "The source has a typo but the image shows the right word. Therefore, no issues to report.",
        "'Crunch' could be more precise, but given the context 'Crunch' is fine.",
        "Beep correctly interprets the sound effect.",
    ],
)
def test_messages_that_clear_the_line(message: str):
    assert says_fine(message)


@pytest.mark.parametrize(
    "message",
    [
        "Translation misreads 'い今' as 'That's', but it means 'Right now'.",
        "The translation is accurate but misses the mocking tone.",
        "The line is a direct and accurate rendering. However, it was placed in the wrong "
        "bubble (b06).",
        "The translation is not accurate: the speaker is asking, not telling.",
        "The translation doesn't match the source: it drops the name.",
        "There is no problem with the grammar, but the meaning is reversed.",
        "Too casual for the shocked tone of the source.",
        "It reads quickly. While not technically inaccurate, it hurts the pacing.",
        "The translation is a direct and literal one, but it does not convey the meaning.",
        # run 8: the praise is for the suggested wording, not the line
        "The translation 'Bye, Ken!' is inaccurate. The source says 'see you again'. A "
        "direct translation of 'again' is more accurate and fits the goodbye.",
        "'A bit crude' is an incorrect reading. The right meaning is 'a little vulgar', "
        "which is a more accurate description.",
        "",
    ],
)
def test_messages_that_report_a_problem(message: str):
    assert not says_fine(message)


def test_reviewer_findings_that_clear_the_line_are_dropped(deps: Deps):
    page = make_page(
        [
            block("b01", "ただいま", "I'm home."),
            block("b02", "家族だろ", "We're family."),
            block("b03", "い今", "That's..."),
        ]
    )
    qc_deps(
        deps,
        [
            {
                "block_id": "b01",
                "severity": "critical",
                "message": "'I'm home.' is accurate for the source. No issue here.",
            },
            {
                "block_id": "b02",
                "severity": "major",
                "message": "A direct and accurate rendering; the translation matches source.",
                "suggestion": "We're family!",
            },
            {
                "block_id": "b03",
                "severity": "major",
                "message": "Misreads い今 as 'That's'; it means 'Right now'.",
                "suggestion": "R-right now...",
            },
        ],
    )
    qc.check_llm(deps, page, qc.TicketMaker(page, 0))
    assert [(t.block_id, t.severity) for t in page.tickets] == [("b03", "major")]


def test_a_major_finding_with_no_fix_is_a_note(deps: Deps):
    page = make_page([block("b01", "そんな…", "No way..."), block("b02", "なっ…", "Natsu...")])
    qc_deps(
        deps,
        [
            {"block_id": "b01", "severity": "major", "message": "Too casual for the shock."},
            {"block_id": "b02", "severity": "critical", "message": "Not a name."},
        ],
    )
    qc.check_llm(deps, page, qc.TicketMaker(page, 0))
    got = {t.block_id: t.severity for t in page.tickets}
    assert got == {"b01": "minor", "b02": "critical"}  # a critical error still blocks
    assert [t.block_id for t in page.open_tickets("major")] == ["b02"]
