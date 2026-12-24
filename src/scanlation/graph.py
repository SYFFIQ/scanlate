"""Orchestrator: the chapter workflow as a LangGraph StateGraph.

    raw_prep -> read_pages -> clean -> reread -> sfx -> translate -> proofread -> typeset -> qc
                                                                                    ^        |
                                                                                    +- fix <-+
                                                              (max N rounds, untried only)   |
                                                                                             |
                                                                       human_review <--------+
                                                                             |
                                                                           close

reread is the OCR fallback (reader/fallback.py): after the vision models are released, the
vision LLM reads the bubbles whose first OCR read was flagged. It does nothing when
`vision.ocr_fallback` is none. sfx gives each sound effect left in the art an English
label (agents/sfx.py); it does nothing unless `sfx.mode` is subtitle.

Nodes work on the whole chapter at once (stage batching), so each model is loaded once
per stage instead of once per page. The LangGraph state stays small: page scripts and
images live on disk, and the SQLite checkpointer lets a crashed chapter resume.
"""

from __future__ import annotations

import shutil
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from . import bmt
from .agents import (
    cleaner,
    director,
    page_reader,
    proofreader,
    qc,
    raw_prep,
    sfx,
    translator,
    typesetter,
)
from .config import Config
from .deps import Deps, build_deps
from .edit_log import Change, log_approval, log_changes
from .eval.postedit import refresh_report
from .reader import fallback
from .schema import SEVERITY_RANK
from .workspace import Workspace, slug

Update = dict[str, Any]  # a node returns only the keys it changes

# Called as on_event(kind, node_name) while a run is in progress. kind is "start" (before
# the node does any work, so a UI can show the current stage), "end" (the node finished) or
# "error" (the node raised; the exception follows out of run_chapter). Raising StopRun from
# a "start" event stops the run before that stage; the checkpoint is intact and
# run_chapter(..., continue_after_crash=True) carries on from the same stage.
StageEvent = Callable[[str, str], None]

# Node names in the order a chapter normally visits them (see the diagram above).
STAGES = (
    "raw_prep",
    "read_pages",
    "clean",
    "reread",
    "sfx",
    "translate",
    "proofread",
    "typeset",
    "qc",
    "fix",
    "human_review",
    "close",
)


class StopRun(Exception):
    """Raise from a StageEvent callback to stop a run between two stages."""


class ChapterState(TypedDict):
    series: str
    chapter: str
    input_dir: str
    page_ids: list[str]
    round: int
    blocking_pages: list[str]
    fixable_pages: list[str]  # blocking pages with a ticket no fix round has tried yet
    stage: str
    report: dict[str, Any]


def build_graph(deps: Deps, checkpointer: Any = None):
    settings = deps.cfg.pipeline

    def n_raw_prep(state: ChapterState) -> Update:
        page_ids = raw_prep.run(deps, state["input_dir"])
        deps.release_vision()  # the upscaler, before the detector loads
        return {
            "page_ids": page_ids,
            "round": 0,
            "blocking_pages": [],
            "fixable_pages": [],
            "stage": "raw_prep",
        }

    def n_read(state: ChapterState) -> Update:
        page_reader.run(deps, state["page_ids"])
        return {"stage": "read"}

    def n_clean(state: ChapterState) -> Update:
        cleaner.run(deps, state["page_ids"])
        deps.release_vision()  # free VRAM before the LLM phase
        return {"stage": "clean"}

    def n_reread(state: ChapterState) -> Update:
        fallback.run(deps, state["page_ids"])
        return {"stage": "reread"}

    def n_sfx(state: ChapterState) -> Update:
        sfx.run(deps, state["page_ids"])
        return {"stage": "sfx"}

    def n_translate(state: ChapterState) -> Update:
        if settings.sentence_mt:
            bmt.run(deps, state["page_ids"])  # the B-MT baseline
        else:
            translator.run(deps, state["page_ids"])
        return {"stage": "translate"}

    def n_proofread(state: ChapterState) -> Update:
        if settings.use_proofreader:
            proofreader.run(deps, state["page_ids"])
        return {"stage": "proofread"}

    def n_typeset(state: ChapterState) -> Update:
        typesetter.run(deps, state["page_ids"])
        return {"stage": "typeset"}

    def n_qc(state: ChapterState) -> Update:
        blocking, fixable = qc.run(deps, state["page_ids"], state.get("round", 0))
        deps.release_vision()
        return {"blocking_pages": blocking, "fixable_pages": fixable, "stage": "qc"}

    def route_after_qc(state: ChapterState) -> Literal["fix", "human_review", "close"]:
        if not state.get("blocking_pages"):
            return "human_review" if settings.human_review == "always" else "close"
        # A run checkpointed before fixable_pages existed: every blocking page is fixable.
        fixable = state.get("fixable_pages", state.get("blocking_pages"))
        if fixable and state.get("round", 0) < settings.max_qc_rounds:
            return "fix"
        # Out of rounds, or every blocking ticket was already tried and its line kept:
        # another round would send the same tickets to the same agents.
        return "close" if settings.human_review == "never" else "human_review"

    def n_fix(state: ChapterState) -> Update:
        """Send each untried ticket back to the agent that can fix it.

        D55: Batch vision reclean calls first (after unloading any resident LLM) and release
        vision models before translator/proofreader LLM revisions run."""
        round_no = state.get("round", 0) + 1
        pages = state.get("fixable_pages", state.get("blocking_pages", []))
        work: list[tuple[str, dict[str, list]]] = []
        for page_id in pages:
            page = deps.ws.load(page_id)
            tickets = qc.to_fix(page, settings.fix_severity)
            by_route: dict[str, list] = {"cleaner": [], "translator": [], "proofreader": []}
            for ticket in tickets:
                ticket.tries += 1
                by_route.setdefault(ticket.route, []).append(ticket)
            deps.ws.save(page)
            work.append((page_id, by_route))
        if any(by_route["cleaner"] for _, by_route in work):
            deps.router.unload_all()
            for page_id, by_route in work:
                if by_route["cleaner"]:
                    ids = [t.block_id for t in by_route["cleaner"] if t.block_id]
                    cleaner.reclean(deps, deps.ws.load(page_id), ids, round_no)
            deps.release_vision()
        for page_id, by_route in work:
            page = deps.ws.load(page_id)
            if by_route["translator"]:
                page = translator.revise_page(deps, page, by_route["translator"])
            if by_route["proofreader"]:
                page = proofreader.shorten_page(deps, page, by_route["proofreader"])
        return {"round": round_no, "stage": "fix"}

    def n_human_review(state: ChapterState) -> Update:
        """Pause for a person. Nothing is written before the interrupt, because the node
        runs again from the top when the run is resumed."""
        pages = [deps.ws.load(pid) for pid in state["page_ids"]]
        blocking = [t for p in pages for t in p.open_tickets(settings.fix_severity)]
        bar = SEVERITY_RANK[settings.fix_severity]
        notes = [
            t for p in pages for t in p.open_tickets("minor") if SEVERITY_RANK[t.severity] < bar
        ]
        decision = interrupt(
            {
                "series": state["series"],
                "chapter": state["chapter"],
                "rounds": state.get("round", 0),
                "blocking_pages": state.get("blocking_pages", []),
                "tickets": [t.model_dump() for t in blocking],  # need a decision
                "notes": [t.model_dump() for t in notes],  # minor, recorded only
                "how_to_resume": {"action": "approve | edit", "edits": {"p001": {"b01": "text"}}},
            }
        )
        edits: dict[str, dict[str, str]] = (decision or {}).get("edits") or {}
        changes: list[Change] = []
        for page in pages:
            changed = False
            for block_id, text in edits.get(page.page_id, {}).items():
                block = page.block(block_id)
                if block is not None:
                    changes.append(Change(page.page_id, block_id, block.translation, text))
                    block.translation = text
                    changed = True
            for ticket in page.tickets:
                if ticket.status == "open":
                    ticket.status = "resolved"  # a human saw it and signed off
            deps.ws.save(page)
            if changed:
                typesetter.typeset_page(deps, page)
        # the edit log (edit_log.py): what the reviewer changed, and when the pause ended
        logged = log_changes(deps.ws, changes, "pause")
        log_approval(deps.ws, (decision or {}).get("paused_at"), logged)
        return {"blocking_pages": [], "stage": "human_review"}

    def n_close(state: ChapterState) -> Update:
        for page_id in state["page_ids"]:
            page = deps.ws.load(page_id)
            for ticket in page.open_tickets(settings.fix_severity):
                ticket.status = "escalated"  # released with a known problem
            deps.ws.save(page)
        report = director.close_chapter(deps, state.get("round", 0))
        deps.release_llms()
        return {"report": report, "stage": "done"}

    graph = StateGraph(ChapterState)
    graph.add_node("raw_prep", n_raw_prep)
    graph.add_node("read_pages", n_read)
    graph.add_node("clean", n_clean)
    graph.add_node("reread", n_reread)
    graph.add_node("sfx", n_sfx)
    graph.add_node("translate", n_translate)
    graph.add_node("proofread", n_proofread)
    graph.add_node("typeset", n_typeset)
    graph.add_node("close", n_close)
    graph.add_edge(START, "raw_prep")
    graph.add_edge("raw_prep", "read_pages")
    graph.add_edge("read_pages", "clean")
    graph.add_edge("clean", "reread")
    graph.add_edge("reread", "sfx")
    graph.add_edge("sfx", "translate")
    graph.add_edge("translate", "proofread")
    graph.add_edge("proofread", "typeset")
    if settings.use_qc:
        graph.add_node("qc", n_qc)
        graph.add_node("fix", n_fix)
        graph.add_node("human_review", n_human_review)
        graph.add_edge("typeset", "qc")
        graph.add_conditional_edges("qc", route_after_qc, ["fix", "human_review", "close"])
        graph.add_edge("fix", "typeset")
        graph.add_edge("human_review", "close")
    else:  # "no QC" ablation and the B1 baseline
        graph.add_edge("typeset", "close")
    graph.add_edge("close", END)
    return graph.compile(checkpointer=checkpointer)


# ---- running a chapter -------------------------------------------------------------------


@dataclass
class RunResult:
    thread_id: str
    state: dict[str, Any]
    interrupt: dict[str, Any] | None  # set when the run is waiting for human review
    report: dict[str, Any] | None

    @property
    def waiting(self) -> bool:
        return self.interrupt is not None


def default_thread(series: str, chapter: str) -> str:
    return f"{slug(series)}/{slug(chapter)}"


def _stream(graph: Any, graph_input: Any, config: Any, on_event: StageEvent) -> dict[str, Any]:
    """Same result as graph.invoke, but reports each node as it starts and finishes."""
    interrupts: list[Any] = []
    for mode, chunk in graph.stream(graph_input, config=config, stream_mode=["tasks", "updates"]):
        if mode == "tasks":
            if "result" not in chunk:
                on_event("start", chunk["name"])
            else:
                on_event("error" if chunk.get("error") else "end", chunk["name"])
        elif "__interrupt__" in chunk:
            interrupts.extend(chunk["__interrupt__"])
    result = dict(graph.get_state(config).values)
    if interrupts:
        result["__interrupt__"] = interrupts
    return result


def _invoke(
    deps: Deps, graph_input: Any, thread_id: str, on_event: StageEvent | None = None
) -> RunResult:
    conn = sqlite3.connect(str(deps.ws.checkpoint_db), check_same_thread=False)
    try:
        graph = build_graph(deps, SqliteSaver(conn))
        config: Any = {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}
        if on_event is None:
            result = graph.invoke(graph_input, config=config)
        else:
            result = _stream(graph, graph_input, config, on_event)
    finally:
        conn.close()
    pending = result.get("__interrupt__")
    payload = pending[0].value if pending else None
    state = {k: v for k, v in result.items() if k != "__interrupt__"}
    return RunResult(thread_id, state, payload, state.get("report"))


def run_chapter(
    cfg: Config,
    series: str,
    chapter: str,
    input_dir: str,
    *,
    deps: Deps | None = None,
    thread_id: str | None = None,
    continue_after_crash: bool = False,
    memory_db: str | None = None,
    on_event: StageEvent | None = None,
) -> RunResult:
    """Run a chapter from raws to typeset pages. If the result is `waiting`, call
    `resume_chapter` with the reviewer's decision.

    on_event: optional progress callback, see `StageEvent`.

    memory_db: a snapshot (work/<series>/snapshots/after_<ch>.sqlite) to pin this chapter
    to. The run works on a copy inside the chapter folder, so a rerun or an ablation reads
    exactly what the first run read and the live series memory is left alone."""
    own = deps is None
    if memory_db and deps is None:
        ws = Workspace(cfg.work_dir, series, chapter)
        ws.ensure()
        shutil.copyfile(memory_db, ws.pinned_memory_db)
    deps = deps or build_deps(cfg, series, chapter)
    try:
        graph_input: Any = (
            None
            if continue_after_crash
            else {"series": series, "chapter": chapter, "input_dir": str(input_dir)}
        )
        thread = thread_id or default_thread(series, chapter)
        return _invoke(deps, graph_input, thread, on_event)
    finally:
        if own:
            deps.close()


def next_stage(deps: Deps, thread_id: str | None = None) -> str | None:
    """The node an unfinished run would execute next: "human_review" while it waits for a
    reviewer, another stage name after a crash or a stop, None if nothing is pending."""
    snapshot = _snapshot(deps, thread_id)
    return next(iter(snapshot.next or ()), None) if snapshot else None


def paused_at(deps: Deps, thread_id: str | None = None) -> float | None:
    """When this chapter's run paused for review (the time of its last checkpoint), or
    None if it is not paused."""
    snapshot = _snapshot(deps, thread_id)
    if snapshot is None or "human_review" not in (snapshot.next or ()):
        return None
    try:
        return datetime.fromisoformat(snapshot.created_at or "").timestamp()
    except ValueError:
        return None


def _snapshot(deps: Deps, thread_id: str | None) -> Any:
    if not deps.ws.checkpoint_db.exists():
        return None
    conn = sqlite3.connect(str(deps.ws.checkpoint_db), check_same_thread=False)
    try:
        graph = build_graph(deps, SqliteSaver(conn))
        thread = thread_id or default_thread(deps.ws.series, deps.ws.chapter)
        return graph.get_state({"configurable": {"thread_id": thread}})
    finally:
        conn.close()


def pending_review(deps: Deps, thread_id: str | None = None) -> bool:
    """True if this chapter's run is paused at the human-review step."""
    return next_stage(deps, thread_id) == "human_review"


def apply_edits(deps: Deps, edits: dict[str, dict[str, str]]) -> list[str]:
    """Apply a reviewer's text edits outside a run and re-typeset the touched pages. On a
    chapter that has closed, the edited lines also replace the old ones in series memory
    (D5), so the next chapter is translated against what was released."""
    touched: list[str] = []
    lines: list[tuple[str, str]] = []
    changes: list[Change] = []
    for page_id, block_edits in edits.items():
        page = deps.ws.load(page_id)
        changed = False
        for block_id, text in block_edits.items():
            block = page.block(block_id)
            if block is not None and block.translation != text:
                changes.append(Change(page_id, block_id, block.translation, text))
                block.translation = text
                changed = True
                lines.append((page_id, block_id))
        if changed:
            typesetter.typeset_page(deps, page)
            touched.append(page_id)
    if log_changes(deps.ws, changes, "after"):  # edit_log.py
        refresh_report(deps.ws)  # the chapter report's post-editing measure
    if lines:
        director.record_edits(deps, lines)
    return touched


def resume_chapter(
    cfg: Config,
    series: str,
    chapter: str,
    decision: dict[str, Any] | None = None,
    *,
    deps: Deps | None = None,
    thread_id: str | None = None,
    on_event: StageEvent | None = None,
) -> RunResult:
    """Answer the human-review interrupt. decision: {"action": "approve"} or
    {"action": "edit", "edits": {page_id: {block_id: new_text}}}."""
    own = deps is None
    deps = deps or build_deps(cfg, series, chapter)
    try:
        thread = thread_id or default_thread(series, chapter)
        # the edit log records how long the chapter waited for its reviewer
        answer = {**(decision or {"action": "approve"}), "paused_at": paused_at(deps, thread)}
        command = Command(resume=answer)
        return _invoke(deps, command, thread, on_event)
    finally:
        if own:
            deps.close()
