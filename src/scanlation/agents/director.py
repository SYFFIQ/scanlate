"""Director (project lead): keeps the series bible and closes the chapter.

At chapter close it stores approved lines in the translation memory, locks terms that
were used consistently, writes the chapter summary and character notes, and snapshots
the database so the next chapter (and every rerun or ablation) starts from the same state.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter

from .. import prompts
from ..deps import Deps
from ..eval.postedit import post_editing
from ..memory import SeriesMemory
from ..mode_hint import hint_from_text
from ..router import RouterError
from ..run_options import effective_options
from ..schema import SEVERITY_RANK, CharacterUpdate, PageScript, SummaryOut, TextBlock
from . import sfx

# D49: an unnamed speaker from Magi v2 ("#1", or "1" once the translator echoes it back)
CLUSTER_LABEL = re.compile(r"#?\d+")
# D49: marks around a name the director copied with its line ("[ルド！]", "「チワ…」")
NAME_EDGES = "[]［］「」『』()（）!！?？…‥。、，,.~～〜 　"

# Source names that stand for "no name" (Test 3 run 6 stored three people as 不明).
PLACEHOLDER_NAMES = {"不明", "なし", "名無し", "?", "？", "-", "—", "unknown", "n/a", "none"}


def store_lines(deps: Deps) -> int:
    # A chapter closed before (a rerun) is stored again from scratch, so lines of pages
    # that are gone, or whose ids moved, do not stay in the translation memory (D6).
    deps.memory.forget_chapter_lines(deps.ws.chapter)
    count = 0
    for page in deps.ws.pages():
        for block in page.ordered():
            if block.source_text and block.translation:
                deps.memory.add_line(
                    page.chapter,
                    page.page_id,
                    block.id,
                    block.source_text,
                    block.translation,
                    block.speaker,
                )
                count += 1
        deps.memory.bump_seen(page.source_text())
    return count


def record_edits(deps: Deps, lines: list[tuple[str, str]]) -> int:
    """Edits made after the chapter closed (D5): the edited lines replace the approved ones
    in series memory and in this chapter's "after" snapshot, which later chapters and
    reruns start from. Before the chapter closes nothing is written: closing stores every
    line. Returns the number of lines written."""
    if not deps.cfg.pipeline.use_memory or not deps.ws.report_path.exists():
        return 0
    targets = [deps.memory]
    snapshot = None
    if deps.ws.snapshot_path.exists():
        snapshot = SeriesMemory(deps.ws.snapshot_path)
        targets.append(snapshot)
    count = 0
    try:
        pages: dict[str, PageScript] = {}
        for page_id, block_id in lines:
            page = pages.get(page_id) or deps.ws.load(page_id)
            pages[page_id] = page
            block = page.block(block_id)
            if block is None or not block.source_text or not block.translation:
                continue
            for memory in targets:
                memory.add_line(
                    page.chapter,
                    page.page_id,
                    block.id,
                    block.source_text,
                    block.translation,
                    block.speaker,
                )
            count += 1
    finally:
        if snapshot is not None:
            snapshot.close()
    return count


def lock_terms(deps: Deps) -> list[str]:
    locked = []
    for entry in deps.memory.lock_candidates(deps.cfg.memory.auto_lock_min_seen):
        deps.memory.lock_term(entry.term, entry.translation, entry.type, entry.note)
        locked.append(f"{entry.term} => {entry.translation}")
    return locked


def estimate_tokens(text: str) -> int:
    """A rough token count for sizing a prompt, on the safe side: a CJK or Hangul
    character is about one token, other text about three characters a token."""
    wide = sum(1 for ch in text if ord(ch) >= 0x2E80)
    return wide + (len(text) - wide) // 3 + 1


def page_rows(page: PageScript) -> list[str]:
    rows = [f"Page {page.index + 1}"]
    for block in page.ordered():
        if block.translation:
            # D49: Magi's unnamed speakers are numbered per page ("#1" is someone else on the
            # next page), so the close, which builds chapter-wide characters, never sees them.
            named = block.speaker and not CLUSTER_LABEL.fullmatch(block.speaker)
            who = f"{block.speaker}: " if named else ""
            rows.append(f"  {who}{block.translation}   [{block.source_text}]")
    return rows


def script_parts(pages: list[PageScript], budget: int) -> list[list[str]]:
    """The chapter script cut into parts of about `budget` tokens at most (D35). Parts end
    between pages; a page bigger than the budget on its own is cut between lines."""
    parts: list[list[str]] = []
    current: list[str] = []
    used = 0

    def flush() -> None:
        nonlocal current, used
        if current:
            parts.append(current)
        current, used = [], 0

    for page in pages:
        rows = page_rows(page)
        cost = estimate_tokens("\n".join(rows))
        if used + cost > budget:
            flush()
        if cost <= budget:
            current.extend(rows)
            used += cost
            continue
        for row in rows:  # one huge page
            row_cost = estimate_tokens(row)
            if used + row_cost > budget:
                flush()
            current.append(row)
            used += row_cost
    flush()
    return parts


def merge_characters(
    found: dict[str, CharacterUpdate], updates: list[CharacterUpdate]
) -> dict[str, CharacterUpdate]:
    """Characters from successive parts of one chapter (D35), one entry per person: matched
    by source name, else by name. A later part has read more, so its name and notes win;
    the speech style is kept from where the character first appears (D40: run 9's last
    part, Rudo thanking Engine, turned "rough, informal" into "polite/neutral")."""
    for update in updates:
        source = "".join(update.source_name.split())
        name = update.name.strip().lower()
        if not source and not name:
            continue
        key = next(
            (k for k, c in found.items() if source and "".join(c.source_name.split()) == source),
            None,
        ) or next((k for k, c in found.items() if name and c.name.strip().lower() == name), None)
        if key is None:
            found[source or name] = update.model_copy()
            continue
        old = found[key]
        found[key] = CharacterUpdate(
            name=update.name or old.name,
            source_name=update.source_name or old.source_name,
            speech_style=old.speech_style or update.speech_style,
            notes=update.notes or old.notes,
        )
    return found


def so_far_section(
    summaries: list[str], threads: list[str], characters: dict[str, CharacterUpdate]
) -> str:
    lines = ["THIS CHAPTER SO FAR (the earlier parts)"]
    lines += [f"Part {n}: {s}" for n, s in enumerate(summaries, 1)] or ["(no summary yet)"]
    if threads:
        lines.append("Open threads:\n" + "\n".join(f"- {t}" for t in threads))
    if characters:
        lines.append(
            "Characters so far:\n"
            + "\n".join(
                f"- {c.name} [{c.source_name}]" + (f": {c.notes}" if c.notes else "")
                for c in characters.values()
            )
        )
    return "\n".join(lines)


def summarise(deps: Deps) -> SummaryOut:
    """The chapter summary, open threads and characters from the director. A long chapter
    goes in parts that fit the model's context (D35), each with the summary so far."""
    pages = deps.ws.pages()
    if not pages or not any(p.blocks for p in pages):
        return SummaryOut()
    first = pages[0]
    src, tgt = prompts.lang(first.source_lang), prompts.lang(first.target_lang)
    context = []
    known = deps.memory.characters()
    if known:
        context.append(
            "KNOWN CHARACTERS\n" + "\n".join(f"- {c.name} [{c.source_name}]" for c in known)
        )
    previous = deps.memory.recent_summaries(2, exclude_chapter=first.chapter)
    if previous:
        context.append("PREVIOUS CHAPTERS\n" + "\n".join(f"- {c}: {s}" for c, s in previous))
    parts = script_parts(pages, deps.cfg.memory.close_part_tokens)
    system = prompts.DIRECTOR_SYSTEM.format(src=src, tgt=tgt)
    if len(parts) > 1:
        system += prompts.DIRECTOR_PART_NOTE
    summaries: list[str] = []  # one per part (D36)
    threads: list[str] = []
    characters: dict[str, CharacterUpdate] = {}
    for number, rows in enumerate(parts, 1):
        sections = list(context)
        title = f"CHAPTER {first.chapter} SCRIPT"
        if len(parts) > 1:
            title += f", PART {number} OF {len(parts)}"
            if number > 1:
                sections.append(so_far_section(summaries, threads, characters))
        sections.append(title + "\n" + "\n".join(rows))
        result = deps.router.chat(
            "director",
            system,
            "\n\n".join(sections),
            schema=SummaryOut,
            payload={
                "mode": "summary",
                "chapter": first.chapter,
                "lines": len(rows),
                "part": number,
                "parts": len(parts),
            },
            tag="chapter_close" if len(parts) == 1 else f"chapter_close:{number}/{len(parts)}",
        )
        assert isinstance(result.parsed, SummaryOut)
        reply = result.parsed
        merge_characters(characters, reply.characters)
        if reply.summary.strip():
            summaries.append(reply.summary.strip())
        # Each reply lists what is unresolved at the end of its part, earlier parts included.
        threads = reply.open_threads
    summary = summaries[0] if len(summaries) == 1 else ""
    if len(parts) > 1:
        # D44: filter non-characters (sound effects, cries, unnamed roles) before joining
        # part summaries so a dropped SFX name like "Shu [シュボ]" is kept out of the summary.
        _, dropped = keep_characters(deps, list(characters.values()))
        summary, threads = join_parts(
            deps, first.chapter, src, tgt, summaries, threads, dropped=dropped
        )
    return SummaryOut(summary=summary, open_threads=threads, characters=list(characters.values()))


def join_parts(
    deps: Deps,
    chapter: str,
    src: str,
    tgt: str,
    summaries: list[str],
    threads: list[str],
    dropped: list[str] | None = None,
) -> tuple[str, list[str]]:
    """D36: the part summaries joined into one for the whole chapter, by one short call.
    If that call fails, the part summaries are kept side by side, so nothing is lost."""
    fallback = " ".join(summaries), threads
    if len(summaries) < 2:
        return fallback
    sections = [
        f"CHAPTER {chapter}, PART {n} OF {len(summaries)}\n{s}" for n, s in enumerate(summaries, 1)
    ]
    if threads:
        sections.append("OPEN THREADS AT THE END\n" + "\n".join(f"- {t}" for t in threads))
    if dropped:
        sections.append(
            "NOT CHARACTERS (sound effects, cries or unnamed roles — do not treat these as "
            "characters in the summary)\n" + "\n".join(f"- {d}" for d in dropped)
        )
    user = "\n\n".join(sections)
    try:
        result = deps.router.chat(
            "director",
            prompts.DIRECTOR_JOIN_SYSTEM.format(src=src, tgt=tgt),
            user,
            schema=SummaryOut,
            payload={"mode": "summary_join", "chapter": chapter, "parts": len(summaries)},
            tag="chapter_close:join",
        )
    except RouterError:
        return fallback
    assert isinstance(result.parsed, SummaryOut)
    joined = result.parsed
    if not joined.summary.strip():
        return fallback
    return joined.summary.strip(), joined.open_threads or threads


def keep_characters(
    deps: Deps, characters: list[CharacterUpdate]
) -> tuple[list[CharacterUpdate], list[str]]:
    """D29: only characters named in this chapter's lines go into the series bible.

    In run 6 the director also listed unnamed people ("Guard Captain", "Townsperson A",
    source name 不明), who then sit in every later prompt. An entry is kept only if its
    source name stands as a word in a typeset line of the chapter (D40: not メー inside
    イメージ) and is not a word of address (D40: ママ, ジジィ, 坊ヤ in run 9). It also needs
    evidence that it is a name: the translator reported it as one, an earlier chapter's
    bible has it, or it is in two or more lines, one of them more than the name on its own
    (D37: the sound シュボ, run 7b; D40: コラクソ猫, "hey, you damn cat", run 9). A known
    character given without a source name is checked against the one already stored.
    Returns (kept, dropped)."""
    lines = [
        "".join(line.split())
        for page in deps.ws.pages()
        for line in page.source_text().splitlines()
        if line.strip()
    ]
    stored = deps.memory.characters()
    known = {c.name.lower(): c.source_name for c in stored}
    vouched = {
        "".join(e.term.split())
        for e in deps.memory.glossary()
        if e.type == "name" and e.status != "deprecated"
    }
    vouched |= {"".join(c.source_name.split()) for c in stored}
    # D49: the source of an English name the translator reported as a name
    named = {
        e.translation.strip().lower(): e.term
        for e in deps.memory.glossary()
        if e.type == "name" and e.status != "deprecated"
    }
    kept: list[CharacterUpdate] = []
    dropped: list[str] = []
    for character in characters:
        source = character.source_name.strip() or known.get(character.name.strip().lower(), "")
        # D49: "[ルド！]" (the director copied the line) is ルド; "#1" (a Magi speaker number)
        # is no source name, so the glossary's name entry for "Rudo" stands in
        source = source.strip(NAME_EDGES)
        compact = "".join(source.split())
        if not compact or not lines_naming(compact, lines):
            source = named.get(character.name.strip().lower(), source)
            compact = "".join(source.split())
        naming = lines_naming(compact, lines) if compact else []
        in_sentence = any(not alone(compact, line) for line in naming)
        evidence = compact in vouched or (len(naming) >= 2 and in_sentence)
        role = is_role_word(compact) or is_description(character.name)
        if naming and evidence and not role:
            kept.append(character.model_copy(update={"source_name": source}))
        else:
            dropped.append(f"{character.name} [{character.source_name}]")
    return kept, dropped


def glossary_spelling(deps: Deps, characters: list[CharacterUpdate]) -> list[CharacterUpdate]:
    """D30: a character is written the way the glossary spells its name, so the bible holds
    one spelling (run 6 stored ルド as "Ludo" while run 4 had "Rudo"; run 7 stored Chiva and
    Leguto). This chapter's characters take the locked spelling, else the proposed one the
    chapter used most. A stored character with the same source name under another spelling
    is renamed to a locked spelling only (a rename merges, and its lines' speakers follow);
    a proposal from one chapter does not overrule an earlier chapter's bible."""
    proposed: dict[str, str] = {}
    locked: dict[str, str] = {}
    entries = sorted(deps.memory.glossary(), key=lambda e: -e.seen_count)
    for entry in entries:
        if entry.type != "name" or entry.status == "deprecated" or not entry.translation:
            continue
        table = locked if entry.status == "locked" else proposed
        table.setdefault("".join(entry.term.split()), entry.translation.strip())
    for stored in deps.memory.characters():
        name = locked.get("".join(stored.source_name.split()))
        if name and name != stored.name:
            deps.memory.edit_character(stored.name, new_name=name)
    spelled = []
    for character in characters:
        compact = "".join(character.source_name.split())
        name = locked.get(compact) or proposed.get(compact)
        if name and name != character.name:
            character = character.model_copy(update={"name": name})
        spelled.append(character)
    return spelled


# Marks a cry or sound may carry around it: "シュボッ!!", "ドン…", "「ルド！」".
_SOUND_EDGES = "!！?？…‥・。、，,.~～〜ーッっ♪♡❤「」『』()（）［］[]-—"

# Words of address, family words and pronouns: they name a role, not a person (D40: run 9
# stored ママ "Mother", ジジィ "Old Man" and 坊ヤ "Boy"; run 6 proposed 貴様 as a name).
ADDRESS_WORDS = frozenset(
    [
        "ママ",
        "パパ",
        "お母さん",
        "お父さん",
        "母さん",
        "父さん",
        "母ちゃん",
        "父ちゃん",
        "おかん",
        "おとん",
        "お袋",
        "親父",
        "オヤジ",
        "ジジィ",
        "ジジイ",
        "じじい",
        "じじぃ",
        "ジジ",
        "ババァ",
        "ババア",
        "ばばあ",
        "ばばぁ",
        "爺さん",
        "婆さん",
        "じいさん",
        "ばあさん",
        "おじいさん",
        "おばあさん",
        "おじいちゃん",
        "おばあちゃん",
        "おじさん",
        "おばさん",
        "おじちゃん",
        "おばちゃん",
        "おっさん",
        "オッサン",
        "坊や",
        "坊ヤ",
        "ボウヤ",
        "坊主",
        "小僧",
        "ガキ",
        "嬢ちゃん",
        "お嬢ちゃん",
        "お嬢さん",
        "兄ちゃん",
        "姉ちゃん",
        "お兄ちゃん",
        "お姉ちゃん",
        "兄さん",
        "姉さん",
        "お兄さん",
        "お姉さん",
        "兄貴",
        "アニキ",
        "姉貴",
        "アネキ",
        "先輩",
        "先生",
        "隊長",
        "店長",
        "社長",
        "旦那",
        "ダンナ",
        "大将",
        "お前",
        "おまえ",
        "オマエ",
        "あんた",
        "アンタ",
        "てめえ",
        "てめぇ",
        "テメェ",
        "テメエ",
        "貴様",
        "キサマ",
        "俺",
        "オレ",
        "おれ",
        "僕",
        "ボク",
        "私",
        "あたし",
        "アタシ",
        "君",
        "きみ",
        "キミ",
        # D42: "this guy", "that guy" and the like (item 16 stored コイツ as "The mysterious
        # man"); a teacher or boss called by role (師匠 was a speaker label there)
        "コイツ",
        "こいつ",
        "アイツ",
        "あいつ",
        "ソイツ",
        "そいつ",
        "コイツら",
        "こいつら",
        "アイツら",
        "あいつら",
        "ソイツら",
        "そいつら",
        "ヤツ",
        "やつ",
        "奴",
        "奴ら",
        "あの人",
        "この人",
        "その人",
        "あの男",
        "この男",
        "その男",
        "あの女",
        "この女",
        "その女",
        "師匠",
        "シショウ",
        "親分",
        "ボス",
        "엄마",
        "아빠",
        "형",
        "오빠",
        "누나",
        "언니",
        "선배",
        "아저씨",
        "아줌마",
        "할아버지",
        "할머니",
    ]
)


def is_role_word(name: str) -> bool:
    """A placeholder (不明) or a word of address (ママ, 坊ヤ): not a character's name."""
    return name.lower() in PLACEHOLDER_NAMES or name.strip(_SOUND_EDGES) in ADDRESS_WORDS


def is_description(name: str) -> bool:
    """D42: an English description in place of a name ("The mysterious man", "A guard")."""
    first = name.strip().split(" ", 1)[0].lower()
    return first in ("the", "a", "an") and " " in name.strip()


def _katakana(ch: str) -> bool:
    return "ァ" <= ch <= "ヺ" or ch == "ー"


_SMALL_KANA = set("ァィゥェォッャュョヮヵヶ")


def lines_naming(name: str, lines: list[str]) -> list[str]:
    """The lines where the name stands as a word (D40). Japanese has no spaces, so this only
    checks katakana names: one inside a longer katakana word does not count (メー in イメージ,
    "image"; ルド in ギルド). A drawn-out call still counts ("ルドーッ", "チワァ")."""
    if not name:
        return []
    if not all(_katakana(ch) or ch == "・" for ch in name):
        return [line for line in lines if name in line]
    found = []
    for line in lines:
        start = line.find(name)
        while start != -1:
            end = start + len(name)
            before = line[start - 1] if start else ""
            after = line[end] if end < len(line) else ""
            joined_before = bool(before) and _katakana(before)
            joined_after = bool(after) and _katakana(after) and after not in _SMALL_KANA
            if not joined_before and not (joined_after and after != "ー"):
                found.append(line)
                break
            start = line.find(name, start + 1)
    return found


def alone(name: str, line: str) -> bool:
    """The line is the name on its own, give or take marks ("ルド！", "「シュボッ」")."""
    return line.strip(_SOUND_EDGES) == name.strip(_SOUND_EDGES)


def named_in(name: str, lines: list[str]) -> bool:
    """D37: the name stands in a line with other words at least once. A name that only ever
    appears as a whole line on its own (シュボ, a lighter's sound, read as "Shubo!") is
    most likely a sound effect or a cry, not a character's name."""
    return any(not alone(name, line) for line in lines_naming(name, lines))


def read_stats(blocks: list[TextBlock]) -> dict:
    """How often each step of the reader chain fell back (CHECKLIST phase 4: "fallback rate
    per step"), from the read log each block carries."""
    triggers: Counter[str] = Counter()
    rereads = by_fallback_detector = 0
    for block in blocks:
        reads = [e for e in block.read_log if not e.startswith("detected by")]
        by_fallback_detector += len(reads) < len(block.read_log)
        if reads:
            _, _, result = reads[0].partition(": ")
            if result and result != "ok":
                triggers.update(result.split(", "))
        rereads += len(reads) > 1
    n = max(1, len(blocks))
    return {
        "ocr_flagged": dict(sorted(triggers.items())),
        "ocr_fallback_reads": rereads,
        "ocr_fallback_rate": round(rereads / n, 3),
        "fallback_detector_blocks": by_fallback_detector,
        "unread_bubbles": sum(1 for b in blocks if not b.source_text.strip()),
        "doubtful_reads": sum(1 for b in blocks if b.source_text.strip() and b.read_flags),
        "speakers_linked": sum(1 for b in blocks if b.speaker),
    }


def chapter_report(
    deps: Deps,
    rounds: int,
    locked: list[str],
    candidates: list[str] | None = None,
    dropped_characters: list[str] | None = None,
) -> dict:
    pages = deps.ws.pages()
    blocks = [b for p in pages for b in p.blocks if not b.skip]
    tickets = [t for p in pages for t in p.tickets]
    final_round = max((t.round for t in tickets), default=0)
    bar = SEVERITY_RANK[deps.cfg.pipeline.fix_severity]
    remaining = [
        t for t in tickets if t.status in ("open", "escalated") and SEVERITY_RANK[t.severity] >= bar
    ]
    notes = [t for t in tickets if t.status == "open" and SEVERITY_RANK[t.severity] < bar]
    calls = []
    if deps.ws.calls_log.exists():
        calls = [
            json.loads(line)
            for line in deps.ws.calls_log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    n_blocks = max(1, len(blocks))
    report = {
        "series": deps.ws.series,
        "chapter": deps.ws.chapter,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pages": len(pages),
        "blocks": len(blocks),
        "qc_rounds": rounds,
        "tickets_by_round": dict(sorted(Counter(t.round for t in tickets).items())),
        "tickets_by_category": dict(Counter(t.category for t in tickets)),
        "tickets_by_source": dict(Counter(t.source for t in tickets)),
        "unresolved_tickets": len(remaining),
        "qc_notes": len(notes),  # minor findings left for a reader, never blocking
        "overflow_rate": sum(1 for b in blocks if b.render and b.render.overflow) / n_blocks,
        "leftover_text_rate": sum(
            1
            for t in tickets
            if t.category == "leftover_text"
            and t.round == final_round
            and t.status in ("open", "escalated")
        )
        / n_blocks,
        "llm_calls": len(calls),
        "llm_seconds": round(sum(c.get("latency_s", 0) for c in calls), 2),
        "prompt_tokens": sum(c.get("prompt_tokens", 0) for c in calls),
        "completion_tokens": sum(c.get("completion_tokens", 0) for c in calls),
        "newly_locked_terms": locked,
        "lock_candidates": candidates or [],
        "characters_dropped": dropped_characters or [],  # D29: not named in the chapter
        "reading": read_stats(blocks),
        # phase 5: the mode the read text suggests (advice only; the run's mode is "mode")
        "mode": deps.cfg.mode,
        "mode_hint": _mode_hint(blocks),
        # the edit log's post-editing measure; refreshed after each later edit
        "post_editing": post_editing(deps.ws),
        "tl_notes": sum(1 for b in blocks if b.tl_note.strip()),  # for the export's TL notes
        "sfx": {"mode": deps.cfg.sfx.mode, **sfx.label_stats(pages)},  # phase 7 subtitles
        # how the LLMs ran (run_options.py), and the context window each model was loaded
        # with when the run asked for a minimum
        "run_options": {
            **effective_options(deps.cfg),
            "context_seen": {
                c["model"]: c["context_length"] for c in calls if "context_length" in c
            },
        },
    }
    deps.ws.report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf-8")
    return report


def _mode_hint(blocks: list[TextBlock]) -> dict[str, str] | None:
    hint = hint_from_text(b.source_text for b in blocks)
    return hint.to_dict() if hint else None


def close_chapter(deps: Deps, rounds: int) -> dict:
    locked: list[str] = []
    candidates: list[str] = []
    dropped: list[str] = []
    if deps.cfg.pipeline.use_memory:
        store_lines(deps)
        if deps.cfg.memory.auto_lock:
            locked = lock_terms(deps)
        else:  # a human locks them: `scanlate glossary --lock TERM=TRANSLATION`
            candidates = [
                f"{e.term} => {e.translation}"
                for e in deps.memory.lock_candidates(deps.cfg.memory.auto_lock_min_seen)
            ]
        summary = summarise(deps)
        if summary.summary:
            deps.memory.add_summary(deps.ws.chapter, summary.summary, summary.open_threads)
        characters, dropped = keep_characters(deps, summary.characters)
        for character in glossary_spelling(deps, characters):
            deps.memory.upsert_character(
                character.name, character.source_name, character.speech_style, character.notes
            )
        deps.memory.snapshot(deps.ws.snapshot_path)
    for page in deps.ws.pages():
        page.status = "done"
        deps.ws.save(page)
    return chapter_report(deps, rounds, locked, candidates, dropped)
