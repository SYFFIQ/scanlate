"""Series memory: one SQLite database per series, outside the model.

Each page prompt gets only the slice it needs, so cross-chapter consistency does not
depend on the model's context window. The "no memory" ablation is an empty database
(or `pipeline.use_memory: false`).
"""

from __future__ import annotations

import csv
import json
import re
import sqlite3
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .textrules import plausible_term

SCHEMA = """
CREATE TABLE IF NOT EXISTS series (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    name TEXT NOT NULL,
    source_lang TEXT NOT NULL,
    target_lang TEXT NOT NULL,
    style_guide TEXT NOT NULL DEFAULT '{}',
    mode TEXT,
    settings TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS glossary (
    id INTEGER PRIMARY KEY,
    term TEXT NOT NULL,
    translation TEXT NOT NULL,
    type TEXT NOT NULL DEFAULT 'term',
    note TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'proposed'
        CHECK (status IN ('proposed', 'locked', 'deprecated')),
    seen_count INTEGER NOT NULL DEFAULT 0,
    first_chapter TEXT,
    replaced_by INTEGER REFERENCES glossary(id),
    UNIQUE (term, translation)
);
CREATE TABLE IF NOT EXISTS glossary_alias (
    alias TEXT NOT NULL,
    glossary_id INTEGER NOT NULL REFERENCES glossary(id),
    PRIMARY KEY (alias, glossary_id)
);
CREATE TABLE IF NOT EXISTS character (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    source_name TEXT NOT NULL DEFAULT '',
    speech_style TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS address_term (
    speaker TEXT NOT NULL,
    addressee TEXT NOT NULL,
    source_term TEXT NOT NULL,
    translation TEXT NOT NULL,
    PRIMARY KEY (speaker, addressee)
);
CREATE TABLE IF NOT EXISTS tm_line (
    id INTEGER PRIMARY KEY,
    chapter TEXT NOT NULL,
    page_id TEXT NOT NULL,
    block_id TEXT NOT NULL,
    source TEXT NOT NULL,
    target TEXT NOT NULL,
    speaker TEXT,
    embedding BLOB,
    UNIQUE (chapter, page_id, block_id)
);
CREATE TABLE IF NOT EXISTS chapter_summary (
    chapter TEXT PRIMARY KEY,
    summary TEXT NOT NULL,
    open_threads TEXT NOT NULL DEFAULT '[]'
);
"""

EMBED_DIM = 512


class SeriesModeError(ValueError):
    """A run in another mode than the one the series is bound to."""


def embed(text: str) -> np.ndarray:
    """Character 1-3 gram hashing vector, L2-normalised.

    Free, deterministic and model-free. It finds past lines that share wording with the
    current line (the job of the translation memory). Swap in a neural embedder by
    replacing this function if you want semantic matches.
    """
    vec = np.zeros(EMBED_DIM, dtype=np.float32)
    compact = "".join(text.split())
    for n in (1, 2, 3):
        for i in range(len(compact) - n + 1):
            vec[zlib.crc32(compact[i : i + n].encode("utf-8")) % EMBED_DIM] += n
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm else vec


def uses_term(text: str, translation: str) -> bool:
    """True if the text contains the translation as a whole word or phrase, ignoring case.
    'Yukie' does not count as using 'Yuki'; "Yuki's" and a plural ("dump trashers") do."""
    pattern = r"(?<!\w)" + re.escape(translation.strip()) + r"(?:s|es|'s|’s)?(?!\w)"
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


GLOSSARY_COLUMNS = ("term", "translation", "type", "note", "status")


def bible_databases(memory_db: str | Path) -> list[Path]:
    """Where a hand correction to the series bible belongs: the live memory and every
    "after chapter N" snapshot, which later chapters and pinned reruns start from. The
    `before_*` copies an ablation was pinned to are left as they were."""
    memory_db = Path(memory_db)
    snapshots = sorted((memory_db.parent / "snapshots").glob("after_*.sqlite"))
    return [p for p in (memory_db, *snapshots) if p.exists()]


def estimate_tokens(text: str) -> int:
    """Rough token count for budgeting: CJK is about 1 token per character, Latin about 4."""
    cjk = sum(1 for ch in text if ord(ch) > 0x2E7F)
    return cjk + (len(text) - cjk) // 4 + 1


@dataclass
class GlossaryEntry:
    id: int
    term: str
    translation: str
    type: str
    note: str
    status: str
    seen_count: int


@dataclass
class Character:
    name: str
    source_name: str
    speech_style: str
    notes: str


@dataclass
class PastLine:
    source: str
    target: str
    chapter: str
    score: float


@dataclass
class MemorySlice:
    """What one page's prompt gets from the series memory."""

    style_guide: dict = field(default_factory=dict)
    locked: list[GlossaryEntry] = field(default_factory=list)
    proposed: list[GlossaryEntry] = field(default_factory=list)
    characters: list[Character] = field(default_factory=list)
    address_terms: list[tuple[str, str, str, str]] = field(default_factory=list)
    similar: list[PastLine] = field(default_factory=list)
    summaries: list[tuple[str, str]] = field(default_factory=list)
    previous_page: list[tuple[str, str]] = field(default_factory=list)

    def is_empty(self) -> bool:
        return not (
            self.style_guide
            or self.locked
            or self.proposed
            or self.characters
            or self.similar
            or self.summaries
            or self.previous_page
        )

    def render(self, budget_tokens: int = 2500) -> str:
        """Build the prompt block. Over budget: drop similar past lines first, then shorten
        summaries. Locked glossary and character entries are never dropped."""
        similar = list(self.similar)
        summaries = list(self.summaries)
        text = self._render(similar, summaries)
        while estimate_tokens(text) > budget_tokens and similar:
            similar.pop()
            text = self._render(similar, summaries)
        limit = 600
        while estimate_tokens(text) > budget_tokens and summaries and limit >= 80:
            limit //= 2
            summaries = [(c, s[:limit] + ("..." if len(s) > limit else "")) for c, s in summaries]
            text = self._render(similar, summaries)
        while estimate_tokens(text) > budget_tokens and summaries:
            summaries.pop(0)
            text = self._render(similar, summaries)
        return text

    def _render(self, similar: list[PastLine], summaries: list[tuple[str, str]]) -> str:
        parts: list[str] = []
        if self.style_guide:
            parts.append("STYLE GUIDE\n" + json.dumps(self.style_guide, ensure_ascii=False))
        if self.locked:
            rows = [
                f"- {g.term} => {g.translation}" + (f"  ({g.note})" if g.note else "")
                for g in self.locked
            ]
            parts.append(
                "LOCKED GLOSSARY (rules: use these translations exactly)\n" + "\n".join(rows)
            )
        if self.proposed:
            rows = [f"- {g.term} => {g.translation}" for g in self.proposed]
            parts.append("PROPOSED TERMS (prefer these unless clearly wrong)\n" + "\n".join(rows))
        if self.characters:
            rows = []
            for c in self.characters:
                src = f" [{c.source_name}]" if c.source_name else ""
                detail = "; ".join(x for x in (c.speech_style, c.notes) if x)
                rows.append(f"- {c.name}{src}: {detail}")
            parts.append("CHARACTERS\n" + "\n".join(rows))
        if self.address_terms:
            rows = [f"- {a} calls {b}: {src} => {tgt}" for a, b, src, tgt in self.address_terms]
            parts.append("FORMS OF ADDRESS\n" + "\n".join(rows))
        if summaries:
            rows = [f"- Chapter {c}: {s}" for c, s in summaries]
            parts.append("STORY SO FAR\n" + "\n".join(rows))
        if self.previous_page:
            rows = [f"- {s} => {t}" for s, t in self.previous_page]
            parts.append("PREVIOUS PAGE\n" + "\n".join(rows))
        if similar:
            rows = [f"- {p.source} => {p.target}" for p in similar]
            parts.append("SIMILAR APPROVED LINES (for consistent wording)\n" + "\n".join(rows))
        return "\n\n".join(parts)


class SeriesMemory:
    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self._migrate()
        self.db.commit()

    def _migrate(self) -> None:
        """Databases made before the mode layer have no mode or settings column."""
        columns = {row["name"] for row in self.db.execute("PRAGMA table_info(series)")}
        if "mode" not in columns:
            self.db.execute("ALTER TABLE series ADD COLUMN mode TEXT")
        if "settings" not in columns:
            self.db.execute("ALTER TABLE series ADD COLUMN settings TEXT NOT NULL DEFAULT '{}'")

    def close(self) -> None:
        self.db.close()

    # ---- series ------------------------------------------------------------------------
    def ensure_series(
        self, name: str, source_lang: str, target_lang: str, mode: str | None = None
    ) -> None:
        """Create the series row once. With a mode: bind the series to it on its first run
        (or the first run since the mode layer), and refuse a run in another mode."""
        self.db.execute(
            "INSERT OR IGNORE INTO series (id, name, source_lang, target_lang) VALUES (1, ?, ?, ?)",
            (name, source_lang, target_lang),
        )
        if mode:
            bound = self.series_mode()
            if bound is None:
                self.db.execute("UPDATE series SET mode = ? WHERE id = 1", (mode,))
            elif bound != mode:
                raise SeriesModeError(
                    f"Series '{name}' is a {bound} series: it cannot be run in {mode} mode. "
                    "Start a new series for the other mode."
                )
        self.db.commit()

    def series_mode(self) -> str | None:
        row = self.db.execute("SELECT mode FROM series WHERE id = 1").fetchone()
        return row["mode"] if row else None

    def series_languages(self) -> tuple[str, str] | None:
        row = self.db.execute("SELECT source_lang, target_lang FROM series WHERE id = 1").fetchone()
        return (row["source_lang"], row["target_lang"]) if row else None

    def series_settings(self) -> dict:
        """Per-series overrides of the config (the third layer, after the mode)."""
        row = self.db.execute("SELECT settings FROM series WHERE id = 1").fetchone()
        return json.loads(row["settings"]) if row and row["settings"] else {}

    def set_series_settings(self, settings: dict) -> None:
        self.db.execute(
            "UPDATE series SET settings = ? WHERE id = 1",
            (json.dumps(settings, ensure_ascii=False),),
        )
        self.db.commit()

    def source_lang(self) -> str:
        row = self.db.execute("SELECT source_lang FROM series WHERE id = 1").fetchone()
        return row["source_lang"] if row else "ja"

    def _plausible(self, entry: GlossaryEntry) -> bool:
        return plausible_term(entry.term, entry.translation, self.source_lang(), entry.type)

    def style_guide(self) -> dict:
        row = self.db.execute("SELECT style_guide FROM series WHERE id = 1").fetchone()
        return json.loads(row["style_guide"]) if row else {}

    def set_style_guide(self, guide: dict) -> None:
        self.db.execute(
            "UPDATE series SET style_guide = ? WHERE id = 1",
            (json.dumps(guide, ensure_ascii=False),),
        )
        self.db.commit()

    # ---- glossary ----------------------------------------------------------------------
    @staticmethod
    def _entry(row: sqlite3.Row) -> GlossaryEntry:
        return GlossaryEntry(
            id=row["id"],
            term=row["term"],
            translation=row["translation"],
            type=row["type"],
            note=row["note"],
            status=row["status"],
            seen_count=row["seen_count"],
        )

    def glossary(self, status: str | None = None) -> list[GlossaryEntry]:
        if status:
            rows = self.db.execute(
                "SELECT * FROM glossary WHERE status = ? ORDER BY term", (status,)
            ).fetchall()
        else:
            rows = self.db.execute("SELECT * FROM glossary ORDER BY term").fetchall()
        return [self._entry(r) for r in rows]

    def export_glossary_csv(self, path: str | Path) -> int:
        """Write the active glossary (locked and proposed terms) as CSV with the columns
        term, translation, type, note, status. UTF-8 with a BOM, so Excel shows Japanese.
        Returns the number of terms written."""
        entries = [e for e in self.glossary() if e.status != "deprecated"]
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(GLOSSARY_COLUMNS)
            for e in entries:
                writer.writerow([e.term, e.translation, e.type, e.note, e.status])
        return len(entries)

    def import_glossary_csv(self, path: str | Path) -> dict[str, list[str]]:
        """Seed or update the glossary from a CSV with a header row: term and translation
        are needed; type (name, place, term, title), note and status are optional. A row is
        locked unless its status says "proposed" (kept as a proposal) or "deprecated"
        (skipped), so a series can start with its names and terms before chapter 1, and an
        exported glossary imports as it was. A locked term with another translation is
        replaced. Returns the terms by outcome: locked, changed, proposed, skipped and
        problems (rows that could not be read)."""
        out: dict[str, list[str]] = {
            k: [] for k in ("locked", "changed", "proposed", "skipped", "problems")
        }
        with open(path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fields = {(name or "").strip().lower() for name in reader.fieldnames or []}
            if not {"term", "translation"} <= fields:
                out["problems"].append("the header row needs the columns term and translation")
                return out
            for number, raw in enumerate(reader, start=2):
                row = {(k or "").strip().lower(): (v or "").strip() for k, v in raw.items()}
                term, translation = row.get("term", ""), row.get("translation", "")
                if not term or not translation:
                    out["problems"].append(f"row {number}: no term or no translation")
                    continue
                kind = row.get("type") or "term"
                note = row.get("note", "")
                status = row.get("status", "").lower()
                shown = f"{term} => {translation}"
                if status == "deprecated":
                    out["skipped"].append(shown)
                    continue
                if status == "proposed":
                    if self.propose_term(term, translation, kind, note):
                        out["proposed"].append(shown)
                    else:
                        out["skipped"].append(shown)  # the term is locked already
                    continue
                before = self.locked_for(term)
                self.lock_term(term, translation, kind, note)
                self.db.execute(
                    "UPDATE glossary SET type = ?, note = ? WHERE term = ? AND translation = ?",
                    (kind, note, term, translation),
                )
                changed = before is not None and before.translation != translation
                out["changed" if changed else "locked"].append(shown)
        self.db.commit()
        return out

    def locked_for(self, term: str) -> GlossaryEntry | None:
        row = self.db.execute(
            "SELECT * FROM glossary WHERE term = ? AND status = 'locked'", (term,)
        ).fetchone()
        return self._entry(row) if row else None

    def propose_term(
        self, term: str, translation: str, type: str = "term", note: str = "", chapter: str = ""
    ) -> bool:
        """Record a translator-proposed term. Returns False if it was ignored
        (blank, or the term already has a locked translation)."""
        term, translation = term.strip(), translation.strip()
        if not term or not translation or self.locked_for(term):
            return False
        self.db.execute(
            "INSERT OR IGNORE INTO glossary (term, translation, type, note, first_chapter) "
            "VALUES (?, ?, ?, ?, ?)",
            (term, translation, type, note, chapter),
        )
        self.db.commit()
        return True

    def add_alias(self, term: str, alias: str) -> None:
        for row in self.db.execute("SELECT id FROM glossary WHERE term = ?", (term,)).fetchall():
            self.db.execute(
                "INSERT OR IGNORE INTO glossary_alias (alias, glossary_id) VALUES (?, ?)",
                (alias, row["id"]),
            )
        self.db.commit()

    def lock_term(self, term: str, translation: str, type: str = "term", note: str = "") -> None:
        """Lock one translation for a term; any other active translation is deprecated."""
        self.db.execute(
            "INSERT OR IGNORE INTO glossary (term, translation, type, note) VALUES (?, ?, ?, ?)",
            (term, translation, type, note),
        )
        winner = self.db.execute(
            "SELECT id FROM glossary WHERE term = ? AND translation = ?", (term, translation)
        ).fetchone()["id"]
        self.db.execute("UPDATE glossary SET status = 'locked' WHERE id = ?", (winner,))
        self.db.execute(
            "UPDATE glossary SET status = 'deprecated', replaced_by = ? "
            "WHERE term = ? AND id != ? AND status != 'deprecated'",
            (winner, term, winner),
        )
        self.db.commit()

    def settle_term(self, term: str, winner_id: int) -> None:
        """Keep one proposed translation of a term: the term's other proposed translations
        are deprecated in favour of `winner_id` (D22: with an empty memory, Test 3 proposed
        ゴミ場荒らし three ways). Unlike `lock_term`, the winner stays proposed."""
        self.db.execute(
            "UPDATE glossary SET status = 'deprecated', replaced_by = ? "
            "WHERE term = ? AND id != ? AND status = 'proposed'",
            (winner_id, term, winner_id),
        )
        self.db.commit()

    def change_locked_term(self, term: str, new_translation: str) -> list[tuple[str, str, str]]:
        """Replace a locked translation. Returns (chapter, page_id, block_id) of approved
        lines that still use the old form, i.e. the pages to fix. The term keeps its type and
        note (D38: a corrected name was saved as type "term", so D37 no longer saw a name)."""
        old = self.locked_for(term)
        if old is None:
            self.lock_term(term, new_translation)
        else:
            self.lock_term(term, new_translation, old.type, old.note)
        if old is None or old.translation.lower() == new_translation.lower():
            return []
        rows = self.db.execute(
            "SELECT chapter, page_id, block_id FROM tm_line "
            "WHERE instr(source, ?) > 0 AND instr(lower(target), lower(?)) > 0",
            (term, old.translation),
        ).fetchall()
        return [(r["chapter"], r["page_id"], r["block_id"]) for r in rows]

    def terms_in(self, text: str) -> list[GlossaryEntry]:
        """Active glossary entries whose term or alias appears in the text."""
        rows = self.db.execute(
            "SELECT DISTINCT g.* FROM glossary g "
            "LEFT JOIN glossary_alias a ON a.glossary_id = g.id "
            "WHERE g.status != 'deprecated' "
            "AND (instr(?, g.term) > 0 OR (a.alias IS NOT NULL AND instr(?, a.alias) > 0)) "
            "ORDER BY length(g.term) DESC",
            (text, text),
        ).fetchall()
        return [self._entry(r) for r in rows]

    def bump_seen(self, text: str) -> None:
        for entry in self.terms_in(text):
            self.db.execute(
                "UPDATE glossary SET seen_count = seen_count + 1 WHERE id = ?", (entry.id,)
            )
        self.db.commit()

    def lock_candidates(self, min_seen: int = 2) -> list[GlossaryEntry]:
        """Proposed terms seen at least `min_seen` times that have exactly one translation."""
        rows = self.db.execute(
            "SELECT g.* FROM glossary g WHERE g.status = 'proposed' AND g.seen_count >= ? "
            "AND (SELECT COUNT(*) FROM glossary o WHERE o.term = g.term "
            "     AND o.status != 'deprecated') = 1 ORDER BY g.term",
            (min_seen,),
        ).fetchall()
        # A proposed entry that is not a real term (an interjection, an SFX, a phrase) is
        # never locked; it stays in the table for a person to delete.
        return [e for e in (self._entry(r) for r in rows) if self._plausible(e)]

    # ---- characters --------------------------------------------------------------------
    def upsert_character(
        self, name: str, source_name: str = "", speech_style: str = "", notes: str = ""
    ) -> None:
        name = name.strip()
        if not name:
            return
        self.db.execute(
            "INSERT INTO character (name, source_name, speech_style, notes) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(name) DO UPDATE SET "
            "source_name = CASE WHEN excluded.source_name != '' THEN excluded.source_name "
            "              ELSE character.source_name END, "
            "speech_style = CASE WHEN excluded.speech_style != '' THEN excluded.speech_style "
            "               ELSE character.speech_style END, "
            "notes = CASE WHEN excluded.notes != '' THEN excluded.notes ELSE character.notes END",
            (name, source_name, speech_style, notes),
        )
        self.db.commit()

    def characters(self) -> list[Character]:
        rows = self.db.execute("SELECT * FROM character ORDER BY name").fetchall()
        return [Character(r["name"], r["source_name"], r["speech_style"], r["notes"]) for r in rows]

    def character(self, name: str) -> Character | None:
        row = self.db.execute("SELECT * FROM character WHERE name = ?", (name.strip(),)).fetchone()
        if row is None:
            return None
        return Character(row["name"], row["source_name"], row["speech_style"], row["notes"])

    def edit_character(
        self,
        name: str,
        *,
        new_name: str | None = None,
        source_name: str | None = None,
        speech_style: str | None = None,
        notes: str | None = None,
    ) -> str:
        """Correct a character entry by hand: the director writes them at chapter close and
        can guess wrong (D29 to D31). A field left as None keeps its value; "" clears it.

        Renaming onto a name that already exists merges the two entries: the kept entry's
        own fields win over the old entry's, and the fields given here win over both.
        Address terms and the speakers of stored lines follow a rename.
        Returns "changed", "merged" or "missing"."""
        old = self.character(name)
        if old is None:
            return "missing"
        target = (new_name or "").strip() or old.name
        base = {
            "source_name": old.source_name,
            "speech_style": old.speech_style,
            "notes": old.notes,
        }
        result = "changed"
        if target != old.name:
            kept = self.character(target)
            if kept is not None:
                base = {
                    "source_name": kept.source_name or old.source_name,
                    "speech_style": kept.speech_style or old.speech_style,
                    "notes": kept.notes or old.notes,
                }
                self.db.execute("DELETE FROM character WHERE name = ?", (old.name,))
                result = "merged"
            else:
                self.db.execute("UPDATE character SET name = ? WHERE name = ?", (target, old.name))
            self._rename_speaker(old.name, target)
        given = {"source_name": source_name, "speech_style": speech_style, "notes": notes}
        values = {**base, **{k: v.strip() for k, v in given.items() if v is not None}}
        self.db.execute(
            "UPDATE character SET source_name = ?, speech_style = ?, notes = ? WHERE name = ?",
            (values["source_name"], values["speech_style"], values["notes"], target),
        )
        self.db.commit()
        return result

    def delete_character(self, name: str) -> bool:
        """Remove a character and the address terms to or from them. Stored lines keep
        their speaker name. False if there was no such character."""
        name = name.strip()
        gone = self.db.execute("DELETE FROM character WHERE name = ?", (name,)).rowcount
        self.db.execute("DELETE FROM address_term WHERE speaker = ? OR addressee = ?", (name, name))
        self.db.commit()
        return gone > 0

    def _rename_speaker(self, old: str, new: str) -> None:
        self.db.execute(
            "UPDATE OR REPLACE address_term SET speaker = ? WHERE speaker = ?", (new, old)
        )
        self.db.execute(
            "UPDATE OR REPLACE address_term SET addressee = ? WHERE addressee = ?", (new, old)
        )
        self.db.execute("UPDATE tm_line SET speaker = ? WHERE speaker = ?", (new, old))

    def characters_in(self, text: str, speakers: list[str]) -> list[Character]:
        wanted = {s.lower() for s in speakers if s}
        return [
            c
            for c in self.characters()
            if c.name.lower() in wanted or (c.source_name and c.source_name in text)
        ]

    def set_address_term(self, speaker: str, addressee: str, source: str, target: str) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO address_term VALUES (?, ?, ?, ?)",
            (speaker, addressee, source, target),
        )
        self.db.commit()

    # ---- translation memory --------------------------------------------------------------
    def add_line(
        self,
        chapter: str,
        page_id: str,
        block_id: str,
        source: str,
        target: str,
        speaker: str | None = None,
    ) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO tm_line "
            "(chapter, page_id, block_id, source, target, speaker, embedding) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (chapter, page_id, block_id, source, target, speaker, embed(source).tobytes()),
        )
        self.db.commit()

    def forget_chapter_lines(self, chapter: str) -> int:
        """Remove a chapter's approved lines (before the chapter is stored again)."""
        cursor = self.db.execute("DELETE FROM tm_line WHERE chapter = ?", (chapter,))
        self.db.commit()
        return cursor.rowcount

    def lines(self) -> list[sqlite3.Row]:
        return self.db.execute("SELECT * FROM tm_line ORDER BY id").fetchall()

    def similar_lines(
        self, text: str | list[str], k: int = 4, min_score: float = 0.35
    ) -> list[PastLine]:
        """Approved past lines closest to any of the given lines (one query per line, so a
        short line is not drowned out by the rest of the page)."""
        queries = [t for t in ([text] if isinstance(text, str) else text) if t.strip()]
        rows = self.db.execute("SELECT source, target, chapter, embedding FROM tm_line").fetchall()
        if not rows or not queries or k <= 0:
            return []
        matrix = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        scores = (matrix @ np.stack([embed(q) for q in queries]).T).max(axis=1)
        out: list[PastLine] = []
        seen: set[str] = set()
        for i in np.argsort(-scores):
            row = rows[int(i)]
            score = float(scores[int(i)])
            if score < min_score or len(out) == k:
                break
            if row["source"] in seen:
                continue
            seen.add(row["source"])
            out.append(PastLine(row["source"], row["target"], row["chapter"], score))
        return out

    # ---- chapter summaries -------------------------------------------------------------
    def add_summary(self, chapter: str, summary: str, open_threads: list[str]) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO chapter_summary VALUES (?, ?, ?)",
            (chapter, summary, json.dumps(open_threads, ensure_ascii=False)),
        )
        self.db.commit()

    def recent_summaries(self, n: int, exclude_chapter: str = "") -> list[tuple[str, str]]:
        rows = self.db.execute(
            "SELECT chapter, summary, open_threads FROM chapter_summary WHERE chapter != ? "
            "ORDER BY rowid DESC LIMIT ?",
            (exclude_chapter, n),
        ).fetchall()
        out = []
        for r in reversed(rows):
            threads = json.loads(r["open_threads"])
            tail = f" Open threads: {'; '.join(threads)}." if threads else ""
            out.append((r["chapter"], r["summary"] + tail))
        return out

    # ---- retrieval ---------------------------------------------------------------------
    def retrieve(
        self,
        page_text: str,
        *,
        chapter: str = "",
        speakers: list[str] | None = None,
        previous_page: list[tuple[str, str]] | None = None,
        similar_k: int = 4,
        summaries_n: int = 3,
    ) -> MemorySlice:
        entries = self.terms_in(page_text)
        speakers = speakers or []
        chars = self.characters_in(page_text, speakers)
        names = {c.name for c in chars}
        address = [
            (r["speaker"], r["addressee"], r["source_term"], r["translation"])
            for r in self.db.execute("SELECT * FROM address_term").fetchall()
            if r["speaker"] in names or r["addressee"] in names
        ]
        return MemorySlice(
            style_guide=self.style_guide(),
            locked=[e for e in entries if e.status == "locked"],
            proposed=[e for e in entries if e.status == "proposed" and self._plausible(e)],
            characters=chars,
            address_terms=address,
            similar=self.similar_lines(page_text.splitlines(), similar_k),
            summaries=self.recent_summaries(summaries_n, exclude_chapter=chapter),
            previous_page=previous_page or [],
        )

    # ---- evaluation and snapshots ------------------------------------------------------
    def name_consistency(self) -> tuple[int, int]:
        """(occurrences rendered in their locked form, all locked-term occurrences)."""
        hits = total = 0
        locked = self.glossary("locked")
        for row in self.lines():
            for entry in locked:
                if entry.term in row["source"]:
                    total += 1
                    hits += uses_term(row["target"], entry.translation)
        return hits, total

    def snapshot(self, dest: str | Path) -> Path:
        """Write the 'after chapter N' state so later chapters and reruns start from it."""
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            dest.unlink()
        self.db.commit()
        self.db.execute("VACUUM INTO ?", (str(dest),))
        return dest
