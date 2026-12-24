"""Glossary import and export as CSV (phase 5): a series can start with its names and
terms locked before chapter 1, which run 5's cold start lacked (D22). No GPU."""

from __future__ import annotations

from pathlib import Path

import pytest

from scanlation.cli import main
from scanlation.config import Config
from scanlation.memory import SeriesMemory
from scanlation.workspace import Workspace

from .conftest import SERIES


@pytest.fixture
def memory():
    mem = SeriesMemory()
    mem.ensure_series("s", "ja", "en")
    yield mem
    mem.close()


def write_csv(path: Path, text: str, bom: bool = False) -> Path:
    path.write_text(text, encoding="utf-8-sig" if bom else "utf-8")
    return path


def test_import_locks_terms_and_keeps_proposals(memory: SeriesMemory, tmp_path: Path):
    memory.lock_term("ルド", "Ludo", "name")
    csv_file = write_csv(
        tmp_path / "seed.csv",
        "Term,Translation,Type,Note,Status\n"
        "ゴミ場荒らし,dump trasher,term,what the guards call Rudo,\n"
        "ルド,Rudo,name,,locked\n"
        "族民,Tribefolk,term,,proposed\n"
        "人器,Jinki,term,,deprecated\n"
        ",nothing,term,,\n",
        bom=True,  # as Excel saves it
    )
    result = memory.import_glossary_csv(csv_file)
    assert result["locked"] == ["ゴミ場荒らし => dump trasher"]
    assert result["changed"] == ["ルド => Rudo"]
    assert result["proposed"] == ["族民 => Tribefolk"]
    assert result["skipped"] == ["人器 => Jinki"]
    assert result["problems"] == ["row 6: no term or no translation"]
    locked = {e.term: e for e in memory.glossary("locked")}
    assert locked["ルド"].translation == "Rudo"
    assert locked["ゴミ場荒らし"].note == "what the guards call Rudo"
    assert [e.status for e in memory.glossary() if e.translation == "Ludo"] == ["deprecated"]


def test_import_needs_term_and_translation_columns(memory: SeriesMemory, tmp_path: Path):
    result = memory.import_glossary_csv(write_csv(tmp_path / "bad.csv", "word,meaning\nA,B\n"))
    assert result["problems"] == ["the header row needs the columns term and translation"]


def test_export_then_import_round_trips(memory: SeriesMemory, tmp_path: Path):
    memory.lock_term("族民", "Tribefolk", "term", "the slum people")
    memory.propose_term("人器", "Jinki", "term")
    memory.lock_term("ルド", "Ludo", "name")
    memory.lock_term("ルド", "Rudo", "name")  # Ludo deprecated: not exported
    path = tmp_path / "glossary.csv"
    assert memory.export_glossary_csv(path) == 3
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")  # BOM for Excel
    fresh = SeriesMemory()
    try:
        fresh.import_glossary_csv(path)
        assert {(e.term, e.translation, e.status, e.note) for e in fresh.glossary()} == {
            ("族民", "Tribefolk", "locked", "the slum people"),
            ("人器", "Jinki", "proposed", ""),
            ("ルド", "Rudo", "locked", ""),
        }
    finally:
        fresh.close()


def test_cli_seeds_a_new_series(cfg: Config, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    seed = write_csv(tmp_path / "seed.csv", "term,translation,type\nルド,Rudo,name\n")
    args = ["glossary", "--series", SERIES, "--work-dir", cfg.work_dir, "--fake"]
    assert main([*args, "--import", str(seed)]) == 0  # no memory yet: the import makes one
    assert "Locked 1: ルド => Rudo" in capsys.readouterr().out
    out_csv = tmp_path / "out.csv"
    assert main([*args, "--export", str(out_csv)]) == 0
    assert "ルド,Rudo,name,,locked" in out_csv.read_text(encoding="utf-8-sig")
    assert Workspace(cfg.work_dir, SERIES, "_").memory_db.exists()
