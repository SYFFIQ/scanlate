"""B0 baseline: manga-image-translator run as a subprocess and imported as a chapter.

The real tool is replaced by a stand-in `manga_translator` package with the same command
line (general flags before `local`) and the same text file format, including its quirks:
serial mode (batch size 1) writes no text file, and `--save-text` stops after the first
page (D52). It runs through the real subprocess path with this Python.
"""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import pytest

from scanlation import ablate, b0
from scanlation.cli import main
from scanlation.config import Config
from scanlation.workspace import Workspace

from .conftest import SERIES

STAND_IN = textwrap.dedent(
    '''
    """Stand-in for manga-image-translator's `python -m manga_translator`."""
    import argparse
    import json
    import os

    from PIL import Image

    parser = argparse.ArgumentParser(prog="manga_translator")
    parser.add_argument("--use-gpu", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--batch-concurrent", action="store_true")
    parser.add_argument("--ignore-errors", action="store_true")
    sub = parser.add_subparsers(dest="mode", required=True)
    local = sub.add_parser("local")
    local.add_argument("-i", "--input", required=True, nargs="+")
    local.add_argument("-o", "--dest", default="")
    local.add_argument("--config-file")
    local.add_argument("--save-text", action="store_true")
    local.add_argument("--save-text-file", default="")
    local.add_argument("--overwrite", action="store_true")
    # D52: like its __main__, the leftovers are parsed again with the general flags'
    # defaults, and that result wins: general flags before `local` are lost.
    args, unknown = parser.parse_known_args()
    general = argparse.ArgumentParser(prog="manga_translator")
    general.add_argument("--use-gpu", action="store_true")
    general.add_argument("--batch-size", type=int, default=1)
    general.add_argument("--batch-concurrent", action="store_true")
    general.add_argument("--ignore-errors", action="store_true")
    args = argparse.Namespace(**{**vars(args), **vars(general.parse_args(unknown))})

    config = json.load(open(args.config_file, encoding="utf-8"))
    assert config["translator"]["target_lang"] == "ENG", config
    with open("stand_in_args.json", "w", encoding="utf-8") as fh:  # cwd is the "repo"
        json.dump({"argv": vars(args), "config": config}, fh)
    if os.environ.get("STAND_IN_FAIL"):
        raise SystemExit(3)
    src = args.input[0]
    os.makedirs(args.dest, exist_ok=True)
    for name in sorted(os.listdir(src)):
        path = os.path.join(src, name)
        img = Image.open(path)
        w, h = img.size
        img.save(os.path.join(args.dest, name))
        if args.save_text:  # D52: its core translates one page, then exits
            print("Don't continue if --save-text is used")
            raise SystemExit(-1)
        if not args.save_text_file or args.batch_size < 2:
            continue  # the real tool's serial mode never writes the text file
        n = int(name[1:4])
        x, y = w // 4, h // 4

        def coords(x1, y1, x2, y2):
            pts = [x1, y1, x2, y1, x2, y2, x1, y2]
            return "[" + ", ".join(f"np.int32({v})" for v in pts) + "]"

        s = f"\\n[{path}]\\n"
        s += "\\n-- 1 --\\ncolor: #1: black (fg, bg: #000000 #ffffff)\\n"
        s += f"text:  テスト{n}\\ntrans: Test line {n}\\n"
        s += f"coords: {coords(x, y, x + 40, y + 20)}\\n"
        s += f"coords: {coords(x, y + 20, x + 30, y + 45)}\\n"
        s += "\\n-- 2 --\\ncolor: #1: black (fg, bg: #000000 #ffffff)\\n"
        s += "text:  ね\\ntrans: [Laughs]\\nsecond line\\n"
        s += f"coords: {coords(w - 60, h - 40, w + 10, h + 10)}\\n\\n"
        stem = os.path.splitext(path)[0]
        with open(stem + "_translations.txt", "a", encoding="utf-8") as fh:
            fh.write(s)
    '''
)


@pytest.fixture
def mit_repo(tmp_path: Path) -> Path:
    package = tmp_path / "mit" / "manga_translator"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", "utf-8")
    (package / "__main__.py").write_text(STAND_IN, "utf-8")
    return package.parent


@pytest.fixture
def b0_cfg(cfg: Config, mit_repo: Path) -> Config:
    cfg.b0.repo = str(mit_repo)
    cfg.b0.python = sys.executable
    cfg.b0.use_gpu = False
    return cfg


# ---- reading its text file ---------------------------------------------------------------

SAMPLE = """
[C:\\work\\b0_input\\p001.png]

-- 1 --
color: #1: black (fg, bg: #000000 #ffffff)
text:  おはよう
trans: Good morning
coords: [np.int32(10), np.int32(20), np.int32(50), np.int32(20), np.int32(50), np.int32(40), np.int32(10), np.int32(40)]
coords: [12, 40, 48, 40, 48, 70, 12, 70]

-- 2 --
color: #2: red (fg, bg: #ff0000 #ffffff)
text:  え？
trans: Huh?
Really?
coords: [100.5, 5, 130, 5, 130, 30, 100.5, 30]

"""  # noqa: E501


def test_parse_text_file():
    regions = b0.parse_text_file(SAMPLE)
    assert [r.text for r in regions] == ["おはよう", "え？"]
    assert [r.translation for r in regions] == ["Good morning", "Huh?\nReally?"]
    first = regions[0].bbox(200, 200)
    assert first is not None and first.as_tuple() == (10, 20, 50, 70)  # both lines
    second = regions[1].bbox(120, 200)
    assert second is not None and second.as_tuple() == (100, 5, 120, 30)  # clipped


def test_a_page_translated_twice_keeps_the_last_section():
    again = SAMPLE.replace("Good morning", "Morning!")
    regions = b0.parse_text_file(SAMPLE + again)
    assert len(regions) == 2 and regions[0].translation == "Morning!"
    assert b0.parse_text_file("") == []


def test_regions_without_coords_have_no_box():
    assert b0.Region("a", "b").bbox(100, 100) is None
    assert b0.Region("a", "b", [(5, 5), (5, 9)]).bbox(100, 100) is None  # zero width


# ---- command and config ------------------------------------------------------------------


def test_command_and_config(b0_cfg: Config, tmp_path: Path):
    b0_cfg.b0.use_gpu = True
    b0_cfg.b0.batch_size = 1  # raised to 2: serial mode writes no text file
    b0_cfg.b0.settings = {
        "translator": {"translator": "openai", "no_text_lang_skip": True},
        "ocr": {"ocr": "48px"},
    }
    data = b0.mit_config(b0_cfg)
    assert data["translator"] == {
        "translator": "sugoi",
        "target_lang": "ENG",
        "no_text_lang_skip": True,
    }
    assert data["ocr"] == {"ocr": "48px"}
    assert b0_cfg.b0.settings["translator"]["translator"] == "openai"  # not changed in place
    cmd = b0.build_command(b0_cfg, tmp_path / "in", tmp_path / "out", tmp_path / "c.json")
    # D52: `local` first; the general flags last, or its second parse resets them
    assert cmd[:4] == [sys.executable, "-m", "manga_translator", "local"]
    assert cmd[4] == "-i" and Path(cmd[5]).is_absolute()
    assert cmd[-5:] == ["--use-gpu", "--batch-size", "2", "--batch-concurrent", "--ignore-errors"]
    assert "--save-text" not in cmd
    flag = cmd.index("--save-text-file")
    assert cmd[flag + 2] == "--overwrite"


def test_language_codes_and_warnings(cfg: Config):
    cfg.pipeline.target_lang = "id"
    assert b0.target_code(cfg) == "IND"
    cfg.pipeline.target_lang = "ms"
    with pytest.raises(b0.B0Error, match="b0.target_lang"):
        b0.target_code(cfg)
    cfg.b0.target_lang = "ENG"
    assert b0.target_code(cfg) == "ENG"
    assert b0.warnings(cfg) == []
    cfg.pipeline.source_lang = "ko"
    assert "reads Japanese only" in b0.warnings(cfg)[0]
    cfg.b0.translator = "m2m100_hf"
    assert b0.warnings(cfg) == []


def test_setup_checks(cfg: Config, mit_repo: Path, tmp_path: Path):
    cfg.b0.python = sys.executable
    assert "b0.repo is not set" in b0.check_setup(cfg)[0]
    cfg.b0.repo = str(tmp_path)
    assert "no manga_translator package" in b0.check_setup(cfg)[0]
    cfg.b0.repo = str(mit_repo)
    assert b0.check_setup(cfg) == []
    cfg.b0.python = str(tmp_path / "nope" / "python.exe")
    assert "cannot find" in b0.check_setup(cfg)[0]


# ---- a whole chapter ---------------------------------------------------------------------


def test_b0_chapter_end_to_end(b0_cfg: Config, raws: Path, mit_repo: Path):
    logs: list[str] = []
    report = b0.run_b0(b0_cfg, SERIES, "4-b0", raws, log=logs.append)
    ws = Workspace(b0_cfg.work_dir, SERIES, "4-b0")
    pages = ws.pages()
    assert report["system"] == "b0" and report["pages"] == len(pages) == 2
    assert report["blocks"] == 4 and report["pages_without_text"] == []
    page = pages[0]
    assert page.page_id == "p001" and page.status == "done"
    assert set(page.images) == {"raw", "typeset"}
    assert (ws.root / page.images["typeset"]).exists()
    first, second = page.ordered()
    assert (first.source_text, first.translation, first.draft) == (
        "テスト1",
        "Test line 1",
        "Test line 1",
    )
    w, h = page.width // 4, page.height // 4
    assert first.bbox.as_tuple() == (w, h, w + 40, h + 45)
    assert second.translation == "[Laughs]\nsecond line"
    assert second.bbox.x2 == page.width and second.bbox.y2 == page.height  # clipped
    # its text files are kept, its input copy is not
    assert sorted(p.name for p in (ws.root / "b0_text").iterdir()) == [
        "p001_translations.txt",
        "p002_translations.txt",
    ]
    assert not (ws.root / "b0_input").exists()
    seen = json.loads((mit_repo / "stand_in_args.json").read_text("utf-8"))
    assert seen["argv"]["batch_size"] == 2 and seen["config"]["translator"]["translator"] == "sugoi"
    assert "$ " in (ws.root / "b0.log").read_text("utf-8")
    # a finished run is kept
    again = b0.run_b0(b0_cfg, SERIES, "4-b0", raws, log=logs.append)
    assert again == report and "kept" in logs[-1]


def test_b0_reads_every_page_through_save_text_file_d52(b0_cfg: Config, raws: Path, mit_repo: Path):
    # 4 Dec on the 3080: with --save-text the real tool translated p001 and exited
    # ("Don't continue if --save-text is used"); --save-text-file writes every page.
    report = b0.run_b0(b0_cfg, SERIES, "5-b0", raws)
    assert report["pages"] == 2 and report["pages_without_text"] == []
    seen = json.loads((mit_repo / "stand_in_args.json").read_text("utf-8"))
    assert seen["argv"]["save_text"] is False and seen["argv"]["save_text_file"]


def test_b0_pages_match_the_pipeline_page_ids(b0_cfg: Config, raws: Path):
    from scanlation.graph import run_chapter

    run_chapter(b0_cfg, SERIES, "4", str(raws))
    b0.run_b0(b0_cfg, SERIES, "4-b0", raws, log=lambda _: None)
    full = Workspace(b0_cfg.work_dir, SERIES, "4")
    base = Workspace(b0_cfg.work_dir, SERIES, "4-b0")
    assert full.page_ids() == base.page_ids()
    assert [p.width for p in full.pages()] == [p.width for p in base.pages()]


def test_b0_failures_are_reported(b0_cfg: Config, raws: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("STAND_IN_FAIL", "1")
    with pytest.raises(b0.B0Error, match="exited with code 3"):
        b0.run_b0(b0_cfg, SERIES, "4-b0", raws, log=lambda _: None)
    monkeypatch.delenv("STAND_IN_FAIL")

    def images_only(command: list[str], cwd: Path, log_path: Path) -> int:
        src = Path(command[command.index("-i") + 1])
        out = Path(command[command.index("-o") + 1])
        for image in src.iterdir():
            (out / image.name).write_bytes(image.read_bytes())
        return 0

    with pytest.raises(b0.B0Error, match="save-text output is missing"):
        b0.run_b0(b0_cfg, SERIES, "4-b0", raws, runner=images_only, log=lambda _: None)
    assert not Workspace(b0_cfg.work_dir, SERIES, "4-b0").report_path.exists()

    b0_cfg.b0.repo = ""
    with pytest.raises(b0.B0Error, match="b0.repo is not set"):
        b0.run_b0(b0_cfg, SERIES, "4-b0", raws, log=lambda _: None)


# ---- ablation row and command line -------------------------------------------------------


def test_b0_as_an_ablation_row_with_the_judge(b0_cfg: Config, raws: Path):
    assert "b0" not in ablate.ordered_presets(None)  # needs its own install: opt in
    assert ablate.ordered_presets(["b1", "b0", "full"]) == ["full", "b0", "b1"]
    summary = ablate.run_ablation(
        b0_cfg, SERIES, "4", str(raws), presets=["full", "b0"], judge=True, log=lambda _: None
    )
    runs = {r["preset"]: r for r in summary["runs"]}
    assert runs["b0"]["status"] == "ran" and runs["b0"]["chapter"] == "4-b0"
    assert runs["b0"]["qc_rounds"] is None and runs["b0"]["adequacy"] is not None
    assert runs["b0"]["vs_full"] is not None
    assert "| b0 |" in summary["markdown"]
    kept = ablate.run_ablation(
        b0_cfg, SERIES, "4", str(raws), presets=["full", "b0"], log=lambda _: None
    )
    assert [r["status"] for r in kept["runs"]] == ["kept", "kept"]
    assert kept["runs"][1]["vs_full"] == runs["b0"]["vs_full"]


def test_cli_b0(b0_cfg: Config, raws: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    config = tmp_path / "pipeline.yaml"
    config.write_text(
        json.dumps({"work_dir": b0_cfg.work_dir, "b0": b0_cfg.b0.model_dump()}), "utf-8"
    )
    args = ["b0", "--fake", "--config", str(config), "--series", SERIES, "--chapter", "3"]
    assert main([*args, "--input", str(raws)]) == 0
    out = capsys.readouterr().out
    assert "2 pages, 4 lines" in out and '--chapter "3-b0" --vs "3"' in out
    assert Workspace(b0_cfg.work_dir, SERIES, "3-b0").report_path.exists()
    bad = ["b0", "--fake", "--work-dir", str(tmp_path / "w2"), "--series", SERIES]
    assert main([*bad, "--chapter", "3", "--input", str(raws)]) == 1
    assert "b0.repo is not set" in capsys.readouterr().out


def test_doctor_checks_b0_only_when_set_up(b0_cfg: Config):
    from scanlation.doctor import run_checks

    texts = [c.text for c in run_checks(b0_cfg) if c.section == "Model files"]
    assert any(t.startswith("B0 baseline") for t in texts)
    b0_cfg.b0.repo = ""
    texts = [c.text for c in run_checks(b0_cfg) if c.section == "Model files"]
    assert not any("B0" in t or "b0." in t for t in texts)
