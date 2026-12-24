"""Phase 5 tooling: `scanlate smoke` (each model once on a demo page) and `scanlate ablate`
(every preset on one pinned memory snapshot)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scanlation import ablate, smoke
from scanlation.cli import main
from scanlation.config import Config, ModelSpec
from scanlation.demo import demo_router
from scanlation.doctor import Check
from scanlation.memory import SeriesMemory
from scanlation.router import FakeCall, FakeRouter
from scanlation.workspace import Workspace

from .conftest import SERIES

# ---- smoke -------------------------------------------------------------------------------


def levels(checks: list[Check]) -> dict[str, str]:
    """First word of each check (the stage or role) -> its level."""
    return {c.text.split()[0].rstrip(":"): c.level for c in checks}


def test_smoke_passes_with_the_fake_setup(cfg: Config, tmp_path: Path):
    seen: list[Check] = []
    report = tmp_path / "smoke.json"
    checks = smoke.run_smoke(cfg, report_path=report, on_check=seen.append)
    assert seen == checks
    assert not [c for c in checks if c.level == "fail"], checks
    assert levels(checks) == {
        "detector": "ok",
        "panels": "ok",
        "ocr": "ok",
        "inpainter": "ok",
        "upscaler": "note",
        "translator": "ok",
        "proofreader": "ok",
        "qc": "ok",
        "director": "ok",
        "judge": "ok",
    }
    saved = json.loads(report.read_text("utf-8"))
    assert len(saved["checks"]) == len(checks) and saved["source_lang"] == "ja"


def test_smoke_on_a_korean_page(cfg: Config):
    cfg.pipeline.source_lang = "ko"
    checks = smoke.run_smoke(cfg, ["ocr", "llm"])
    assert not [c for c in checks if c.level == "fail"], checks
    assert "안녕, 지우야!" in checks[0].text


def test_a_broken_stage_does_not_stop_the_others(cfg: Config, monkeypatch: pytest.MonkeyPatch):
    def broken(cfg: Config):
        raise RuntimeError("weights are corrupt")

    monkeypatch.setattr(smoke, "build_detector", broken)
    checks = smoke.run_smoke(cfg, ["detector", "panels", "inpainter"])
    assert levels(checks) == {"detector": "fail", "panels": "ok", "inpainter": "ok"}
    assert "RuntimeError: weights are corrupt" in checks[0].text


def test_failing_and_wrong_llm_replies(cfg: Config):
    handlers = dict(demo_router().handlers)
    del handlers["qc"]  # this role's server is down

    def untranslated(call: FakeCall) -> dict:
        return {"lines": [{"id": i["id"], "translation": i["text"]} for i in call.payload["lines"]]}

    handlers["translator"] = untranslated
    checks = smoke.run_smoke(cfg, ["llm"], router=FakeRouter(handlers=handlers))
    by_role = {c.text.split()[0]: c for c in checks}
    assert by_role["qc"].level == "fail" and "RouterError" in by_role["qc"].text
    assert by_role["translator"].level == "fail" and "untranslated 5" in by_role["translator"].text
    assert by_role["proofreader"].level == "ok" and by_role["director"].level == "ok"


def test_judge_is_optional_and_unknown_stages_fail(cfg: Config):
    fake = ModelSpec(provider="fake", model="fake")
    cfg.models = {r: fake for r in ("translator", "proofreader", "qc", "director")}
    checks = smoke.run_smoke(cfg, ["llm", "bogus"])
    assert checks[0].level == "fail" and "unknown stage 'bogus'" in checks[0].text
    judge = next(c for c in checks if c.text.startswith("judge"))
    assert judge.level == "note"


def test_inpainter_that_leaves_the_text_fails(cfg: Config, monkeypatch: pytest.MonkeyPatch):
    class DoesNothing:
        def inpaint(self, image, mask):
            return image.copy()

        def close(self) -> None:
            return None

    monkeypatch.setattr(smoke, "build_inpainter", lambda cfg: DoesNothing())
    check = smoke.run_smoke(cfg, ["inpainter"])[0]
    assert check.level == "fail" and "removed 0%" in check.text


def test_upscaler_stage(cfg: Config):
    cfg.vision.upscale = "lanczos"
    check = smoke.run_smoke(cfg, ["upscaler"])[0]
    assert check.level == "ok" and "(450, 640) -> (900, 1280)" in check.text


def test_cli_smoke(cfg: Config, capsys: pytest.CaptureFixture[str]):
    assert main(["smoke", "--fake", "--work-dir", cfg.work_dir]) == 0
    out = capsys.readouterr().out
    assert "All good." in out and (Path(cfg.work_dir) / "smoke_report.json").exists()
    assert main(["smoke", "--fake", "--work-dir", cfg.work_dir, "--only", "nope"]) == 1


# ---- ablate ------------------------------------------------------------------------------


def test_ablation_runs_presets_on_one_snapshot(cfg: Config, raws: Path):
    logs: list[str] = []
    summary = ablate.run_ablation(
        cfg, SERIES, "4", str(raws), presets=["no_qc", "full"], log=logs.append
    )
    runs = {r["preset"]: r for r in summary["runs"]}
    assert [r["preset"] for r in summary["runs"]] == ["full", "no_qc"]  # full first
    assert runs["full"]["qc_rounds"] == 1 and runs["full"]["overflow_rate"] == 0
    assert runs["no_qc"]["qc_rounds"] == 0 and runs["no_qc"]["overflow_rate"] > 0
    ws = Workspace(cfg.work_dir, SERIES, "4")
    assert Path(summary["snapshot"]) == ws.series_dir / "snapshots" / "before_4.sqlite"
    assert not ws.memory_db.exists()  # the live series memory was never touched
    for name in ("4-full", "4-no_qc"):
        assert Workspace(cfg.work_dir, SERIES, name).report_path.exists()
    table = (ws.series_dir / "ablation_4.md").read_text("utf-8")
    assert "| full | 1 |" in table and "| no_qc | 0 |" in table
    assert json.loads((ws.series_dir / "ablation_4.json").read_text("utf-8"))["chapter"] == "4"


def test_ablation_keeps_finished_runs_unless_forced(cfg: Config, raws: Path):
    ablate.run_ablation(cfg, SERIES, "4", str(raws), presets=["full"], log=lambda _: None)
    again = ablate.run_ablation(cfg, SERIES, "4", str(raws), presets=["full"], log=lambda _: None)
    assert again["runs"][0]["status"] == "kept"
    forced = ablate.run_ablation(
        cfg, SERIES, "4", str(raws), presets=["full"], force=True, log=lambda _: None
    )
    assert forced["runs"][0]["status"] == "ran" and forced["runs"][0]["qc_rounds"] == 1


def test_ablation_pins_runs_to_the_live_memory_as_it_was(cfg: Config, raws: Path):
    ws = Workspace(cfg.work_dir, SERIES, "4")
    live = SeriesMemory(ws.memory_db)
    live.ensure_series(SERIES, "ja", "en")
    live.lock_term("ユキ", "Yukie")  # a locked choice the runs must follow
    live.close()
    ablate.run_ablation(cfg, SERIES, "4", str(raws), presets=["full"], log=lambda _: None)
    pinned = SeriesMemory(Workspace(cfg.work_dir, SERIES, "4-full").pinned_memory_db)
    try:
        assert pinned.locked_for("ユキ") is not None
    finally:
        pinned.close()
    live = SeriesMemory(ws.memory_db)
    try:
        assert live.lines() == []  # the runs stored their lines in the copy, not here
    finally:
        live.close()


def test_one_failing_preset_is_reported_and_the_rest_run(
    cfg: Config, raws: Path, monkeypatch: pytest.MonkeyPatch
):
    real = ablate.run_chapter

    def flaky(run_cfg: Config, series: str, chapter: str, *args, **kwargs):
        if chapter.endswith("no_image"):
            raise RuntimeError("CUDA out of memory")
        return real(run_cfg, series, chapter, *args, **kwargs)

    monkeypatch.setattr(ablate, "run_chapter", flaky)
    summary = ablate.run_ablation(
        cfg, SERIES, "4", str(raws), presets=["full", "no_image"], log=lambda _: None
    )
    runs = {r["preset"]: r for r in summary["runs"]}
    assert runs["full"]["status"] == "ran"
    assert runs["no_image"]["status"] == "failed" and "out of memory" in runs["no_image"]["error"]
    assert "| no_image | failed |" in summary["markdown"]


def test_ablation_with_the_judge(cfg: Config, raws: Path):
    summary = ablate.run_ablation(
        cfg, SERIES, "4", str(raws), presets=["full", "b1"], judge=True, log=lambda _: None
    )
    runs = {r["preset"]: r for r in summary["runs"]}
    assert runs["full"]["adequacy"] == 5.0 and runs["full"]["vs_full"] is None
    assert runs["b1"]["vs_full"] == "0 / 1 / 1"  # the unfixed overflow line loses one page
    kept = ablate.run_ablation(
        cfg, SERIES, "4", str(raws), presets=["full", "b1"], log=lambda _: None
    )
    assert {r["preset"]: r["vs_full"] for r in kept["runs"]} == {"full": None, "b1": "0 / 1 / 1"}


def test_ablation_input_errors(cfg: Config, raws: Path):
    with pytest.raises(ValueError, match="Unknown preset"):
        ablate.ordered_presets(["full", "no_glossary"])
    with pytest.raises(FileNotFoundError):
        ablate.run_ablation(cfg, SERIES, "4", str(raws), snapshot="missing.sqlite")


def test_cli_ablate(cfg: Config, raws: Path, capsys: pytest.CaptureFixture[str]):
    args = ["ablate", "--fake", "--work-dir", cfg.work_dir, "--series", SERIES, "--chapter", "2"]
    assert main([*args, "--input", str(raws), "--presets", "full,no_proofreader"]) == 0
    out = capsys.readouterr().out
    assert "| no_proofreader |" in out and "ablation_2.md" in out
    assert main([*args, "--input", str(raws), "--presets", "nonsense"]) == 1


def test_smoke_saves_every_llm_reply(cfg: Config, tmp_path: Path):
    """CHECKLIST phase 4: the replies are kept, so a false QC ticket can be read."""
    report = tmp_path / "smoke.json"
    smoke.run_smoke(cfg, ["llm"], report_path=report)
    saved = json.loads(report.read_text("utf-8"))
    details = {c["detail"]["role"]: c["detail"] for c in saved["checks"] if c.get("detail")}
    assert set(details) == {"translator", "proofreader", "qc", "director", "judge"}
    assert json.loads(details["qc"]["reply"]) == {"issues": []}
    assert details["qc"]["parsed"] == {"issues": []} and details["qc"]["image"] is True
    text = smoke.replies_path(report).read_text("utf-8")
    assert "## qc: fake (with the demo page image)" in text and "### Reply" in text
    assert "You are the quality checker" in text


def test_smoke_without_llm_stages_writes_no_replies(cfg: Config, tmp_path: Path):
    report = tmp_path / "smoke.json"
    smoke.run_smoke(cfg, ["panels"], report_path=report)
    assert not smoke.replies_path(report).exists()


def test_the_call_log_keeps_each_reply(tmp_path: Path):
    import httpx

    from scanlation.config import ModelSpec
    from scanlation.router import OpenAICompatRouter
    from scanlation.schema import QCOut

    def reply(request: httpx.Request) -> httpx.Response:
        content = '{"issues": [{"block_id": "b01", "message": "stiff"}]}'
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    cfg = Config(models={"qc": ModelSpec(model="gemma4:e4b")})
    log = tmp_path / "calls.jsonl"
    router = OpenAICompatRouter(cfg, log, client=httpx.Client(transport=httpx.MockTransport(reply)))
    router.chat("qc", "system", "user", schema=QCOut, tag="p001:qc0")
    record = json.loads(log.read_text("utf-8").splitlines()[0])
    assert record["tag"] == "p001:qc0" and "stiff" in record["reply"]


# ---- compare two runs (the Test 3 rerun) -------------------------------------------------


def test_compare_two_runs_of_a_chapter(cfg: Config, raws: Path, capsys: pytest.CaptureFixture[str]):
    from scanlation.eval.compare import compare_runs, to_markdown
    from scanlation.graph import run_chapter
    from scanlation.workspace import Workspace

    run_chapter(cfg, "Old", "1", str(raws))
    run_chapter(cfg, "New", "1", str(raws))
    old, new = Workspace(cfg.work_dir, "Old", "1"), Workspace(cfg.work_dir, "New", "1")
    page = new.load("p001")
    target = next(b for b in page.blocks if b.source_text == "おはよう、ユキ！")
    target.translation = "Good morning, Yuki!"
    target.id = "b09"  # ids move between runs; the match is by box
    new.save(page)

    result = compare_runs(old.root, new.root, watch=["p002"])
    assert result["summary"]["old"]["pages"] == 2 and result["summary"]["new"]["closed"]
    assert [(r["page"], r["old_id"], r["new_id"]) for r in result["changed"]] == [
        ("p001", "b01", "b09")
    ]
    assert result["changed"][0]["new"] == "Good morning, Yuki!"
    assert {r["page"] for r in result["watched"]} == {"p002"}
    text = to_markdown(result)
    assert "## Lines that changed (1)" in text and "| tickets |" in text

    assert main(["compare", str(old.root), str(new.root), "--watch", "p001/b09"]) == 0
    out = capsys.readouterr().out
    assert "1 line(s) changed" in out and (new.root / "compare.md").exists()
    assert main(["compare", str(old.root / "nope"), str(new.root)]) == 1
