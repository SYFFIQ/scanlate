"""Manhwa (planned): the Korean honorific policy lives in the profile's style guide, which a
new series starts from and the translator sees with every page; the Korean prompt note only
points to it. No GPU."""

from __future__ import annotations

from scanlation import prompts
from scanlation.config import Config
from scanlation.deps import build_deps
from scanlation.modes import RETIRED_STYLE_GUIDES, get_mode

from .conftest import SERIES


def test_the_policy_is_in_the_manhwa_style_guide():
    guide = get_mode("manhwa").style_guide
    for term in ("hyung", "oppa", "noona", "unnie", "sunbae", "-ssi", "-nim"):
        assert term in guide["honorifics"], term
    assert "same way every time" in guide["honorifics"]
    assert "banmal" in guide["speech_levels"] and "jondaetmal" in guide["speech_levels"]
    assert guide["target_language"] == "English only"


def test_the_korean_note_points_to_the_style_guide():
    note = prompts.SOURCE_NOTES["ko"]
    assert "STYLE GUIDE" in note and "FORMS OF ADDRESS" in note
    assert "unnie" not in note and "-ssi" not in note  # the policy itself is in the guide
    assert "ㅋㅋ" in note  # language notes stay in the prompt


def test_a_new_manhwa_series_gets_the_policy_and_an_old_one_moves_to_it(cfg: Config):
    cfg.mode = "manhwa"
    cfg.pipeline.source_lang = "ko"
    guide = get_mode("manhwa").style_guide
    deps = build_deps(cfg, SERIES, "1")
    try:
        assert deps.memory.style_guide() == guide
        deps.memory.set_style_guide(RETIRED_STYLE_GUIDES["manhwa"][0])  # the guide before 4 Dec
    finally:
        deps.close()
    deps = build_deps(cfg, SERIES, "2")
    try:
        assert deps.memory.style_guide() == guide
        context = deps.memory.retrieve("형, 기다려!", chapter="2").render(2500)
        assert "STYLE GUIDE" in context and "hyung" in context  # what the translator sees
    finally:
        deps.close()


def test_manhwa_profile_enables_stitching_lama_and_sentence_case_d53():
    from scanlation.modes import apply_mode

    resolved = apply_mode(Config(), get_mode("manhwa"))
    assert resolved.vision.stitch_strips is True
    assert resolved.vision.split_tall_pages is True
    assert resolved.vision.inpainter == "lama"
    assert resolved.vision.flat_std_threshold < 12.0
    assert resolved.typeset.uppercase is False


def test_stitch_and_split_rejoins_a_bubble_cut_across_two_slices_d53():
    from PIL import Image, ImageDraw

    from scanlation.agents.raw_prep import stitch_and_split

    # Build a 400x1200 strip with a dark speech bubble straddling y=600 (where the raw
    # webtoon was sliced in half at 600 px) and clean white gutters at y=400..520 and y=700..820.
    strip = Image.new("RGB", (400, 1200), "white")
    draw = ImageDraw.Draw(strip)
    draw.rectangle((40, 100, 360, 390), fill=(30, 30, 30))  # upper panel
    # Bubble + text straddling y=600 (from y=530 to y=680):
    draw.ellipse((100, 530, 300, 680), fill="white", outline="black", width=4)
    draw.rectangle((140, 580, 260, 630), fill="black")
    draw.rectangle((40, 840, 360, 1140), fill=(50, 50, 50))  # lower panel

    slice1 = strip.crop((0, 0, 400, 600))
    slice2 = strip.crop((0, 600, 400, 1200))

    pages = stitch_and_split([slice1, slice2], target=500, min_gutter=12)
    assert len(pages) >= 2
    assert sum(p.height for p in pages) == 1200
    # The first cut must land inside a blank white gutter (either 400..520 or 700..820),
    # never inside the bubble (530..680).
    cut_y = pages[0].height
    assert (400 <= cut_y <= 520) or (700 <= cut_y <= 820), f"cut landed at {cut_y}"


def test_stitch_and_split_flushes_on_width_change_and_runs_in_raw_prep_d53(cfg: Config, tmp_path):
    from PIL import Image, ImageDraw

    from scanlation.agents import raw_prep

    raws_dir = tmp_path / "webtoon"
    raws_dir.mkdir()
    # Cover page (wider) followed by two equal-width webtoon slices with a bubble across the seam.
    Image.new("RGB", (800, 600), "white").save(raws_dir / "001.png")
    strip = Image.new("RGB", (400, 1200), "white")
    draw = ImageDraw.Draw(strip)
    draw.rectangle((50, 50, 350, 380), fill=(20, 20, 20))
    draw.ellipse((120, 540, 280, 660), outline="black", width=4)
    draw.rectangle((50, 820, 350, 1150), fill=(20, 20, 20))
    strip.crop((0, 0, 400, 600)).save(raws_dir / "002.png")
    strip.crop((0, 600, 400, 1200)).save(raws_dir / "003.png")

    cfg.vision.stitch_strips = True
    cfg.vision.split_tall_pages = True
    cfg.vision.split_target_height = 500
    deps = build_deps(cfg, SERIES, "1")
    try:
        ids = raw_prep.run(deps, raws_dir)
        assert len(ids) >= 3
        first = Image.open(deps.ws.image_path("raw", ids[0]))
        second = Image.open(deps.ws.image_path("raw", ids[1]))
        assert first.size == (800, 600)
        assert second.width == 400
        assert (390 <= second.height <= 530) or (670 <= second.height <= 810)
    finally:
        deps.close()
