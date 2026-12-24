"""Phase 4: lettering inside the real bubble outline, upscaling in raw prep, and the
diffusion inpainter (with a stand-in pipeline)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from scanlation.agents import raw_prep, typesetter
from scanlation.agents.typesetter import Shape, bubble_shape, fit_text, inside_shape
from scanlation.config import Config
from scanlation.demo import demo_router
from scanlation.deps import Deps
from scanlation.graph import run_chapter
from scanlation.schema import BBox, PageScript, TextBlock
from scanlation.vision.inpaint import DiffusionInpainter, is_grey, mask_regions, model_size
from scanlation.vision.upscale import LanczosUpscaler, run_tiled, target_size, tile_starts

from .conftest import SERIES, make_deps

# ---- bubble outline ----------------------------------------------------------------------


def toned_page(size: tuple[int, int] = (600, 500)) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    """Grey screentone background, so a bubble's white interior has a clear edge."""
    image = Image.new("RGB", size, (150, 150, 150))
    draw = ImageDraw.Draw(image)
    for y in range(0, size[1], 8):
        for x in range(0, size[0], 8):
            draw.point((x, y), fill=(90, 90, 90))
    return image, draw


def block_in(bubble: BBox, text: BBox, flat: bool | None = True) -> TextBlock:
    return TextBlock(
        id="b01", bbox=text, bubble=bubble, translation="x", flat_background=flat, kind="narration"
    )


def test_shape_of_a_rounded_caption_box():
    image, draw = toned_page()
    draw.rounded_rectangle((100, 100, 500, 220), radius=20, fill="white", outline="black", width=3)
    bubble = BBox(x1=100, y1=100, x2=501, y2=221)
    shape = bubble_shape(np.array(image), block_in(bubble, BBox(x1=200, y1=140, x2=400, y2=180)))
    assert shape is not None
    box = shape.box
    assert 100 < box.x1 < 130 and 470 < box.x2 < 501  # inside the outline, minus the margin
    assert 100 < box.y1 < 130 and 190 < box.y2 < 221
    assert shape.centre == pytest.approx((300.5, 160.5), abs=3)


def test_a_tail_does_not_pull_the_text_off_centre():
    image, draw = toned_page()
    draw.polygon([(330, 230), (380, 230), (430, 330)], fill="white", outline="black")
    draw.ellipse((150, 60, 450, 260), fill="white", outline="black", width=3)
    bubble = BBox(x1=150, y1=60, x2=451, y2=331)  # the detector's box includes the tail
    shape = bubble_shape(np.array(image), block_in(bubble, BBox(x1=250, y1=130, x2=350, y2=190)))
    assert shape is not None
    assert shape.centre[1] == pytest.approx(160, abs=8)  # the ellipse's centre, not the box's
    assert shape.centre[1] < (bubble.y1 + bubble.y2) / 2 - 25


def test_borderless_text_on_a_white_page_is_not_traced():
    image = Image.new("RGB", (400, 300), "white")
    bubble = BBox(x1=100, y1=100, x2=300, y2=200)
    assert (
        bubble_shape(np.array(image), block_in(bubble, BBox(x1=150, y1=130, x2=250, y2=170)))
        is None
    )


def test_d32_a_bubble_cut_by_its_box_keeps_the_text_off_the_crop_edge():
    # D32 (run 7): the detector's box cut into the bubble, so the traced interior reached
    # the crop edge; the edge kept no margin and the text centre landed on it, so even
    # "..." overflowed at the smallest size.
    image, draw = toned_page()
    draw.ellipse((100, 60, 300, 440), fill="white", outline="black", width=3)
    bubble = BBox(x1=170, y1=60, x2=301, y2=441)  # starts inside the ellipse
    shape = bubble_shape(np.array(image), block_in(bubble, BBox(x1=200, y1=200, x2=260, y2=300)))
    assert shape is not None
    margin = round(0.06 * min(bubble.w, bubble.h))
    assert shape.centre[0] - bubble.x1 >= margin  # not on the crop edge
    assert not shape.mask[:, :margin].any()  # the crop edge counts as the bubble's edge
    font = typesetter.font_path_for(Config().typeset, "dialogue")
    fit = fit_text("...", shape.box.w, shape.box.h, font, 14, 36, 1.1, shape=shape)
    assert not fit.overflow and fit.size > 14


def test_d32_typesetter_falls_back_to_the_ellipse_when_the_trace_cannot_fit(
    deps: Deps, monkeypatch: pytest.MonkeyPatch
):
    image, draw = toned_page()
    draw.rounded_rectangle((100, 100, 500, 220), radius=20, fill="white", outline="black", width=3)
    block = block_in(BBox(x1=100, y1=100, x2=501, y2=221), BBox(x1=200, y1=140, x2=400, y2=180))
    block.translation = "Meanwhile, at the station"
    monkeypatch.setattr(typesetter, "inside_shape", lambda *args: False)  # a trace nothing fits
    render = typeset_one(deps, image, block).render
    assert render is not None
    assert render.outline == "ellipse" and not render.overflow


def test_inside_shape_respects_holes():
    mask = np.ones((60, 200), dtype=bool)
    shape = Shape(mask, (0, 0), (100, 30))
    assert inside_shape([150.0], 20, shape)
    assert not inside_shape([210.0], 20, shape)  # wider than the shape
    mask[25:35, 95:105] = False  # something in the middle
    assert not inside_shape([150.0], 20, shape)


def test_a_box_shaped_bubble_takes_larger_text_than_an_ellipse():
    image, draw = toned_page()
    draw.rectangle((100, 100, 500, 220), fill="white", outline="black", width=3)
    bubble = BBox(x1=100, y1=100, x2=501, y2=221)
    shape = bubble_shape(np.array(image), block_in(bubble, BBox(x1=200, y1=140, x2=400, y2=180)))
    assert shape is not None
    text = "THE NEXT MORNING, AT THE STATION"
    font = typesetter.font_path_for(Config().typeset, "narration")
    traced = fit_text(text, shape.box.w, shape.box.h, font, 10, 40, 1.1, shape=shape)
    inner = bubble.shrink(0.78)
    ellipse = fit_text(
        text, inner.w, inner.h, font, 10, 40, 1.1, ellipse=(bubble.w / 2, bubble.h / 2)
    )
    assert traced.size > ellipse.size and not traced.overflow


def typeset_one(deps: Deps, image: Image.Image, block: TextBlock) -> TextBlock:
    path = deps.ws.image_path("clean", "p001")
    image.save(path)
    rel = deps.ws.rel(path)
    page = PageScript(
        page_id="p001",
        series=SERIES,
        chapter="1",
        index=0,
        width=image.width,
        height=image.height,
        images={"raw": rel, "clean": rel},
        blocks=[block],
    )
    page = typesetter.typeset_page(deps, page)
    assert page.blocks[0].render is not None
    return page.blocks[0]


def test_typesetter_uses_the_traced_outline_and_falls_back(deps: Deps):
    image, draw = toned_page()
    draw.rounded_rectangle((100, 100, 500, 220), radius=20, fill="white", outline="black", width=3)
    bubble, text = BBox(x1=100, y1=100, x2=501, y2=221), BBox(x1=200, y1=140, x2=400, y2=180)
    block = block_in(bubble, text)
    block.translation = "Meanwhile, at the station"
    rendered = typeset_one(deps, image, block)
    assert rendered.render is not None and rendered.render.outline == "mask"

    on_art = block_in(bubble, text, flat=False)  # the cleaner inpainted it: no clean fill
    on_art.translation = "Meanwhile"
    assert typeset_one(deps, image, on_art).render.outline == "ellipse"  # type: ignore[union-attr]

    deps.cfg.typeset.bubble_shape = "ellipse"
    assert typeset_one(deps, image, block).render.outline == "ellipse"  # type: ignore[union-attr]

    free = TextBlock(id="b02", bbox=text, translation="Bang", kind="sfx")
    assert typeset_one(deps, image, free).render.outline == "box"  # type: ignore[union-attr]


def test_demo_run_letters_every_bubble_to_its_outline(cfg: Config, raws: Path):
    deps = make_deps(cfg, demo_router())
    try:
        result = run_chapter(cfg, SERIES, "1", str(raws), deps=deps)
        assert not result.waiting
        outlines = {b.render.outline for p in deps.ws.pages() for b in p.blocks if b.render}
        assert outlines == {"mask"}
    finally:
        deps.close()


# ---- upscaling ---------------------------------------------------------------------------


def test_target_size():
    assert target_size((690, 2000), 1000, 4.0) == (1000, 2899)
    assert target_size((1200, 1700), 1000, 4.0) == (1200, 1700)  # wide enough already
    assert target_size((100, 150), 1000, 4.0) == (400, 600)  # capped at 4x


def test_tile_starts_cover_the_whole_length():
    assert tile_starts(300, 384, 32) == [0]
    starts = tile_starts(1000, 384, 32)
    assert starts[0] == 0 and starts[-1] == 1000 - 384
    assert all(b - a <= 384 - 32 for a, b in zip(starts, starts[1:], strict=False))


def test_tiled_upscale_matches_a_single_pass():
    rng = np.random.default_rng(0)
    array = rng.random((70, 95, 3), dtype=np.float32)

    def nearest_2x(patch: np.ndarray) -> np.ndarray:
        return patch.repeat(2, axis=0).repeat(2, axis=1)

    tiled = run_tiled(nearest_2x, array, 2, tile=32, overlap=8, to_tensor=lambda p: p)
    np.testing.assert_array_equal(tiled, nearest_2x(array))


def test_lanczos_upscaler_hits_the_exact_size():
    out = LanczosUpscaler().upscale(Image.new("L", (300, 400), 128), (450, 600))
    assert out.size == (450, 600) and out.mode == "RGB"


def test_raw_prep_upscales_small_pages_and_their_truth(cfg: Config, raws: Path):
    cfg.vision.upscale = "lanczos"
    cfg.vision.upscale_min_width = 1350  # demo pages are 900 wide: 1.5x
    deps = make_deps(cfg, demo_router())
    try:
        assert raw_prep.run(deps, raws) == ["p001", "p002"]
        raw = deps.ws.image_path("raw", "p001")
        assert Image.open(raw).size == (1350, 1920)
        truth = json.loads(raw.with_suffix(".truth.json").read_text("utf-8"))
        original = json.loads((raws / "001.truth.json").read_text("utf-8"))
        assert truth[0]["bbox"]["x2"] == round(original[0]["bbox"]["x2"] * 1.5)
        assert truth[0]["text"] == original[0]["text"]
    finally:
        deps.close()


def test_upscaled_chapter_reads_the_same_lines(cfg: Config, raws: Path):
    cfg.vision.upscale = "lanczos"
    cfg.vision.upscale_min_width = 1350
    deps = make_deps(cfg, demo_router())
    try:
        result = run_chapter(cfg, SERIES, "1", str(raws), deps=deps)
        assert not result.waiting and result.report is not None
        assert result.report["blocks"] == 8
        assert deps.ws.load("p001").width == 1350
        assert deps._upscaler is None  # released after raw prep
    finally:
        deps.close()


def test_no_upscaler_by_default(deps: Deps):
    assert deps.cfg.vision.upscale == "none" and deps.upscaler is None


@pytest.fixture
def fake_spandrel(monkeypatch: pytest.MonkeyPatch):
    torch = pytest.importorskip("torch")

    class Descriptor:
        scale = 2

        def eval(self) -> Descriptor:
            return self

        def __call__(self, tensor: Any) -> Any:
            return torch.nn.functional.interpolate(tensor, scale_factor=2, mode="nearest")

    class Loader:
        def __init__(self, device: str = "cpu"):
            self.device = device

        def load_from_file(self, path: str) -> Descriptor:
            return Descriptor()

    module = types.ModuleType("spandrel")
    module.ModelLoader = Loader  # type: ignore[attr-defined]
    module.ImageModelDescriptor = Descriptor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "spandrel", module)


def test_esrgan_upscaler_with_a_stand_in_model(fake_spandrel: None, tmp_path: Path):
    from scanlation.vision.upscale import EsrganUpscaler

    weights = tmp_path / "x2.pth"
    weights.write_bytes(b"")
    upscaler = EsrganUpscaler(weights, device="cpu", tile=64, overlap=16)
    out = upscaler.upscale(Image.new("RGB", (100, 90), (200, 10, 10)), (300, 270))
    assert out.size == (300, 270) and out.getpixel((150, 135)) == (200, 10, 10)


# ---- diffusion inpainter -----------------------------------------------------------------


def test_model_size_is_512_and_multiples_of_8():
    assert model_size(300, 200) == (512, 344)
    assert model_size(100, 800) == (64, 512)


def test_mask_regions_joins_near_pixels_only():
    mask = np.zeros((400, 400), dtype=np.uint8)
    mask[50:60, 50:60] = 1
    mask[50:60, 66:70] = 1  # 6 px away: same region
    mask[300:320, 300:330] = 1
    regions = list(mask_regions(mask, context=20))
    assert len(regions) == 2
    assert regions[0][0] <= 50 - 20 and regions[0][2] >= 70 + 20


def test_is_grey():
    assert is_grey(np.full((10, 10, 3), 120, dtype=np.uint8))
    assert not is_grey(np.dstack([np.full((10, 10), v, dtype=np.uint8) for v in (200, 20, 20)]))


class FakePipe:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        red = Image.new("RGB", (kwargs["width"], kwargs["height"]), (220, 30, 30))
        return types.SimpleNamespace(images=[red])


def test_diffusion_inpainter_pastes_only_masked_pixels():
    pipe = FakePipe()
    inpainter = DiffusionInpainter(prompt="manga art", negative_prompt="text", pipe=pipe)
    page = np.full((300, 400, 3), 100, dtype=np.uint8)
    mask = np.zeros((300, 400), dtype=np.uint8)
    mask[100:140, 150:250] = 255
    out = inpainter.inpaint(page, mask)
    call = pipe.calls[0]
    assert call["prompt"] == "manga art" and call["negative_prompt"] == "text"
    assert call["width"] % 8 == 0 and call["height"] % 8 == 0
    assert max(call["width"], call["height"]) == 512
    assert call["image"].size == call["mask_image"].size == (call["width"], call["height"])
    inside, outside = out[120, 200], out[20, 20]
    assert tuple(outside) == (100, 100, 100)  # untouched
    assert inside[0] == inside[1] == inside[2] != 100  # redrawn, and grey on a grey page
    assert len(pipe.calls) == 1


def test_diffusion_keeps_colour_on_colour_pages():
    pipe = FakePipe()
    page = np.zeros((200, 200, 3), dtype=np.uint8)
    page[..., 2] = 200  # blue
    mask = np.zeros((200, 200), dtype=np.uint8)
    mask[80:120, 80:120] = 1
    out = DiffusionInpainter(pipe=pipe).inpaint(page, mask)
    assert tuple(out[100, 100]) == (220, 30, 30)
    assert DiffusionInpainter(pipe=pipe).inpaint(page, np.zeros_like(mask)).tobytes() == (
        page.tobytes()
    )


def test_cleaner_can_use_the_diffusion_inpainter(cfg: Config, raws: Path):
    from scanlation.agents import cleaner, page_reader

    pipe = FakePipe()
    deps = make_deps(cfg, demo_router())
    deps._inpainter = DiffusionInpainter(pipe=pipe)
    try:
        ids = raw_prep.run(deps, raws)
        page_reader.run(deps, ids)
        page = deps.ws.load("p001")
        page.blocks[0].mask_full = True
        page.blocks[0].flat_background = False
        deps.ws.save(page)
        # force the region through the inpainter: treat the bubble as art
        deps.cfg.vision.flat_std_threshold = -1
        cleaner.clean_page(deps, page)
        assert pipe.calls  # the cleaner sent the text regions to the diffusion model
    finally:
        deps.close()
