"""Shared fixtures. Everything here runs without a GPU, a model server or the network."""

from __future__ import annotations

from pathlib import Path

import pytest

from scanlation.config import Config, fake_config
from scanlation.demo import demo_router, write_sample_chapter
from scanlation.deps import Deps, build_deps
from scanlation.router import FakeRouter

SERIES = "Test Series"


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    return fake_config(str(tmp_path / "work"))


@pytest.fixture
def raws(tmp_path: Path) -> Path:
    return write_sample_chapter(tmp_path / "raws")


@pytest.fixture
def router() -> FakeRouter:
    return demo_router()


@pytest.fixture
def deps(cfg: Config, router: FakeRouter):
    d = build_deps(cfg, SERIES, "1", router=router)
    yield d
    d.close()


def make_deps(cfg: Config, router: FakeRouter, chapter: str = "1") -> Deps:
    return build_deps(cfg, SERIES, chapter, router=router)
