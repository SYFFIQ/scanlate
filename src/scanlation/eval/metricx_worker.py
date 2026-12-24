"""MetricX-24's own predict script, run with the tools venv's Python behind one shim (D50).

`eval/neural.py` starts this file from the MetricX clone's folder (google-research/metricx)
instead of `python -m metricx24.predict`, with the same arguments. It imports nothing from
`scanlation`: the tools venv need not have the project.

D50 (4 Dec, on the 3080): the predict script hands its dataset to transformers' Trainer
with `set_format("torch")`. `datasets` 3.x then imports `torchvision.io.VideoReader` when
torchvision is loaded, and torchvision 0.26 no longer has it, so every MetricX run failed.
`datasets` 4 would not, but it needs numpy 2, and unbabel-comet (xCOMET) needs numpy below
2; torchvision stays for Magi v2. `datasets` only checks whether a value is a VideoReader,
so an empty stand-in class is enough.

Then MetricX's model failed in mT5's attention ("size of tensor a (24) must match ... (23)"):
its forward runs the decoder with `use_cache` from the config (on), and with transformers
4.57 the cache makes the cross-attention one position longer than the encoder's mask. The
decoder runs one step only, so there is nothing to cache: the worker turns it off, which
cannot change a score.

Usage: python metricx_worker.py --tokenizer google/mt5-xl --model_name_or_path ...
       (every argument goes to metricx24.predict as it is)
"""

from __future__ import annotations

import functools
import os
import runpy
import sys


def shim_torchvision() -> bool:
    """Give torchvision.io a stand-in VideoReader when it has none. True when added."""
    try:
        import torchvision.io as tv_io
    except ImportError:
        return False
    if hasattr(tv_io, "VideoReader"):
        return False

    class VideoReader:  # never made: datasets only asks isinstance(value, VideoReader)
        pass

    tv_io.VideoReader = VideoReader  # type: ignore[attr-defined]
    return True


def no_decoder_cache() -> bool:
    """Make MetricX's regression model run without the decoder cache. True when patched."""
    try:
        from metricx24 import models  # type: ignore[import-not-found]
    except ImportError:
        return False
    forward = models.MT5ForRegression.forward
    if getattr(forward, "no_cache", False):
        return False

    # wraps keeps forward's signature: the Trainer reads it to pick the dataset's columns
    @functools.wraps(forward)
    def forward_without_cache(self, *args, **kwargs):  # noqa: ANN001, ANN202
        kwargs["use_cache"] = False
        return forward(self, *args, **kwargs)

    forward_without_cache.no_cache = True  # type: ignore[attr-defined]
    models.MT5ForRegression.forward = forward_without_cache
    return True


def main() -> None:
    sys.path.insert(0, os.getcwd())  # the MetricX clone, where metricx24 lives
    shim_torchvision()
    no_decoder_cache()
    runpy.run_module("metricx24.predict", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
