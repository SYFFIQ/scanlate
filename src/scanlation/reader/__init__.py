"""The manga reader chain: how the page reader gets from a raw page to trusted source lines.

    detect -> group -> order -> speakers -> OCR -> checks          (read stage, vision models)
                                                  |
                                          flagged reads
                                                  v
                                      OCR fallback (reread stage, after the vision models
                                      unload: the vision LLM reads the flagged crops)
                                                  |
                                       still unreadable -> needs_human (QC ticket for a
                                                           person, never the translator)

Each step has engines in fallback order and a trigger that decides when the next engine
runs:

| Step     | Engines (in order)            | Fallback trigger                                 |
| -------- | ----------------------------- | ------------------------------------------------ |
| detect   | RT-DETR, then Magi v2 texts   | no text found, or a bubble with no text inside   |
| group    | one block per bubble (D1)     | -                                                |
| order    | panels (XY-cut or Magi), rows | no panels found: rows over the whole page        |
| speakers | Magi v2 associations          | -                                                |
| OCR      | manga-ocr / PaddleOCR, VLM    | a check below fails on the first read            |

OCR checks (`checks.py`): empty text (D3), no character of the source script, one
character repeated, and a length far from what the region can hold. A fallback read that
passes the checks, or that agrees with the first read, is trusted.

`agents/page_reader.py` runs the read stage; `fallback.py` is the reread stage.
"""

from __future__ import annotations

from .checks import check_read
from .group import group_regions, merge_group

__all__ = ["check_read", "group_regions", "merge_group"]
