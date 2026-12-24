"""One module per scanlation role. Each exposes plain functions that take `Deps`."""

from . import cleaner, director, page_reader, proofreader, qc, raw_prep, translator, typesetter

__all__ = [
    "cleaner",
    "director",
    "page_reader",
    "proofreader",
    "qc",
    "raw_prep",
    "translator",
    "typesetter",
]
