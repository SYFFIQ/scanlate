"""Small deterministic text rules, kept in one place so they are easy to test and cite.

Most of them come from the first real chapter run on the RTX 3080 (Test 3, defects D18 to
D22): OCR reads a vertical ellipsis as a colon, punctuation-only bubbles get swapped with
their neighbours, margin text is OCR noise, and the translator proposes interjections and
whole phrases as glossary terms.
"""

from __future__ import annotations

import re
import unicodedata

from .schema import BBox

# ---- scripts -----------------------------------------------------------------------------

SOURCE_SCRIPT_RANGES = {
    "ja": ((0x3040, 0x30FF), (0x4E00, 0x9FFF)),
    "zh": ((0x4E00, 0x9FFF),),
    # syllables, jamo, compatibility jamo (ㅋㅋ, ㅠㅠ), jamo extended A and B
    "ko": (
        (0xAC00, 0xD7AF),
        (0x1100, 0x11FF),
        (0x3130, 0x318F),
        (0xA960, 0xA97F),
        (0xD7B0, 0xD7FF),
    ),
}


# D43: what a model writes when it has no speaker. Run 9 had 4 lines and item 16 (4 Dec)
# 11 lines labelled with the string "null".
NO_SPEAKER = {"null", "none", "nil", "unknown", "n/a", "na", "?", "？", "-", "—", "不明", "なし"}
MAX_SPEAKER_WORDS = 4  # run 9 had a whole sentence as a speaker label


def real_speaker(name: str | None) -> str | None:
    """A model's speaker label, or None when it names nobody (D43)."""
    name = (name or "").strip().strip("\"'")
    if not name or name.lower() in NO_SPEAKER or len(name.split()) > MAX_SPEAKER_WORDS:
        return None
    return name


def has_source_script(text: str, source_lang: str) -> bool:
    ranges = SOURCE_SCRIPT_RANGES.get(source_lang, ())
    return any(lo <= ord(ch) <= hi for ch in text for lo, hi in ranges)


# Comic mode translates between two Latin-script languages (English and Malay), where
# has_source_script finds nothing: a line left in the source language would pass. Common
# function words tell the two apart; a word both languages use is not in either set.
FUNCTION_WORDS: dict[str, frozenset[str]] = {
    "en": frozenset(
        [
            "the",
            "and",
            "is",
            "are",
            "was",
            "were",
            "you",
            "your",
            "i",
            "i'm",
            "it",
            "it's",
            "to",
            "of",
            "in",
            "on",
            "that",
            "this",
            "what",
            "with",
            "for",
            "not",
            "don't",
            "can't",
            "we",
            "he",
            "she",
            "they",
            "have",
            "has",
            "be",
            "my",
            "me",
            "do",
            "did",
            "will",
            "just",
            "there",
            "here",
            "but",
            "if",
            "at",
            "all",
        ]
    ),
    "ms": frozenset(
        [
            "yang",
            "dan",
            "di",
            "ke",
            "dari",
            "tidak",
            "tak",
            "ini",
            "itu",
            "tu",
            "saya",
            "aku",
            "awak",
            "kau",
            "engkau",
            "kamu",
            "dia",
            "kita",
            "kami",
            "mereka",
            "ada",
            "akan",
            "sudah",
            "dah",
            "dengan",
            "untuk",
            "pada",
            "apa",
            "nak",
            "mahu",
            "boleh",
            "lah",
            "pun",
            "je",
            "jangan",
            "kenapa",
            "mana",
            "siapa",
            "bila",
            "sini",
            "sana",
            "juga",
            "lagi",
            "belum",
            "masih",
            "sangat",
            "tapi",
            "kalau",
            "macam",
            "oleh",
            "bagi",
        ]
    ),
}
_LATIN_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")


def latin_words(text: str) -> list[str]:
    return _LATIN_WORD.findall(text.casefold().replace("’", "'"))


def left_in_source_language(source: str, translation: str, source_lang: str, target: str) -> bool:
    """True if a translation between two Latin-script languages still reads as the source
    language: the same words as the source line (three or more: "OK, Ali." can stay as it
    is), or more of the source language's function words than the target's (at least
    two)."""
    if source_lang not in FUNCTION_WORDS or target not in FUNCTION_WORDS or source_lang == target:
        return False
    words = latin_words(translation)
    if len(words) >= 3 and words == latin_words(source):
        return True
    own, theirs = FUNCTION_WORDS[source_lang], FUNCTION_WORDS[target]
    in_source = sum(1 for w in words if w in own and w not in theirs)
    in_target = sum(1 for w in words if w in theirs and w not in own)
    return in_source >= 2 and in_source > in_target


# Small kana and the long-vowel mark carry no meaning of their own: "えぇっ" is one word
# character for the purpose of counting how much a line says.
_LIGHT_KANA = set("ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶー")


def has_words(text: str) -> bool:
    """True if the text has any letter or digit, in any script."""
    return any(ch.isalnum() for ch in text)


def word_chars(text: str) -> int:
    """Letters and digits, not counting small kana and the long-vowel mark."""
    return sum(1 for ch in text if ch.isalnum() and ch not in _LIGHT_KANA)


# ---- OCR clean-up (D21) --------------------------------------------------------------------

_DOT_RUN = re.compile(r"[．.・･‥…]{2,}|‥")
_COLON_RUN = re.compile(r"[：:︰]+")
_TRAILING_COLON = re.compile(r"[：:︰]+(\s*[」』）)〟”»]*)\s*$")
CJK_LANGS = {"ja", "zh"}


def normalize_source(text: str, lang: str, vertical: bool) -> str:
    """Repair how OCR spells an ellipsis in Japanese and Chinese.

    manga-ocr writes "…" as "．．．" and, in vertical text, as "：" or "：：". A colon never
    ends a Japanese line and almost never appears in vertical dialogue, so: dot runs become
    "…"; in vertical text every colon run becomes "…"; elsewhere only a trailing colon does
    (so "Twitter：@name" on a horizontal sign is kept)."""
    if lang not in CJK_LANGS or not text:
        return text
    text = _DOT_RUN.sub("…", text)
    text = _COLON_RUN.sub("…", text) if vertical else _TRAILING_COLON.sub(r"…\1", text)
    return re.sub("…{2,}", "…", text)


_ENDS_IN_ELLIPSIS = re.compile(r"(…|‥|[．.]{2,}|[：:︰])[\s」』）)〟”»]*$")


def tidy_translation(source: str, translation: str) -> str:
    """A translation that ends in a colon where the source trails off gets "..." instead
    (the colon came from an OCR misread of a vertical ellipsis)."""
    text = translation.strip()
    if text.endswith((":", "：")) and _ENDS_IN_ELLIPSIS.search(source.strip()):
        text = text.rstrip(":： ") + "..."
    return text


# ---- punctuation-only lines (D18) ---------------------------------------------------------

_SYMBOL_MAP = str.maketrans(
    {
        "！": "!",
        "？": "?",
        "…": "...",
        "‥": "..",
        "．": ".",
        "。": ".",
        "、": ",",
        "，": ",",
        "～": "~",
        "〜": "~",
        "＊": "*",
        "♪": "♪",
    }
)


def symbol_line(source: str) -> str | None:
    """The finished translation of a line that is only punctuation ("！", "！？", "…"), or
    None if the line has words. Such lines are not sent to the translator: they cannot be
    translated wrongly, and with nothing to translate they were the lines that got swapped
    with a neighbouring bubble."""
    text = "".join(source.split())
    if not text or has_words(text):
        return None
    out = text.translate(_SYMBOL_MAP)
    return re.sub(r"\.{4,}", "...", out)


# ---- text outside the story (D19) ---------------------------------------------------------


def is_margin_text(box: BBox, width: int, height: int, edge: float = 0.03) -> bool:
    """A long thin text strip along the page edge: the magazine's margin text (series
    blurbs, next-issue notes, page titles). It is not part of the story."""
    if box.w <= 0 or box.h <= 0:
        return False
    near_side = box.x1 <= edge * width or box.x2 >= (1 - edge) * width
    near_top_bottom = box.y1 <= edge * height or box.y2 >= (1 - edge) * height
    return (near_side and box.h >= 4 * box.w) or (near_top_bottom and box.w >= 4 * box.h)


# ---- glossary terms (D22) ------------------------------------------------------------------

# Not "・": it joins the parts of a katakana name (ルド・アーネスト).
_TERM_PUNCT = set("．。、，！？!?…‥：:「」『』〝〟“”\"'«»()（）【】〈〉《》～〜")
_PARTICLE_ENDINGS = set("はがをにでもだよねのとへやかぞわさ")
_MAX_TERM_CHARS = 10
# An English pronoun is never a glossary rendering: the fresh rerun stored 貴様 as a name
# translated "You".
_PRONOUNS = {
    "i", "me", "my", "you", "your", "he", "him", "his", "she", "her", "it", "its",
    "we", "us", "our", "they", "them", "their",
}  # fmt: skip


def _is_hiragana(ch: str) -> bool:
    return 0x3040 <= ord(ch) <= 0x309F


def plausible_term(
    term: str, translation: str, source_lang: str = "ja", kind: str = "term"
) -> bool:
    """A glossary term is a name, place, title or special word as written in the source.
    Rejects what the translator proposed in Test 3 that is not one: interjections
    ("なっ．．" => "Natsu..."), sound effects ("カン" => "Kan!"), whole phrases
    ("自分の価値は"), and English words given as the term ("Seiha Ruri").

    `kind` is the entry's type (name, place, term, title). A one-character Japanese or
    Chinese term is kept only as a name (凛 can be a given name): as anything else it is an
    everyday word (the rerun proposed 物 => "things", 魂 => "soul"), and one character
    also matches inside other words (物 in 汚物, 廃棄物)."""
    term, translation = term.strip(), translation.strip()
    if not term or not translation:
        return False
    if source_lang in CJK_LANGS and len(term) < 2 and kind != "name":
        return False
    if source_lang in SOURCE_SCRIPT_RANGES and not has_source_script(term, source_lang):
        return False
    if any(ch in _TERM_PUNCT or ch.isspace() for ch in term):
        return False
    if any(ch in "!?…()（）" for ch in translation):  # "Kan!", "you (insulting)": not a rendering
        return False
    if translation.lower().strip("'\"“”‘’ ") in _PRONOUNS:  # 貴様 => "You" (D27)
        return False
    if len(term) > _MAX_TERM_CHARS:
        return False
    if source_lang == "ja":
        hiragana = sum(1 for ch in term if _is_hiragana(ch))
        if hiragana * 2 >= len(term):  # mostly grammar, not a name
            return False
        if len(term) > 2 and term[-1] in _PARTICLE_ENDINGS:  # a phrase ending in a particle
            return False
    return True


def same_text(a: str, b: str) -> bool:
    """Equal once case, spacing, punctuation and full-width forms ("ＯＫ") are ignored."""

    def key(s: str) -> str:
        return "".join(ch.lower() for ch in unicodedata.normalize("NFKC", s) if ch.isalnum())

    return key(a) == key(b)


# D34: an LLM reviewer's message that ends by clearing the line ("...is a direct and
# accurate rendering. No issue here."). A verdict counts only when no "but"/"however"
# follows it, and not when it is negated ("is not accurate", "doesn't match the source").
_VERDICT = re.compile(
    r"\bno (?:real |actual |other )?(?:issues?|problems?|errors?)\b"
    r"|\bnothing (?:to (?:fix|change|report)|wrong)\b"
    r"|\bnot an issue\b"
    # "is more accurate" praises the suggestion, not the line: comparatives do not count
    r"|\b(?:is|are|seems?|looks?|remains?|reads?)\s+"
    r"(?:(?!not\b|never\b|less\b|hardly\b|more\b|most\b|better\b)\w+\s+){0,4}?"
    r"(?:correct(?:ly)?|accurate(?:ly)?|fine|acceptable|faithful)\b"
    r"|\b(?:translation )?match(?:es)?\s+(?:the\s+)?source\b|\btranslation matches\b"
    r"|\bcorrectly (?:translated|interprets?|reflects?|renders?|conveys?)\b",
    re.IGNORECASE,
)
_CONTRAST = re.compile(r"\b(?:but|however|although|though|yet|except|unfortunately)\b", re.I)
_NEGATED = re.compile(r"(?:\b(?:not|never|no longer)|n't)\s*(?:\w+\s+){0,1}$", re.IGNORECASE)


def says_fine(message: str) -> bool:
    """True when a reviewer's message clears the line it was raised on (D34)."""
    last_verdict = -1
    for found in _VERDICT.finditer(message):
        explicit = found.group(0).lower().startswith(("no ", "nothing", "not an"))
        before = message[max(0, found.start() - 24) : found.start()]
        if explicit or not _NEGATED.search(before):
            last_verdict = found.end()
    if last_verdict < 0:
        return False
    contrasts = [m.start() for m in _CONTRAST.finditer(message)]
    return not contrasts or contrasts[-1] < last_verdict
