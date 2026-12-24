"""Text normalization that keeps every distinction High Valyrian spelling makes."""

import re
import unicodedata

ACUTE = "\u0301"  # optional stress mark, e.g. sōvḗs
MACRON = "\u0304"

LETTERS = frozenset("abdefghijklmnñopqrstuvyzāēīōūȳ")
PAUSES = frozenset(".,!?;:—…")

_REWRITE = str.maketrans({"–": "—", "―": "—", "‑": "-", "\u00a0": " ", "\u00ad": None})
_DROP = re.compile(r"[\"“”„«»()\[\]*_]")


class NormalizationError(ValueError):
    """The text has something High Valyrian orthography does not define."""


def _check(text: str) -> None:
    for pos, ch in enumerate(text):
        if ch in LETTERS or ch in PAUSES or ch in " -" + ACUTE:
            continue
        where = f"{ch!r} (U+{ord(ch):04X} {unicodedata.name(ch, 'unnamed')}) at position {pos}"
        if ch.isdigit():
            # Numerals inflect for gender and case, so a digit has no single reading.
            raise NormalizationError(f"digit {where}: write the numeral out in words")
        raise NormalizationError(f"unsupported character {where}")


def normalize(text: str) -> str:
    """Lowercase NFC text with single spaces and canonical punctuation.

    Macrons, ñ and acute stress marks survive. NFKC is avoided on purpose: it rewrites
    characters by compatibility, and we would rather reject those than guess. Unsupported
    characters raise NormalizationError; nothing is silently dropped except quotes,
    brackets and emphasis marks.
    """
    # A space, not nothing: "valar(issa)" is two words.
    text = _DROP.sub(" ", text.translate(_REWRITE)).replace("...", "…")
    # Lowercase first, then split off acutes so ḗ and ē + acute become the same thing.
    text = unicodedata.normalize("NFD", text.lower())
    text = unicodedata.normalize("NFC", text.replace(ACUTE + MACRON, MACRON + ACUTE))
    text = "".join(split_acute(ch) for ch in text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r" ([.,!?;:…])", r"\1", text)
    _check(text)
    if re.search(rf"(^|[^aeiouyāēīōūȳ]){ACUTE}", text):
        raise NormalizationError("an acute accent marks stress and must sit on a vowel")
    return text


def split_acute(ch: str) -> str:
    """ḗ -> ē + combining acute; other characters unchanged."""
    parts = unicodedata.normalize("NFD", ch)
    if ACUTE not in parts:
        return ch
    return unicodedata.normalize("NFC", parts.replace(ACUTE, "")) + ACUTE


def strip_stress(text: str) -> str:
    """Remove acute stress marks, giving standard spelling."""
    return unicodedata.normalize("NFC", unicodedata.normalize("NFD", text).replace(ACUTE, ""))


def strip_diacritics(text: str) -> str:
    """Remove macrons and tildes too. For diacritic-insensitive scoring and leak checks only."""
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))
