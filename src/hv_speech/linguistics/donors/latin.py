"""Rule-based grapheme-to-phoneme conversion for macronized Classical Latin.

Classical Latin shares High Valyrian's vowel inventory (a, e, i, o, u, y), contrastive vowel
length (macrons -> ː), geminate consonants, and weight-sensitive penultimate/antepenultimate
stress. Every emitted symbol belongs to tokenizer.SHARED_SYMBOLS.
"""

import re
import unicodedata
from dataclasses import dataclass

from ..g2p import GLIDE, LENGTH, STRESS
from ..text import PAUSES
from ..tokenizer import SPACE

_REWRITE = str.maketrans({"–": "—", "―": "—", "‑": "-", "\u00a0": " ", "\u00ad": None})
_DROP = re.compile(r"[\"“”„«»'‘’()\[\]*_]")

_MACRON_VOWELS = frozenset("āēīōūȳ")
_SHORT_VOWELS = {
    "a": "a",
    "e": "e",
    "i": "i",
    "o": "o",
    "u": "u",
    "y": "y",
    # Breves occasionally appear in classical teaching texts to mark short vowels explicitly.
    "ă": "a",
    "ĕ": "e",
    "ĭ": "i",
    "ŏ": "o",
    "ŭ": "u",
}
_LONG_VOWELS = {"ā": "a", "ē": "e", "ī": "i", "ō": "o", "ū": "u", "ȳ": "y"}
# Diaeresis forces hiatus (e.g. poëta, aër).
_HIATUS_VOWELS = {"ä": "a", "ë": "e", "ï": "i", "ö": "o", "ü": "u"}

_DIPHTHONGS: dict[str, tuple[str, ...]] = {
    "ae": ("a", "e" + GLIDE),
    "au": ("a", "o" + GLIDE),
    "oe": ("o", "e" + GLIDE),
}

_ASPIRATES: dict[str, tuple[str, ...]] = {
    "ph": ("p", "ʰ"),
    "ch": ("k", "ʰ"),
    "th": ("t", "ʰ"),
}

_SINGLE_CONSONANTS: dict[str, str] = {
    "b": "b",
    "c": "k",
    "d": "d",
    "f": "f",
    "g": "g",
    "h": "h",
    "j": "j",
    "k": "k",
    "l": "l",
    "m": "m",
    "n": "n",
    "p": "p",
    "r": "r",
    "s": "s",
    "t": "t",
    "v": "w",
    "z": "z",
}

# Muta cum liquida: a stop/f plus l or r stays together in the onset and does not close a syllable.
_MUTA = frozenset({"p", "t", "k", "b", "d", "g", "f"})
_LIQUIDA = frozenset({"l", "r"})


@dataclass(frozen=True)
class _Unit:
    is_vowel: bool
    symbols: tuple[str, ...]
    heavy_nucleus: bool = False  # long vowel or diphthong


def has_macrons(text: str) -> bool:
    """Return True if text contains at least one macronized Latin vowel (ā, ē, ī, ō, ū, ȳ)."""
    norm = unicodedata.normalize("NFC", text.lower())
    return any(ch in _MACRON_VOWELS for ch in norm)


def _normalize(text: str) -> str:
    text = _DROP.sub(" ", text.translate(_REWRITE)).replace("...", "…")
    text = unicodedata.normalize("NFC", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def _parse_units(word: str) -> list[_Unit]:
    units: list[_Unit] = []
    i = 0
    n = len(word)
    while i < n:
        ch = word[i]
        pair = word[i : i + 2]

        # Diphthongs ae, au, oe (only when both letters are plain short vowels).
        if pair in _DIPHTHONGS:
            units.append(_Unit(True, _DIPHTHONGS[pair], heavy_nucleus=True))
            i += 2
            continue

        # Labiovelar qu -> single onset unit kw so it does not close a preceding syllable.
        if pair == "qu":
            units.append(_Unit(False, ("k", "w")))
            i += 2
            continue

        # Doubled Greek aspirates (pph, cch, tth) and single aspirates (ph, ch, th).
        if i + 2 < n and word[i] == word[i + 1] and word[i + 1 : i + 3] in _ASPIRATES:
            stop, asp = _ASPIRATES[word[i + 1 : i + 3]]
            units.append(_Unit(False, (stop,)))
            units.append(_Unit(False, (stop, asp)))
            i += 3
            continue
        if pair in _ASPIRATES:
            units.append(_Unit(False, _ASPIRATES[pair]))
            i += 2
            continue

        # Double consonant x -> k + s (two units, making the preceding syllable heavy).
        if ch == "x":
            units.append(_Unit(False, ("k",)))
            units.append(_Unit(False, ("s",)))
            i += 1
            continue

        # Word-initial short 'i' before a non-i vowel is consonantal /j/ (iam, iūstus).
        if (
            i == 0
            and ch == "i"
            and i + 1 < n
            and word[i + 1] in (set(_SHORT_VOWELS) | set(_LONG_VOWELS)) - {"i", "ī", "ĭ"}
        ):
            units.append(_Unit(False, ("j",)))
            i += 1
            continue

        if ch in _LONG_VOWELS:
            units.append(_Unit(True, (_LONG_VOWELS[ch], LENGTH), heavy_nucleus=True))
            i += 1
            continue
        if ch in _SHORT_VOWELS:
            units.append(_Unit(True, (_SHORT_VOWELS[ch],), heavy_nucleus=False))
            i += 1
            continue
        if ch in _HIATUS_VOWELS:
            units.append(_Unit(True, (_HIATUS_VOWELS[ch],), heavy_nucleus=False))
            i += 1
            continue

        if ch in _SINGLE_CONSONANTS:
            units.append(_Unit(False, (_SINGLE_CONSONANTS[ch],)))
            i += 1
            continue

        if ch.isdigit():
            raise ValueError(f"Latin digit {ch!r} in {word!r}: write numerals out in words")
        raise ValueError(f"unsupported Latin character {ch!r} (U+{ord(ch):04X}) in {word!r}")

    # Regressive nasal place assimilation: n -> ŋ before velar stops k, g (including c, qu, x, ch).
    for idx in range(len(units) - 1):
        cur, nxt = units[idx], units[idx + 1]
        if not cur.is_vowel and cur.symbols == ("n",) and not nxt.is_vowel:
            if nxt.symbols[0] in {"k", "g"}:
                units[idx] = _Unit(False, ("ŋ",))
    return units


def _phonemize_word(word: str) -> list[str]:
    units = _parse_units(word)
    vowel_indices = [idx for idx, u in enumerate(units) if u.is_vowel]

    # Classical Latin stress:
    # - 1 syllable: unmarked
    # - 2 syllables: penult (syllable 0)
    # - 3+ syllables: penult if heavy (long vowel, diphthong, or coda consonant), else antepenult.
    stress_v: int | None = None
    if len(vowel_indices) == 2:
        stress_v = vowel_indices[0]
    elif len(vowel_indices) >= 3:
        penult_idx = vowel_indices[-2]
        final_idx = vowel_indices[-1]
        cluster = units[penult_idx + 1 : final_idx]
        # A 2-consonant muta+liquida cluster (e.g. tr, br, pl) forms an onset, leaving penult open.
        if len(cluster) <= 1:
            has_coda = False
        elif (
            len(cluster) == 2
            and cluster[0].symbols[0] in _MUTA
            and cluster[1].symbols == (cluster[1].symbols[0],)
            and cluster[1].symbols[0] in _LIQUIDA
            and cluster[0].symbols != ("k", "w")
        ):
            has_coda = False
        else:
            has_coda = True
        penult_heavy = units[penult_idx].heavy_nucleus or has_coda
        stress_v = penult_idx if penult_heavy else vowel_indices[-3]

    out: list[str] = []
    prev_consonant: str | None = None
    for idx, unit in enumerate(units):
        if unit.is_vowel:
            if idx == stress_v:
                out.append(STRESS)
            out.extend(unit.symbols)
            prev_consonant = None
            continue
        # Collapse identical adjacent consonants into geminate C + ː (also handles cch -> kːʰ).
        if prev_consonant is not None and unit.symbols[0] == prev_consonant:
            if out[-1] != LENGTH:
                out.append(LENGTH)
            out.extend(unit.symbols[1:])
            prev_consonant = unit.symbols[-1] if len(unit.symbols) > 1 else prev_consonant
        else:
            out.extend(unit.symbols)
            prev_consonant = unit.symbols[-1]
    return out


def phonemize_latin(text: str) -> list[str]:
    """Transcribe Classical Latin text into tokenizer.SHARED_SYMBOLS tokens."""
    norm = _normalize(text)
    if not norm:
        return []
    for mark in PAUSES:
        norm = norm.replace(mark, f" {mark} ")
    out: list[str] = []
    for token in norm.replace("-", " ").split():
        if token in PAUSES:
            out.append(token)
        else:
            if out:
                out.append(SPACE)
            out.extend(_phonemize_word(token))
    return out
