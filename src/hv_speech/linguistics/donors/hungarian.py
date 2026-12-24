"""Rule-based grapheme-to-phoneme conversion for Hungarian.

Hungarian is a primary donor for High Valyrian's six long vowels (aː, eː, iː, oː, uː, yː),
palatals (ɲ from ny, ɟ from gy), and geminate consonants. Every emitted symbol belongs to
tokenizer.SHARED_SYMBOLS.
"""

import re
import unicodedata

from ..g2p import LENGTH, STRESS
from ..text import PAUSES
from ..tokenizer import SPACE

_REWRITE = str.maketrans({"–": "—", "―": "—", "‑": "-", "\u00a0": " ", "\u00ad": None})
_DROP = re.compile(r"[\"“”„«»'‘’()\[\]*_]")

# All six High Valyrian long vowels (á, é, í, ó, ú, ű) map directly into HV ids 0..48.
_VOWELS: dict[str, tuple[str, ...]] = {
    "a": ("ɒ",),
    "á": ("a", LENGTH),
    "e": ("ɛ",),
    "é": ("e", LENGTH),
    "i": ("i",),
    "í": ("i", LENGTH),
    "o": ("o",),
    "ó": ("o", LENGTH),
    "ö": ("ø",),
    "ő": ("ø", LENGTH),
    "u": ("u",),
    "ú": ("u", LENGTH),
    "ü": ("y",),
    "ű": ("y", LENGTH),
}

# Longest-first digraphs, trigraphs, and their traditional doubled spellings (ddzs, ccs, ssz, ...).
_MULTI_CONSONANTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ddzs", ("d͡ʒ", LENGTH)),
    ("dzs", ("d͡ʒ",)),
    ("ccs", ("t͡ʃ", LENGTH)),
    ("ddz", ("d͡z", LENGTH)),
    ("ggy", ("ɟ", LENGTH)),
    ("lly", ("j", LENGTH)),
    ("nny", ("ɲ", LENGTH)),
    ("ssz", ("s", LENGTH)),
    ("tty", ("c", LENGTH)),
    ("zzs", ("ʒ", LENGTH)),
    ("cs", ("t͡ʃ",)),
    ("dz", ("d͡z",)),
    ("gy", ("ɟ",)),
    ("ly", ("j",)),
    ("ny", ("ɲ",)),
    ("sz", ("s",)),
    ("ty", ("c",)),
    ("zs", ("ʒ",)),
    ("qu", ("k", "v")),
)

_SINGLE_CONSONANTS: dict[str, tuple[str, ...]] = {
    "b": ("b",),
    "c": ("t͡s",),
    "d": ("d",),
    "f": ("f",),
    "g": ("g",),
    "h": ("h",),
    "j": ("j",),
    "k": ("k",),
    "l": ("l",),
    "m": ("m",),
    "n": ("n",),
    "p": ("p",),
    "q": ("k",),
    "r": ("r",),
    "s": ("ʃ",),
    "t": ("t",),
    "v": ("v",),
    "w": ("v",),
    "x": ("k", "s"),
    "z": ("z",),
}


def _normalize(text: str) -> str:
    text = _DROP.sub(" ", text.translate(_REWRITE)).replace("...", "…")
    text = unicodedata.normalize("NFC", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def _phonemize_word(word: str) -> list[str]:
    # Collect (is_vowel, symbols) units so we can place initial stress and collapse geminates.
    units: list[tuple[bool, tuple[str, ...]]] = []
    i = 0
    while i < len(word):
        ch = word[i]
        if ch in _VOWELS:
            units.append((True, _VOWELS[ch]))
            i += 1
            continue
        matched = False
        for graph, syms in _MULTI_CONSONANTS:
            if word.startswith(graph, i):
                units.append((False, syms))
                i += len(graph)
                matched = True
                break
        if matched:
            continue
        if ch in _SINGLE_CONSONANTS:
            units.append((False, _SINGLE_CONSONANTS[ch]))
            i += 1
            continue
        # Standalone 'y' occurs in traditional Hungarian names (e.g. Ady) as /i/.
        if ch == "y":
            units.append((True, ("i",)))
            i += 1
            continue
        if ch.isdigit():
            raise ValueError(f"Hungarian digit {ch!r} in {word!r}: write numerals out in words")
        raise ValueError(f"unsupported Hungarian character {ch!r} (U+{ord(ch):04X}) in {word!r}")

    # Regressive nasal place assimilation: n -> ŋ before velar stops k, g.
    for idx in range(len(units) - 1):
        is_v, syms = units[idx]
        nxt_is_v, nxt_syms = units[idx + 1]
        if not is_v and syms == ("n",) and not nxt_is_v and nxt_syms[0] in {"k", "g"}:
            units[idx] = (False, ("ŋ",))

    # Hungarian has fixed initial stress; mark the first vowel on multi-syllable words.
    vowel_positions = [idx for idx, (is_v, _) in enumerate(units) if is_v]
    stress_idx = vowel_positions[0] if len(vowel_positions) > 1 else None

    out: list[str] = []
    prev_consonant: str | None = None
    for idx, (is_v, syms) in enumerate(units):
        if is_v:
            if idx == stress_idx:
                out.append(STRESS)
            out.extend(syms)
            prev_consonant = None
            continue
        # Collapse consecutive identical consonants (e.g. tt -> tː, nyny -> ɲː) without double ː.
        if len(syms) == 1 and prev_consonant == syms[0]:
            if out[-1] != LENGTH:
                out.append(LENGTH)
        else:
            out.extend(syms)
            prev_consonant = syms[0] if syms[-1] == LENGTH else syms[-1]
    return out


def phonemize_hungarian(text: str) -> list[str]:
    """Transcribe Hungarian text into tokenizer.SHARED_SYMBOLS tokens."""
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
