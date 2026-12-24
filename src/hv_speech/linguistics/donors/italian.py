"""Rule-based grapheme-to-phoneme conversion for Italian.

Italian is a primary donor for High Valyrian's palatal lateral (ʎ from gli), palatal nasal
(ɲ from gn), trilled r, and contrastive geminate consonants (tː, lː, sː, ...). Every emitted
symbol belongs to tokenizer.SHARED_SYMBOLS.
"""

import re
import unicodedata

from ..g2p import LENGTH, STRESS
from ..text import PAUSES
from ..tokenizer import SPACE

_REWRITE = str.maketrans({"–": "—", "―": "—", "‑": "-", "\u00a0": " ", "\u00ad": None, "’": "'"})
_DROP = re.compile(r"[\"“”„«»‘()\[\]*_]")

# Map vowels to (symbol, explicitly_stressed). Unaccented e/o stay in HV ids 0..48.
_VOWELS: dict[str, tuple[str, bool]] = {
    "a": ("a", False),
    "à": ("a", True),
    "e": ("e", False),
    "è": ("ɛ", True),
    "é": ("e", True),
    "i": ("i", False),
    "ì": ("i", True),
    "î": ("i", True),
    "o": ("o", False),
    "ò": ("ɔ", True),
    "ó": ("o", True),
    "u": ("u", False),
    "ù": ("u", True),
}

_FRONT = frozenset("eèéiìî")
_BACK_OR_A = frozenset("aàoòóuù")

_SIMPLE_CONSONANTS: dict[str, tuple[str, ...]] = {
    "b": ("b",),
    "d": ("d",),
    "f": ("f",),
    "j": ("j",),
    "k": ("k",),
    "l": ("l",),
    "m": ("m",),
    "n": ("n",),
    "p": ("p",),
    "r": ("r",),
    "s": ("s",),
    "t": ("t",),
    "v": ("v",),
    "w": ("w",),
    "x": ("k", "s"),
    "z": ("t͡s",),
}


def _normalize(text: str) -> str:
    text = _DROP.sub(" ", text.translate(_REWRITE)).replace("...", "…")
    text = unicodedata.normalize("NFC", text.lower())
    # Merge elision apostrophes between letters (l'amico -> lamico, c'è -> cè) and drop others.
    text = re.sub(r"(?<=[^\W\d_])'(?=[^\W\d_])", "", text)
    text = text.replace("'", " ")
    return re.sub(r"\s+", " ", text).strip()


def _phonemize_word(word: str) -> list[str]:
    # Units are ("V", sym, stressed) or ("C", (syms...)).
    units: list[tuple[str, tuple[str, ...], bool]] = []
    i = 0
    n = len(word)
    while i < n:
        ch = word[i]
        # Silent h (ch/gh are handled below).
        if ch == "h":
            i += 1
            continue

        # gli -> ʎ before vowel (graphic i dropped) or word-final (gli -> ʎ i).
        if word.startswith("gli", i):
            nxt = word[i + 3 : i + 4]
            if nxt in _BACK_OR_A or nxt in {"e", "è", "é"}:
                # shortcut: unaccented gli+V treats i as purely graphic; hiatus words need lexicon.
                units.append(("C", ("ʎ",), False))
                i += 3
                continue
            if not nxt or nxt in {"i", "ì"}:
                units.append(("C", ("ʎ",), False))
                units.append(("V", ("i",), False))
                i += 3
                continue

        if word.startswith("gn", i):
            units.append(("C", ("ɲ",), False))
            i += 2
            continue

        # sc + e/i -> ʃ (dropping graphic i before a/o/u).
        if word.startswith("sc", i) and word[i + 2 : i + 3] in _FRONT:
            units.append(("C", ("ʃ",), False))
            if word[i + 2] == "i" and word[i + 3 : i + 4] in _BACK_OR_A:
                i += 3
            else:
                i += 2
            continue

        # Labiovelar cqu -> kːw, qu -> kw.
        if word.startswith("cqu", i):
            units.append(("C", ("k", LENGTH), False))
            units.append(("C", ("w",), False))
            i += 3
            continue
        if word.startswith("qu", i):
            units.append(("C", ("k",), False))
            units.append(("C", ("w",), False))
            i += 2
            continue

        # Velar ch/gh and their doubled forms cch/ggh.
        if word.startswith("cch", i):
            units.append(("C", ("k", LENGTH), False))
            i += 3
            continue
        if word.startswith("ggh", i):
            units.append(("C", ("g", LENGTH), False))
            i += 3
            continue
        if word.startswith("ch", i):
            units.append(("C", ("k",), False))
            i += 2
            continue
        if word.startswith("gh", i):
            units.append(("C", ("g",), False))
            i += 2
            continue

        # Doubled affricates cc/gg before front vowels e/i.
        if word.startswith("cc", i) and word[i + 2 : i + 3] in _FRONT:
            units.append(("C", ("t͡ʃ", LENGTH), False))
            if word[i + 2] == "i" and word[i + 3 : i + 4] in _BACK_OR_A:
                i += 3
            else:
                i += 2
            continue
        if word.startswith("gg", i) and word[i + 2 : i + 3] in _FRONT:
            units.append(("C", ("d͡ʒ", LENGTH), False))
            if word[i + 2] == "i" and word[i + 3 : i + 4] in _BACK_OR_A:
                i += 3
            else:
                i += 2
            continue

        # Single c/g: palatal affricates before e/i, velar stops elsewhere.
        if ch == "c":
            if word[i + 1 : i + 2] in _FRONT:
                units.append(("C", ("t͡ʃ",), False))
                # shortcut: unaccented ci+V drops graphic i; hiatus like farmacia needs a lexicon.
                if word[i + 1] == "i" and word[i + 2 : i + 3] in _BACK_OR_A | {"e", "è", "é"}:
                    i += 2
                else:
                    i += 1
            else:
                units.append(("C", ("k",), False))
                i += 1
            continue
        if ch == "g":
            if word[i + 1 : i + 2] in _FRONT:
                units.append(("C", ("d͡ʒ",), False))
                if word[i + 1] == "i" and word[i + 2 : i + 3] in _BACK_OR_A:
                    i += 2
                else:
                    i += 1
            else:
                units.append(("C", ("g",), False))
                i += 1
            continue

        if ch in _VOWELS:
            sym, stressed = _VOWELS[ch]
            units.append(("V", (sym,), stressed))
            i += 1
            continue

        if ch in _SIMPLE_CONSONANTS:
            # shortcut: z maps uniformly to t͡s; lexical d͡z words (e.g. zero) need a lexicon.
            units.append(("C", _SIMPLE_CONSONANTS[ch], False))
            i += 1
            continue

        if ch == "y":
            units.append(("V", ("i",), False))
            i += 1
            continue

        if ch.isdigit():
            raise ValueError(f"Italian digit {ch!r} in {word!r}: write numerals out in words")
        raise ValueError(f"unsupported Italian character {ch!r} (U+{ord(ch):04X}) in {word!r}")

    # Regressive nasal place assimilation: n -> ŋ before velar stops k, g.
    for idx in range(len(units) - 1):
        kind, syms, _ = units[idx]
        nxt_kind, nxt_syms, _ = units[idx + 1]
        if kind == "C" and syms == ("n",) and nxt_kind == "C" and nxt_syms[0] in {"k", "g"}:
            units[idx] = ("C", ("ŋ",), False)

    # Convert unstressed i/u immediately before another vowel into glides j/w when another
    # syllable exists (e.g. piano -> pjˈano, buono -> bwˈono, più -> pjˈu; mio stays mˈio).
    total_vowels = sum(1 for k, _, _ in units if k == "V")
    for idx in range(len(units) - 1):
        kind, syms, stressed = units[idx]
        nxt_kind, nxt_syms, nxt_stressed = units[idx + 1]
        if kind == "V" and not stressed and nxt_kind == "V":
            if syms == ("i",) and nxt_syms != ("i",) and (total_vowels >= 3 or nxt_stressed):
                units[idx] = ("C", ("j",), False)
                total_vowels -= 1
            elif syms == ("u",) and nxt_syms != ("u",) and (total_vowels >= 3 or nxt_stressed):
                units[idx] = ("C", ("w",), False)
                total_vowels -= 1

    # Stress: explicit accent wins; otherwise default penultimate stress on multi-syllable words.
    vowel_indices = [idx for idx, (k, _, _) in enumerate(units) if k == "V"]
    explicit = [idx for idx in vowel_indices if units[idx][2]]
    if explicit:
        stress_idx: int | None = explicit[-1]
    elif len(vowel_indices) > 1:
        stress_idx = vowel_indices[-2]
    else:
        stress_idx = None

    out: list[str] = []
    prev_consonant: str | None = None
    for idx, (kind, syms, _) in enumerate(units):
        if kind == "V":
            if idx == stress_idx:
                out.append(STRESS)
            out.extend(syms)
            prev_consonant = None
            continue
        if len(syms) == 1 and prev_consonant == syms[0]:
            if out[-1] != LENGTH:
                out.append(LENGTH)
        else:
            out.extend(syms)
            prev_consonant = syms[0] if syms[-1] == LENGTH else syms[-1]
    return out


def phonemize_italian(text: str) -> list[str]:
    """Transcribe Italian text into tokenizer.SHARED_SYMBOLS tokens."""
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
