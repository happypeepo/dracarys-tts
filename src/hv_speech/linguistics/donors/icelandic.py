"""Rule-based grapheme-to-phoneme conversion for Icelandic.

Icelandic is a primary donor for High Valyrian's voiceless rhotic (r̥ from hr), voiced velar
fricative (ɣ from intervocalic/post-vocalic g), dental fricative (θ from þ), and voiceless
sonorants (l̥, n̥, m̥). Every emitted symbol belongs to tokenizer.SHARED_SYMBOLS.
"""

import re
import unicodedata

from ..g2p import GLIDE, LENGTH, STRESS
from ..text import PAUSES
from ..tokenizer import SPACE

_REWRITE = str.maketrans({"–": "—", "―": "—", "‑": "-", "\u00a0": " ", "\u00ad": None})
_DROP = re.compile(r"[\"“”„«»'‘’()\[\]*_]")

# Digraph diphthongs checked before single vowels.
_DIPHTHONGS: dict[str, tuple[str, ...]] = {
    "au": ("œ", "i" + GLIDE),
    "ei": ("e", "i" + GLIDE),
    "ey": ("e", "i" + GLIDE),
}

# Single vowel letters -> nucleus symbols (plus optional onset glide 'j' for é).
_VOWELS: dict[str, tuple[str, ...]] = {
    "á": ("a", "o" + GLIDE),
    "í": ("i",),
    "ý": ("i",),
    "ó": ("o", "u" + GLIDE),
    "ú": ("u",),
    "æ": ("a", "i" + GLIDE),
    "ö": ("œ",),
    "a": ("a",),
    "e": ("ɛ",),
    "i": ("ɪ",),
    "y": ("ɪ",),
    "o": ("ɔ",),
    "u": ("ʏ",),
}
_VOWEL_LETTERS = frozenset(_VOWELS) | {"é"}

_VOICELESS_SONORANTS: dict[str, str] = {
    "hr": "r̥",
    "hl": "l̥",
    "hn": "n̥",
    "hm": "m̥",
}

_SIMPLE_CONSONANTS: dict[str, tuple[str, ...]] = {
    "b": ("b",),
    "c": ("k",),
    "d": ("d",),
    "ð": ("ð",),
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
    "s": ("s",),
    "t": ("t",),
    "v": ("v",),
    "w": ("v",),
    "x": ("k", "s"),
    "z": ("s",),
    "þ": ("θ",),
}

# Clusters that leave a preceding stressed vowel long (Icelandic lengthening clusters).
_LENGTHENING_FIRST = frozenset({"p", "t", "k", "s"})
_LENGTHENING_SECOND = frozenset({"j", "v", "r"})


def _normalize(text: str) -> str:
    text = _DROP.sub(" ", text.translate(_REWRITE)).replace("...", "…")
    text = unicodedata.normalize("NFC", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def _phonemize_word(word: str) -> list[str]:
    # Units are ("V", syms) or ("C", syms).
    units: list[tuple[str, tuple[str, ...]]] = []
    i = 0
    n = len(word)
    while i < n:
        pair = word[i : i + 2]

        # Word-initial voiceless sonorants (hr, hl, hn, hm) and palatal hj -> ç, hv -> kʰv.
        if i == 0 and pair in _VOICELESS_SONORANTS:
            units.append(("C", (_VOICELESS_SONORANTS[pair],)))
            i += 2
            continue
        if i == 0 and pair == "hj":
            units.append(("C", ("ç",)))
            i += 2
            continue
        if i == 0 and pair == "hv":
            units.append(("C", ("k", "ʰ")))
            units.append(("C", ("v",)))
            i += 2
            continue

        # Doubled ll -> pre-stopped voiceless lateral t + l̥.
        # shortcut: loanwords/compounds where ll is geminate lː are approximated as t l̥.
        if pair == "ll":
            units.append(("C", ("t",)))
            units.append(("C", ("l̥",)))
            i += 2
            continue

        # Digraph diphthongs (au, ei, ey).
        if pair in _DIPHTHONGS:
            units.append(("V", _DIPHTHONGS[pair]))
            i += 2
            continue

        ch = word[i]

        # é -> j + ɛ (rising glide onset + vowel nucleus).
        if ch == "é":
            units.append(("C", ("j",)))
            units.append(("V", ("ɛ",)))
            i += 1
            continue

        if ch in _VOWELS:
            units.append(("V", _VOWELS[ch]))
            i += 1
            continue

        # Word-initial aspirated voiceless stops p, t, k -> pʰ, tʰ, kʰ.
        if i == 0 and ch in {"p", "t", "k"} and word[i + 1 : i + 2] != ch:
            units.append(("C", (ch, "ʰ")))
            i += 1
            continue

        # Post-vocalic / intervocalic single g -> ɣ (not doubled gg, not after n).
        if ch == "g" and i > 0:
            prev_ch = word[i - 1]
            nxt_ch = word[i + 1 : i + 2]
            if (
                prev_ch in _VOWEL_LETTERS
                and nxt_ch != "g"
                and nxt_ch in (*_VOWEL_LETTERS, "r", "l", "ð", "")
            ):
                units.append(("C", ("ɣ",)))
                i += 1
                continue

        # Intervocalic or word-final post-vocalic single f -> v (e.g. hafa, líf).
        if ch == "f" and i > 0:
            prev_ch = word[i - 1]
            nxt_ch = word[i + 1 : i + 2]
            if prev_ch in _VOWEL_LETTERS and nxt_ch in (*_VOWEL_LETTERS, ""):
                units.append(("C", ("v",)))
                i += 1
                continue

        if ch in _SIMPLE_CONSONANTS:
            # Split x -> k, s into two consonant units so vowel length sees a cluster.
            for sym in _SIMPLE_CONSONANTS[ch]:
                units.append(("C", (sym,)))
            i += 1
            continue

        if ch.isdigit():
            raise ValueError(f"Icelandic digit {ch!r} in {word!r}: write numerals out in words")
        raise ValueError(f"unsupported Icelandic character {ch!r} (U+{ord(ch):04X}) in {word!r}")

    # Nasal assimilation: n -> ŋ before velar stops k, g.
    for idx in range(len(units) - 1):
        kind, syms = units[idx]
        nxt_kind, nxt_syms = units[idx + 1]
        if kind == "C" and syms == ("n",) and nxt_kind == "C" and nxt_syms[0] in {"k", "g"}:
            units[idx] = ("C", ("ŋ",))

    # Fixed initial stress (syllable 1) and complementary vowel length on the first vowel.
    vowel_indices = [idx for idx, (kind, _) in enumerate(units) if kind == "V"]
    if vowel_indices:
        first_v = vowel_indices[0]
        # Count consonant units following the first vowel before the next vowel or word end.
        end_c = vowel_indices[1] if len(vowel_indices) > 1 else len(units)
        following = units[first_v + 1 : end_c]
        is_long = len(following) <= 1 or (
            len(following) == 2
            and following[0][1][0] in _LENGTHENING_FIRST
            and following[1][1][0] in _LENGTHENING_SECOND
            and end_c < len(units)
        )
        if is_long:
            units[first_v] = ("V", (*units[first_v][1], LENGTH))

    stress_idx = vowel_indices[0] if len(vowel_indices) > 1 else None

    out: list[str] = []
    prev_consonant: str | None = None
    for idx, (kind, syms) in enumerate(units):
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
            prev_consonant = syms[-1]
    return out


def phonemize_icelandic(text: str) -> list[str]:
    """Transcribe Icelandic text into tokenizer.SHARED_SYMBOLS tokens."""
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
