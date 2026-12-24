"""Rule-based grapheme-to-phoneme conversion for vocalized Classical Arabic (e.g. ClArTTS).

Classical Arabic is the primary donor for High Valyrian's uvular stop (q from ق), voiced velar
fricative (ɣ from غ), contrastive vowel length (aː, iː, uː), and shadda gemination (ː). Every
emitted symbol belongs to tokenizer.SHARED_SYMBOLS.
"""

import re
import unicodedata
from dataclasses import dataclass

from ..g2p import LENGTH, STRESS
from ..text import PAUSES
from ..tokenizer import SPACE

# Arabic punctuation -> canonical PAUSES; strip tatweel and directional marks.
_REWRITE = str.maketrans(
    {
        "،": ",",
        "؟": "?",
        "؛": ";",
        "۔": ".",
        "–": "—",
        "―": "—",
        "‑": "-",
        "\u00a0": " ",
        "\u00ad": None,
        "\u0640": None,  # tatweel / kashida
        "\u200c": None,
        "\u200d": None,
        "\u200e": None,
        "\u200f": None,
    }
)
_DROP = re.compile(r"[\"“”„«»'‘’()\[\]*_]")

# Harakat / diacritics.
_FATHATAN = "\u064b"
_DAMMATAN = "\u064c"
_KASRATAN = "\u064d"
_FATHA = "\u064e"
_DAMMA = "\u064f"
_KASRA = "\u0650"
_SHADDA = "\u0651"
_SUKUN = "\u0652"
_DAGGER_ALIF = "\u0670"

_DIACRITICS = frozenset(
    {
        _FATHATAN,
        _DAMMATAN,
        _KASRATAN,
        _FATHA,
        _DAMMA,
        _KASRA,
        _SHADDA,
        _SUKUN,
        _DAGGER_ALIF,
    }
)

_CONSONANTS: dict[str, str] = {
    "ء": "ʔ",
    "أ": "ʔ",
    "إ": "ʔ",
    "ؤ": "ʔ",
    "ئ": "ʔ",
    "ب": "b",
    "ت": "t",
    "ث": "θ",
    "ج": "d͡ʒ",
    "ح": "ħ",
    "خ": "x",
    "د": "d",
    "ذ": "ð",
    "ر": "r",
    "ز": "z",
    "س": "s",
    "ش": "ʃ",
    "ص": "sˤ",
    "ض": "dˤ",
    "ط": "tˤ",
    "ظ": "ðˤ",
    "ع": "ʕ",
    "غ": "ɣ",
    "ف": "f",
    "ق": "q",
    "ك": "k",
    "ل": "l",
    "م": "m",
    "ن": "n",
    "ه": "h",
    "و": "w",
    "ي": "j",
}

_SUN_LETTERS = frozenset("تثدذرزسشصضطظلن")
_PROCLITICS = frozenset("وبفك")
_ALIF_FORMS = frozenset({"ا", "ٱ"})
_BASE_LETTERS = frozenset(_CONSONANTS) | _ALIF_FORMS | frozenset({"آ", "ى", "ة"})

_VOWEL_MARKS: dict[str, tuple[str, ...]] = {
    _FATHA: ("a",),
    _KASRA: ("i",),
    _DAMMA: ("u",),
    _FATHATAN: ("a", "n"),
    _KASRATAN: ("i", "n"),
    _DAMMATAN: ("u", "n"),
}


@dataclass
class _Letter:
    base: str
    shadda: bool = False
    vowel: str | None = None
    sukun: bool = False
    dagger_alif: bool = False


def _normalize(text: str) -> str:
    text = _DROP.sub(" ", text.translate(_REWRITE)).replace("...", "…")
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", text).strip()


def _parse_letters(word: str) -> list[_Letter]:
    letters: list[_Letter] = []
    for ch in word:
        if ch in _DIACRITICS:
            if not letters:
                raise ValueError(f"leading Arabic diacritic U+{ord(ch):04X} in {word!r}")
            cur = letters[-1]
            if ch == _SHADDA:
                cur.shadda = True
            elif ch == _SUKUN:
                cur.sukun = True
            elif ch == _DAGGER_ALIF:
                cur.dagger_alif = True
            else:
                cur.vowel = ch
            continue
        if ch in _BASE_LETTERS:
            letters.append(_Letter(ch))
            continue
        if ch.isdigit():
            raise ValueError(f"Arabic digit {ch!r} in {word!r}: write numerals out in words")
        raise ValueError(f"unsupported Arabic character {ch!r} (U+{ord(ch):04X}) in {word!r}")
    return letters


def _add_classical_stress(tokens: list[str]) -> list[str]:
    """Place Classical Arabic stress before the stressed vowel on multi-syllable words."""
    vowels = frozenset("aiu")
    # Locate each vowel nucleus (start_idx, end_idx, is_long).
    nuclei: list[tuple[int, int, bool]] = []
    i = 0
    while i < len(tokens):
        if tokens[i] in vowels:
            is_long = i + 1 < len(tokens) and tokens[i + 1] == LENGTH
            nuclei.append((i, i + 2 if is_long else i + 1, is_long))
            i += 2 if is_long else 1
        else:
            i += 1
    if len(nuclei) <= 1:
        return tokens

    # Count consonant moras between successive nuclei (a geminate C+ː counts as 2).
    def trailing_cons(syl_idx: int) -> int:
        start = nuclei[syl_idx][1]
        end = nuclei[syl_idx + 1][0] if syl_idx + 1 < len(nuclei) else len(tokens)
        return end - start

    # 1. Final superheavy (CVːC or CVCC) takes stress.
    last_long = nuclei[-1][2]
    last_coda = trailing_cons(len(nuclei) - 1)
    if (last_long and last_coda >= 1) or last_coda >= 2:
        stress_syl = len(nuclei) - 1
    else:
        # 2. Heavy penult (CVː or CVC, i.e. >= 2 consonants before final nucleus) takes stress.
        penult = len(nuclei) - 2
        penult_heavy = nuclei[penult][2] or trailing_cons(penult) >= 2
        if penult_heavy or len(nuclei) == 2:
            stress_syl = penult
        else:
            # 3. Light penult -> antepenult.
            stress_syl = len(nuclei) - 3

    pos = nuclei[stress_syl][0]
    return [*tokens[:pos], STRESS, *tokens[pos:]]


def _phonemize_word(word: str) -> list[str]:
    letters = _parse_letters(word)
    out: list[str] = []
    i = 0
    n = len(letters)

    def _emit_vowel_and_dagger(letter: _Letter) -> None:
        if letter.vowel is not None:
            out.extend(_VOWEL_MARKS[letter.vowel])
        if letter.dagger_alif:
            if out and out[-1] == "a":
                out.append(LENGTH)
            else:
                out.extend(("a", LENGTH))

    # Definite article ال at word start (optionally preceded by a single-letter proclitic).
    if (
        n >= 3
        and letters[0].base in _ALIF_FORMS
        and not letters[0].shadda
        and letters[1].base == "ل"
        and letters[1].vowel is None
        and not letters[1].shadda
    ):
        nxt = letters[2]
        out.extend(("ʔ", "a"))
        if nxt.base in _SUN_LETTERS:
            nxt.shadda = True
        else:
            out.append("l")
        i = 2
    elif (
        n >= 4
        and letters[0].base in _PROCLITICS
        and letters[0].vowel in {_FATHA, _KASRA}
        and not letters[0].shadda
        and letters[1].base in _ALIF_FORMS
        and letters[1].vowel is None
        and not letters[1].shadda
        and letters[2].base == "ل"
        and letters[2].vowel is None
        and not letters[2].shadda
        and (letters[2].sukun or (letters[3].base in _SUN_LETTERS and letters[3].shadda))
    ):
        out.append(_CONSONANTS[letters[0].base])
        _emit_vowel_and_dagger(letters[0])
        nxt = letters[3]
        if nxt.base in _SUN_LETTERS:
            nxt.shadda = True
        else:
            out.append("l")
        i = 3
    elif (
        # Proclitic لِ + ال drops the alif in spelling (e.g. لِلشَّمْسِ).
        n >= 3
        and letters[0].base == "ل"
        and letters[0].vowel == _KASRA
        and not letters[0].shadda
        and letters[1].base == "ل"
        and letters[1].vowel is None
        and not letters[1].shadda
        and letters[2].base in _SUN_LETTERS
        and letters[2].shadda
    ):
        out.extend(("l", "i"))
        i = 2

    prev_vowel: str | None = None
    while i < n:
        cur = letters[i]
        base = cur.base

        # Alif madda آ -> ʔaː
        if base == "آ":
            out.extend(("ʔ", "a", LENGTH))
            prev_vowel = None
            i += 1
            continue

        # Bare alif / alif wasla (ا / ٱ): mater lectionis, silent seat, or initial hamzat al-wasl.
        if base in _ALIF_FORMS:
            if cur.vowel == _FATHATAN:
                # Spelling variant شُكْراً where fathatan sits on the final alif.
                out.extend(("a", "n"))
            elif prev_vowel == _FATHA and cur.vowel is None:
                out.append(LENGTH)
            elif prev_vowel == _FATHATAN and cur.vowel is None:
                # Silent alif seat after fathatan (شُكْرًا).
                pass
            elif i == n - 1 and out[-2:] == ["u", LENGTH] and cur.vowel is None:
                # Silent plural alif al-wiqaya after long ū (كَتَبُوا).
                pass
            elif i == 0:
                out.append("ʔ")
                if cur.vowel is not None:
                    _emit_vowel_and_dagger(cur)
                elif n > 1 and letters[1].shadda:
                    # e.g. الَّذِي
                    out.append("a")
            elif cur.vowel is not None:
                out.append("ʔ")
                _emit_vowel_and_dagger(cur)
            prev_vowel = cur.vowel
            i += 1
            continue

        # Alif maqsura ى -> prolongs preceding fatha to aː (or emits aː if fatha was omitted).
        if base == "ى":
            if cur.vowel == _FATHATAN:
                out.extend(("a", "n"))
            elif prev_vowel == _FATHA:
                out.append(LENGTH)
            elif prev_vowel != _FATHATAN:
                out.extend(("a", LENGTH))
            prev_vowel = None
            i += 1
            continue

        # Long vowels ي after kasra -> iː, و after damma -> uː (only when vowel-less & ungeminated).
        if base == "ي" and prev_vowel == _KASRA and cur.vowel is None and not cur.shadda:
            out.append(LENGTH)
            prev_vowel = None
            i += 1
            continue
        if base == "و" and prev_vowel == _DAMMA and cur.vowel is None and not cur.shadda:
            out.append(LENGTH)
            prev_vowel = None
            i += 1
            continue

        # Ta marbuta ة -> t when followed by vowel/tanwin, h in pausal/final position.
        if base == "ة":
            out.append("t" if cur.vowel is not None else "h")
            if cur.shadda:
                out.append(LENGTH)
            _emit_vowel_and_dagger(cur)
            prev_vowel = cur.vowel
            i += 1
            continue

        # Regular consonant (including consonantal و -> w, ي -> j).
        sym = _CONSONANTS[base]
        if out and out[-1] == sym:
            out.append(LENGTH)
        else:
            out.append(sym)
        if cur.shadda and out[-1] != LENGTH:
            out.append(LENGTH)
        _emit_vowel_and_dagger(cur)
        prev_vowel = cur.vowel if not cur.dagger_alif else None
        i += 1

    return _add_classical_stress(out)


def phonemize_arabic(text: str) -> list[str]:
    """Transcribe vocalized Classical Arabic text into tokenizer.SHARED_SYMBOLS tokens."""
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
