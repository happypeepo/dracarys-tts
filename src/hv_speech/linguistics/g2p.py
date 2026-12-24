"""Rule-based grapheme-to-phoneme conversion for classical High Valyrian.

Pipeline for one word: letters -> segments -> syllables -> stress. The grapheme table and the
evidence for each rule live in phonology.toml; the ids used in `notes` are the rule ids there.
"""

import tomllib
from dataclasses import dataclass
from functools import cache
from importlib.resources import files

from .text import ACUTE, PAUSES, normalize, strip_stress

LENGTH, STRESS, GLIDE = "ː", "ˈ", "\u032f"

STOPS = frozenset("ptkbdgq")
ONSET_SECOND = frozenset(("l", "r", "r̥", "s", "z"))
PALATALS, VELARS = frozenset("ɟɲʎ"), frozenset("kgxɣ")
GEMINATES = frozenset("tnslrmdkzɲŋ")  # ɲ and ŋ only arise here from assimilated n
FINALS = frozenset("smntzlr")
NO_CODA = frozenset(("ʎ", "h", "r̥"))


@cache
def phonology() -> dict:
    return tomllib.loads(files(__package__).joinpath("phonology.toml").read_text("utf-8"))


@cache
def lexicon() -> dict[str, str]:
    """Spelling -> spelling with the stressed vowel marked."""
    data = tomllib.loads(files(__package__).joinpath("lexicon.toml").read_text("utf-8"))
    return {word: normalize(entry["stressed"]) for word, entry in data["words"].items()}


@cache
def _consonants() -> dict[str, str]:
    p = phonology()
    return p["consonants"] | p["loan_consonants"] | p["uncertain_consonants"]


@dataclass(frozen=True)
class Syllable:
    onset: tuple[str, ...]
    nucleus: tuple[str, ...]
    coda: tuple[str, ...] = ()

    @property
    def heavy(self) -> bool:
        # A final length mark is a long vowel; a final glide is a falling diphthong.
        return bool(self.coda) or self.nucleus[-1] == LENGTH or GLIDE in self.nucleus[-1]


@dataclass(frozen=True)
class Word:
    text: str
    syllables: tuple[Syllable, ...]
    stress: int | None
    stress_source: str  # "rule", "lexicon", "marked" or "none"
    notes: tuple[str, ...] = ()

    @property
    def ipa(self) -> str:
        return ".".join(
            (STRESS if i == self.stress else "") + "".join(s.onset + s.nucleus + s.coda)
            for i, s in enumerate(self.syllables)
        )

    @property
    def phonemes(self) -> tuple[str, ...]:
        """Flat symbols for models: length is its own symbol, stress precedes its vowel."""
        out: list[str] = []
        for i, s in enumerate(self.syllables):
            for c in s.onset:
                out.append(LENGTH if out and out[-1] == c else c)
            out += [STRESS, *s.nucleus] if i == self.stress else s.nucleus
            for c in s.coda:
                out.append(LENGTH if out[-1] == c else c)
        return tuple(out)


@dataclass(frozen=True)
class _Vowel:
    quality: str
    long: bool
    marked: bool

    @property
    def symbols(self) -> tuple[str, ...]:
        return (self.quality, LENGTH) if self.long else (self.quality,)


def _segments(word: str, notes: set[str]) -> list[str | _Vowel]:
    """Longest-match graphemes. Consonants come out as IPA strings, vowels as _Vowel."""
    consonants, vowels = _consonants(), phonology()["vowels"]
    out: list[str | _Vowel] = []
    i = 0
    while i < len(word):
        base = strip_stress(word[i])
        long = base in "āēīōūȳ"
        if long:
            base = "aeiouy"["āēīōūȳ".index(base)]
        if base in vowels:
            marked = word[i + 1 : i + 2] == ACUTE
            out.append(_Vowel(vowels[base], long, marked))
            i += 1 + marked
            continue
        # kkh is a doubled kh, not k + kh.
        if word[i : i + 1] == word[i + 1 : i + 2] and word[i + 1 : i + 3] in consonants:
            grapheme, count, width = word[i + 1 : i + 3], 2, 3
        elif word[i : i + 2] in consonants:
            grapheme, count, width = word[i : i + 2], 1, 2
        else:
            grapheme, count, width = word[i], 1, 1
        if grapheme in phonology()["uncertain_consonants"]:
            notes.add("consonant.uncertain_spelling")
        out += [consonants[grapheme]] * count
        i += width

    for k in range(len(out) - 1):
        if out[k] == "n":
            nxt = out[k + 1]
            if nxt in PALATALS:
                out[k] = "ɲ"
            elif nxt in VELARS:
                out[k] = "ŋ"
            elif nxt == "q":
                out[k] = "ɴ"
        if isinstance(out[k], str) and out[k] == out[k + 1] and out[k] not in GEMINATES:
            notes.add("consonant.geminate_unattested")
    return out


def _nucleus(vowels: list[_Vowel]) -> tuple[tuple[str, ...], int]:
    """Symbols of the first nucleus in a vowel run, and how many vowels it uses."""
    first = vowels[0]
    if len(vowels) > 1:
        second = vowels[1]
        if first.quality == "a" and second.quality in "eo" and not second.long:
            return (*first.symbols, second.quality + GLIDE), 2
        if first.quality in "iu" and not first.long and second.quality in "aeo":
            return (first.quality + GLIDE, *second.symbols), 2
    return first.symbols, 1


def _syllabify(segments: list[str | _Vowel], notes: set[str]) -> tuple[list[Syllable], int | None]:
    # Alternate consonant clusters and nuclei: clusters[i] precedes nuclei[i].
    clusters: list[list[str]] = [[]]
    nuclei: list[tuple[str, ...]] = []
    marked: int | None = None
    i = 0
    while i < len(segments):
        if isinstance(segments[i], str):
            clusters[-1].append(segments[i])
            i += 1
            continue
        end = i
        while end < len(segments) and isinstance(segments[end], _Vowel):
            end += 1
        run = segments[i:end]
        if len(run) > 2:
            notes.add("vowel.triple")
        for a, b in zip(run, run[1:], strict=False):
            if {a.quality, b.quality} == {"i", "u"} and not (a.long and b.long):
                notes.add("vowel.iu")
        while run:
            symbols, used = _nucleus(run)
            if GLIDE in symbols[0]:
                notes.add("vowel.rising_diphthong")
            if any(v.marked for v in run[:used]):
                if marked is not None:
                    raise ValueError("a word can carry only one stress mark")
                marked = len(nuclei)
            nuclei.append(symbols)
            clusters.append([])
            run = run[used:]
        i = end
    if not nuclei:
        raise ValueError("no vowel")

    onsets, codas = [clusters[0]], []
    for cluster in clusters[1:-1]:
        onset_size = min(len(cluster), 1)
        if len(cluster) > 1 and cluster[-2] in STOPS and cluster[-1] in ONSET_SECOND:
            onset_size = 2
            if cluster[-2] == "q":
                notes.add("syllable.q_onset")
        cut = len(cluster) - onset_size
        codas.append(cluster[:cut])
        onsets.append(cluster[cut:])
    codas.append(clusters[-1])

    final = clusters[-1]
    if (final and final != ["k", "s"] and (len(final) > 1 or final[0] not in FINALS)) or any(
        c in NO_CODA for coda in codas for c in coda
    ):
        notes.add("syllable.phonotactics")
    parts = zip(onsets, nuclei, codas, strict=True)
    return [Syllable(tuple(o), n, tuple(c)) for o, n, c in parts], marked


def phonemize_word(word: str) -> Word:
    """Transcribe one normalized word. An acute accent overrides the lexicon and the rule."""
    spelling = strip_stress(word)
    source = "marked" if ACUTE in word else "lexicon"
    if source == "lexicon":
        word = lexicon().get(word, word)
    notes: set[str] = set()
    try:
        syllables, stress = _syllabify(_segments(word, notes), notes)
    except ValueError as e:
        raise ValueError(f"cannot transcribe {spelling!r}: {e}") from None
    if stress is None:
        if len(syllables) == 1:
            source = "none"
        else:
            source = "rule"
            stress = len(syllables) - 2
            if stress > 0 and not syllables[stress].heavy and syllables[stress - 1].heavy:
                stress -= 1
    if spelling == "daor":
        notes.add("vowel.daor")
    return Word(spelling, tuple(syllables), stress, source, tuple(sorted(notes)))


def phonemize(text: str) -> list[Word | str]:
    """Normalize and transcribe text. Punctuation that marks a pause is kept as plain strings."""
    text = normalize(text)
    for mark in PAUSES:
        text = text.replace(mark, f" {mark} ")
    return [t if t in PAUSES else phonemize_word(t) for t in text.replace("-", " ").split()]


def to_ipa(items: list[Word | str]) -> str:
    out = ""
    for item in items:
        out += item if isinstance(item, str) else (" " if out else "") + item.ipa
    return out
