"""Fixed phoneme vocabulary shared by every model in the project."""

from collections.abc import Iterable, Sequence

from .g2p import GLIDE, LENGTH, STRESS, Word, phonemize, phonology
from .text import PAUSES

PAD, UNK, SPACE = "<pad>", "<unk>", " "


def _build() -> tuple[str, ...]:
    p = phonology()
    return (
        PAD,  # id 0, also the CTC blank
        UNK,
        SPACE,
        STRESS,
        LENGTH,
        *p["vowels"].values(),
        *(v + GLIDE for v in "eoiu"),
        *p["consonants"].values(),
        "ŋ",
        "ɴ",
        *p["loan_consonants"].values(),
        *sorted(PAUSES),
    )


# Order is part of the checkpoint format: append only, and never reorder.
SYMBOLS = _build()
_IDS = {s: i for i, s in enumerate(SYMBOLS)}
_LONGEST_FIRST = sorted(SYMBOLS[2:], key=len, reverse=True)

# Donor-only IPA symbols appended after High Valyrian's 49 symbols (ids 0..48 stay identical).
# Keeping donor-only sounds separate prevents them from polluting High Valyrian embeddings.
DONOR_SYMBOLS: tuple[str, ...] = (
    # Extra vowels (Hungarian, Italian, Icelandic)
    "ɒ", "ɛ", "ɔ", "ø", "ɪ", "ʏ", "œ",
    # Extra glides / aspiration modifier
    "j", "w", "ʰ",
    # Extra consonants and affricates (Hungarian, Italian, Arabic, Icelandic)
    "c", "ʒ", "ç", "ð", "ʔ", "ħ", "ʕ",
    "tˤ", "dˤ", "sˤ", "ðˤ",
    "l̥", "n̥", "m̥",
    "t͡s", "d͡z", "t͡ʃ", "d͡ʒ",
)  # fmt: skip
SHARED_SYMBOLS: tuple[str, ...] = (*SYMBOLS, *DONOR_SYMBOLS)
_SHARED_IDS = {s: i for i, s in enumerate(SHARED_SYMBOLS)}
_SHARED_LONGEST_FIRST = sorted(SHARED_SYMBOLS[2:], key=len, reverse=True)


def symbols(items: Iterable[Word | str], *, prosody: bool = True) -> list[str]:
    """Flatten phonemize() output. prosody=False drops stress and punctuation, for ASR targets."""
    out: list[str] = []
    for item in items:
        if isinstance(item, Word):
            out += ([SPACE] if out else []) + [s for s in item.phonemes if prosody or s != STRESS]
        elif prosody:
            out.append(item)
    return out


def encode(tokens: Iterable[str]) -> list[int]:
    try:
        return [_IDS[t] for t in tokens]
    except KeyError as e:
        raise ValueError(f"{e.args[0]!r} is not in the phoneme vocabulary") from None


def decode(ids: Sequence[int]) -> list[str]:
    return [SYMBOLS[i] for i in ids]


def split(joined: str) -> list[str]:
    """Recover symbols from their concatenation, e.g. a `phonemes` manifest field."""
    out: list[str] = []
    while joined:
        match = next((s for s in _LONGEST_FIRST if joined.startswith(s)), None)
        if match is None:
            raise ValueError(f"no phoneme symbol matches {joined[:8]!r}")
        out.append(match)
        joined = joined[len(match) :]
    return out


def encode_shared(tokens: Iterable[str]) -> list[int]:
    """Encode against SHARED_SYMBOLS (ids 0..48 match SYMBOLS; 49+ are donor-only)."""
    try:
        return [_SHARED_IDS[t] for t in tokens]
    except KeyError as e:
        raise ValueError(f"{e.args[0]!r} is not in the shared phoneme vocabulary") from None


def decode_shared(ids: Sequence[int]) -> list[str]:
    return [SHARED_SYMBOLS[i] for i in ids]


def split_shared(joined: str) -> list[str]:
    """Recover symbols from a concatenated phoneme string using SHARED_SYMBOLS."""
    out: list[str] = []
    while joined:
        match = next((s for s in _SHARED_LONGEST_FIRST if joined.startswith(s)), None)
        if match is None:
            raise ValueError(f"no shared phoneme symbol matches {joined[:8]!r}")
        out.append(match)
        joined = joined[len(match) :]
    return out


def text_to_symbols(text: str, *, prosody: bool = True) -> list[str]:
    return symbols(phonemize(text), prosody=prosody)
