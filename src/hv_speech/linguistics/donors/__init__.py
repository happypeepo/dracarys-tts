"""Rule-based donor-language G2P mapped strictly into tokenizer.SHARED_SYMBOLS."""

from collections.abc import Callable

from .. import tokenizer
from .arabic import phonemize_arabic
from .hungarian import phonemize_hungarian
from .icelandic import phonemize_icelandic
from .italian import phonemize_italian
from .latin import has_macrons, phonemize_latin

SUPPORTED_DONORS: tuple[str, ...] = ("hungarian", "latin", "arabic", "italian", "icelandic")

_PHONEMIZERS: dict[str, Callable[[str], list[str]]] = {
    "hungarian": phonemize_hungarian,
    "latin": phonemize_latin,
    "arabic": phonemize_arabic,
    "italian": phonemize_italian,
    "icelandic": phonemize_icelandic,
}

__all__ = [
    "SUPPORTED_DONORS",
    "donor_phonemes",
    "has_macrons",
    "phonemize_arabic",
    "phonemize_donor",
    "phonemize_hungarian",
    "phonemize_icelandic",
    "phonemize_italian",
    "phonemize_latin",
]


def phonemize_donor(language: str, text: str) -> list[str]:
    """Transcribe donor-language text and validate every token against SHARED_SYMBOLS."""
    key = language.lower().strip()
    fn = _PHONEMIZERS.get(key)
    if fn is None:
        raise ValueError(
            f"unsupported donor language {language!r}; expected one of {SUPPORTED_DONORS}"
        )
    tokens = fn(text)
    # Enforce the shared-vocabulary contract on every output.
    tokenizer.encode_shared(tokens)
    return tokens


def donor_phonemes(language: str, text: str) -> str:
    """Return concatenated shared-vocabulary phoneme string for a donor-language utterance."""
    return "".join(phonemize_donor(language, text))
