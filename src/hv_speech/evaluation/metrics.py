"""Error rates: edit distance divided by reference length, summed over the whole set."""

from collections.abc import Callable, Sequence

from ..linguistics.text import strip_diacritics


def edit_distance(ref: Sequence, hyp: Sequence) -> int:
    """Fewest insertions, deletions and substitutions that turn hyp into ref."""
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        diagonal, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            diagonal, row[j] = row[j], min(diagonal + (r != h), row[j] + 1, row[j - 1] + 1)
    return row[-1]


def error_rate(refs: Sequence[Sequence], hyps: Sequence[Sequence]) -> float:
    if len(refs) != len(hyps):
        raise ValueError(f"{len(refs)} references but {len(hyps)} hypotheses")
    total = sum(map(len, refs))
    if not total:
        raise ValueError("references are empty")
    return sum(map(edit_distance, refs, hyps)) / total


def text_error_rates(refs: Sequence[str], hyps: Sequence[str]) -> dict[str, float]:
    """WER and CER, each also with diacritics ignored.

    The gap between the two versions is the share of errors that are only macrons or tildes.
    """

    def rate(split: Callable[[str], Sequence], fold: Callable[[str], str] = str) -> float:
        return error_rate([split(fold(r)) for r in refs], [split(fold(h)) for h in hyps])

    return {
        "wer": rate(str.split),
        "cer": rate(list),
        "wer_no_diacritics": rate(str.split, strip_diacritics),
        "cer_no_diacritics": rate(list, strip_diacritics),
    }
