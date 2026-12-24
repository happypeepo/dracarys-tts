"""Dataset statistics and phoneme coverage."""

from collections import Counter, defaultdict

import numpy as np

from ..linguistics import tokenizer
from ..linguistics.g2p import phonology
from .manifest import Utterance


def coverage(rows: list[Utterance]) -> dict:
    """How often each phoneme occurs, and which native ones never do."""
    counts: Counter[str] = Counter()
    long_vowels: Counter[str] = Counter()
    vowels = set(phonology()["vowels"].values())
    for row in rows:
        symbols = tokenizer.split(row.phonemes)
        counts.update(symbols)
        long_vowels.update(
            a for a, b in zip(symbols, symbols[1:], strict=False) if a in vowels and b == "ː"
        )
    spec = phonology()
    native = [*spec["vowels"].values(), *spec["consonants"].values()]
    return {
        "counts": dict(counts.most_common()),
        "long_vowels": {v: long_vowels[v] for v in spec["vowels"].values()},
        "missing_native": [s for s in native if not counts[s]],
        "missing_long_vowels": [v + "ː" for v in spec["vowels"].values() if not long_vowels[v]],
        "rare_native": [s for s in native if 0 < counts[s] < 10],
    }


def _minutes(rows: list[Utterance]) -> float:
    return round(sum(r.duration for r in rows) / 60, 3)


def stats(rows: list[Utterance]) -> dict:
    def minutes_by(field: str) -> dict[str, float]:
        groups = defaultdict(list)
        for r in rows:
            groups[str(getattr(r, field))].append(r)
        return {value: _minutes(group) for value, group in sorted(groups.items())}

    if not rows:
        raise ValueError("no utterances")
    durations = np.array([r.duration for r in rows])
    words = [w for r in rows for w in r.normalized_text.split()]
    return {
        "utterances": len(rows),
        "minutes": _minutes(rows),
        "human_minutes": _minutes([r for r in rows if not r.synthetic]),
        "speakers": len({r.speaker_id for r in rows}),
        "unique_sentences": len({r.normalized_text for r in rows}),
        "words": len(words),
        "duration_seconds": {
            name: round(float(np.percentile(durations, q)), 3)
            for name, q in (("min", 0), ("median", 50), ("p95", 95), ("max", 100))
        },
        "minutes_by": {
            f: minutes_by(f) for f in ("split", "speaker_id", "synthetic", "source", "license")
        },
        "phonemes": coverage([r for r in rows if r.language == "high_valyrian"]),
    }
