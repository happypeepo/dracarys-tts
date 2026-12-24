"""Dataset manifest: one JSON object per line, validated row by row and then as a whole."""

import json
import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

import soundfile as sf
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from ..audio.inspect import sha256
from ..linguistics import tokenizer
from ..linguistics.text import normalize, strip_diacritics

SCHEMA_VERSION = 1
EVAL_SPLITS = ("validation", "test")
Language = Literal[
    "high_valyrian", "english", "hungarian", "latin", "arabic", "italian", "icelandic"
]


class Utterance(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_min_length=1)

    schema_version: Literal[1] = SCHEMA_VERSION
    utterance_id: str
    audio_path: str = Field(description="Relative to the manifest, with forward slashes")
    raw_text: str
    normalized_text: str
    phonemes: str | None = Field(None, description="Joined symbols; required for High Valyrian")
    speaker_id: str = Field(description="A pseudonym, never a real name")
    language: Language
    sample_rate: int = Field(gt=0)
    duration: float = Field(gt=0, description="Seconds")
    source: str = Field(description="An id from datasets/sources.json")
    license: str
    consent_status: Literal["obtained", "not_required", "pending", "withdrawn"]
    split: Literal["train", "validation", "test"]
    synthetic: bool
    quality_metrics: dict[str, float | None] = {}
    checksum: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")

    @field_validator("audio_path")
    @classmethod
    def _inside_dataset(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or "\\" in value:
            raise ValueError("must be a relative path inside the dataset")
        return value

    @model_validator(mode="after")
    def _has_phonemes(self) -> "Utterance":
        if self.language == "high_valyrian" and self.phonemes is None:
            raise ValueError("High Valyrian rows need phonemes")
        return self


@dataclass(frozen=True)
class Issue:
    level: Literal["error", "warning"]
    code: str
    where: str
    message: str

    def __str__(self) -> str:
        return f"{self.level}: {self.where}: {self.message} [{self.code}]"


def read_rows(path: Path) -> Iterator[tuple[int, Utterance | Issue]]:
    with path.open(encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield number, Utterance.model_validate_json(line)
            except ValidationError as e:
                detail = "; ".join(
                    f"{'.'.join(map(str, x['loc'])) or 'row'}: {x['msg']}" for x in e.errors()
                )
                yield number, Issue("error", "schema", f"line {number}", detail)


def load(path: str | Path) -> list[Utterance]:
    """All rows, or ValueError at the first bad one."""
    rows = []
    for _, row in read_rows(Path(path)):
        if isinstance(row, Issue):
            raise ValueError(str(row))
        rows.append(row)
    return rows


def save(rows: list[Utterance], path: str | Path) -> None:
    text = "".join(json.dumps(r.model_dump(), ensure_ascii=False) + "\n" for r in rows)
    Path(path).write_text(text, encoding="utf-8")


def _leak_key(text: str) -> str:
    """Spelling variants of one sentence share a key: case, punctuation and macrons ignored."""
    return " ".join(re.findall(r"\w+", strip_diacritics(text).lower()))


def _check_row(
    row: Utterance, root: Path, check_audio: bool, sources: dict | None
) -> Iterator[Issue]:
    def issue(level, code, message):
        return Issue(level, code, row.utterance_id, message)

    if row.consent_status not in ("obtained", "not_required"):
        yield issue("error", "consent", f"consent is {row.consent_status}")
    if sources is not None and sources.get(row.source, {}).get("training") != "yes":
        why = "does not allow training" if row.source in sources else "is not registered"
        yield issue("error", "source", f"source {row.source!r} {why}")
    if row.synthetic and row.split in EVAL_SPLITS:
        yield issue("error", "synthetic_eval", f"synthetic audio in the {row.split} split")
    if row.language == "high_valyrian":
        try:
            if normalize(row.raw_text) != row.normalized_text:
                yield issue("error", "normalization", "normalized_text differs from raw_text")
            predicted = tokenizer.text_to_symbols(row.normalized_text)
            if tokenizer.split(row.phonemes) != predicted:
                # Legitimate when a person corrected the transcription, so not an error.
                yield issue("warning", "phonemes", f"phonemizer gives {''.join(predicted)!r}")
        except ValueError as e:
            yield issue("error", "text", str(e))
    elif row.phonemes is not None:
        try:
            tokenizer.encode_shared(tokenizer.split_shared(row.phonemes))
        except ValueError as e:
            yield issue("error", "text", str(e))
    if not check_audio:
        return
    path = root / row.audio_path
    if not path.is_file():
        yield issue("error", "audio_missing", f"no file at {row.audio_path}")
        return
    if sha256(path) != row.checksum:
        yield issue("error", "checksum", "audio differs from the recorded checksum")
    try:
        info = sf.info(path)
    except sf.LibsndfileError as e:
        yield issue("error", "audio_unreadable", str(e))
        return
    if info.samplerate != row.sample_rate:
        yield issue("error", "sample_rate", f"file is {info.samplerate} Hz")
    if abs(info.duration - row.duration) > 0.01:
        yield issue("error", "duration", f"file lasts {info.duration:.3f} s")
    if info.channels != 1:
        yield issue("warning", "channels", f"file has {info.channels} channels")


def _check_set(rows: list[Utterance], speaker_disjoint: bool) -> Iterator[Issue]:
    by_id, by_audio, by_text, by_speaker = (defaultdict(list) for _ in range(4))
    for row in rows:
        by_id[row.utterance_id].append(row)
        by_audio[row.checksum].append(row)
        by_text[row.language, _leak_key(row.normalized_text)].append(row)
        by_speaker[row.speaker_id].append(row)

    for uid, group in by_id.items():
        if len(group) > 1:
            yield Issue("error", "duplicate_id", uid, f"used by {len(group)} rows")
    for group in by_audio.values():
        if len(group) > 1:
            names = ", ".join(r.utterance_id for r in group[:5])
            level = "error" if len({r.split for r in group}) > 1 else "warning"
            yield Issue(level, "duplicate_audio", group[0].utterance_id, f"same audio: {names}")
    for (_, text), group in by_text.items():
        splits = {r.split for r in group}
        if len(splits) > 1:
            where = " and ".join(sorted(splits))
            yield Issue("error", "text_leak", group[0].utterance_id, f"{text!r} is in {where}")
    for speaker, group in by_speaker.items():
        splits = {r.split for r in group}
        if len(splits) > 1:
            level = "error" if speaker_disjoint else "warning"
            where = " and ".join(sorted(splits))
            yield Issue(level, "speaker_leak", speaker, f"speaker is in {where}")


def validate(
    path: str | Path,
    *,
    check_audio: bool = True,
    speaker_disjoint: bool = False,
    sources: dict | None = None,
) -> tuple[list[Utterance], list[Issue]]:
    """Every problem in a manifest. Leaks between splits are errors.

    Speaker overlap is only a warning by default, because a single-speaker TTS set cannot
    avoid it. Pass speaker_disjoint=True for any set behind an unseen-speaker claim.
    `sources` is the content of datasets/sources.json: every row must come from an entry there
    whose terms allow training. The `hv` command always passes it.
    """
    path = Path(path)
    rows: list[Utterance] = []
    issues: list[Issue] = []
    for _, row in read_rows(path):
        if isinstance(row, Issue):
            issues.append(row)
        else:
            rows.append(row)
            issues += _check_row(row, path.parent, check_audio, sources)
    if not rows and not issues:
        issues.append(Issue("error", "empty", str(path), "manifest has no rows"))
    return rows, issues + list(_check_set(rows, speaker_disjoint))
