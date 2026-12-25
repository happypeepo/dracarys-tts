"""Prepare audio and manifests from raw corpora, and merge prepared manifests."""

import csv
import hashlib
import io
import os
import subprocess
import tempfile
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np
import soundfile as sf

from ..audio.inspect import AudioThresholds, inspect_audio
from ..audio.mel import TTS_22K
from ..linguistics import tokenizer
from ..linguistics.text import normalize as normalize_hv
from .manifest import Language, Utterance, _leak_key, load, save

_TEXT_COLUMNS = ("text", "normalized_text", "transcript", "sentence", "transcription")
_AUDIO_COLUMNS = ("audio", "path", "filename", "file", "clip", "audio_path", "wav")
_AUDIO_EXTS = (".wav", ".flac", ".webm", ".mp3", ".ogg")
_REJECT_FLAGS = ("empty", "non_finite_samples", "silent", "too_short", "too_long")


def convert_to_wav(
    src: Path | bytes,
    dst: Path,
    *,
    sample_rate: int = 22_050,
    src_suffix: str = ".wav",
) -> None:
    """Write mono PCM_16 WAV at sample_rate Hz, using soundfile fast-path or ffmpeg."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    samples = None
    rate = None
    try:
        source = io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src
        samples, rate = sf.read(source, dtype="float32", always_2d=True)
    except (sf.LibsndfileError, RuntimeError):
        pass

    if samples is not None and rate == sample_rate:
        mono = samples.mean(axis=1)
        sf.write(dst, mono, sample_rate, subtype="PCM_16")
        return

    tmp_path: Path | None = None
    try:
        if isinstance(src, (bytes, bytearray)):
            suffix = (
                (src_suffix if src_suffix.startswith(".") else f".{src_suffix}")
                if src_suffix
                else ".wav"
            )
            with tempfile.NamedTemporaryFile(dir=dst.parent, suffix=suffix, delete=False) as tmp:
                tmp.write(src)
                tmp_path = Path(tmp.name)
            in_path = tmp_path
        else:
            in_path = Path(src)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(in_path),
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-sample_fmt",
                "s16",
                str(dst),
            ],
            check=True,
        )
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def read_parquet_records(
    parquet_dir: Path,
    *,
    text_col: str | None = None,
    audio_col: str = "audio",
    speaker_col: str | None = None,
    default_speaker: str = "spk0",
    max_rows: int | None = None,
) -> Iterator[dict]:
    """Stream utterance records from Hugging Face Parquet shards."""
    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError as e:
        raise RuntimeError(
            "pyarrow is required to read Parquet files: uv sync --extra tts-data"
        ) from e

    parquet_dir = Path(parquet_dir)
    files = [parquet_dir] if parquet_dir.is_file() else sorted(parquet_dir.rglob("*.parquet"))
    yielded = 0

    for path in files:
        if max_rows is not None and yielded >= max_rows:
            return
        pf = pq.ParquetFile(path)
        names = list(pf.schema_arrow.names)
        resolved_text = text_col
        if resolved_text is None:
            resolved_text = next((c for c in _TEXT_COLUMNS if c in names), None)
        if resolved_text is None or resolved_text not in names:
            raise ValueError(f"no text column found in {path.name}; columns: {names}")
        if audio_col not in names:
            raise ValueError(f"audio column {audio_col!r} not in {path.name}; columns: {names}")

        cols = [resolved_text, audio_col]
        has_sr = "sampling_rate" in names
        if has_sr and "sampling_rate" not in cols:
            cols.append("sampling_rate")
        use_speaker = speaker_col is not None and speaker_col in names
        if use_speaker and speaker_col not in cols:
            cols.append(speaker_col)

        row_idx = 0
        for batch in pf.iter_batches(batch_size=256, columns=cols):
            for row in batch.to_pylist():
                if max_rows is not None and yielded >= max_rows:
                    return
                audio = row[audio_col]
                if isinstance(audio, dict) and audio.get("bytes") is not None:
                    audio_bytes = audio.get("bytes")
                    audio_hint = audio.get("path") or ""
                    audio_suffix = Path(audio_hint).suffix or ".wav"
                elif isinstance(audio, dict) and audio.get("array") is not None:
                    buf = io.BytesIO()
                    sr = int(audio.get("sampling_rate") or row.get("sampling_rate") or 22_050)
                    sf.write(
                        buf, np.asarray(audio["array"], dtype="float32"), sr, format="WAV",
                        subtype="FLOAT",
                    )  # fmt: skip
                    audio_bytes, audio_suffix = buf.getvalue(), ".wav"
                elif isinstance(audio, list):
                    buf = io.BytesIO()
                    sr = int(row["sampling_rate"]) if has_sr and row["sampling_rate"] else 22_050
                    sf.write(
                        buf, np.asarray(audio, dtype="float32"), sr, format="WAV", subtype="FLOAT"
                    )
                    audio_bytes, audio_suffix = buf.getvalue(), ".wav"
                else:
                    audio_bytes = audio
                    audio_suffix = ".wav"
                speaker = default_speaker
                if use_speaker and row[speaker_col] is not None and str(row[speaker_col]).strip():
                    speaker = str(row[speaker_col]).strip()
                yield {
                    "utterance_id": f"{path.stem}_{row_idx:06d}",
                    "text": "" if row[resolved_text] is None else str(row[resolved_text]),
                    "audio_bytes": audio_bytes,
                    "audio_suffix": audio_suffix,
                    "speaker_id": speaker,
                }
                row_idx += 1
                yielded += 1


def _resolve_audio_file(base_dir: Path, raw_ref: str) -> Path | None:
    ref = raw_ref.strip()
    if not ref:
        return None
    candidates = [base_dir / ref]
    for sub in ("clips", "wav", "wavs", "audio"):
        candidates.append(base_dir / sub / ref)
    for cand in candidates:
        if cand.is_file():
            return cand
        if not cand.suffix:
            for ext in _AUDIO_EXTS:
                with_ext = cand.with_suffix(ext)
                if with_ext.is_file():
                    return with_ext
    return None


def read_table_records(
    data_dir: Path,
    *,
    text_col: str | None = None,
    audio_col: str | None = None,
    speaker_col: str | None = None,
    default_speaker: str = "spk0",
    max_rows: int | None = None,
) -> Iterator[dict]:
    """Stream utterance records from TSV/CSV/pipe metadata tables (e.g. Italian MDC, Talrómur)."""
    data_dir = Path(data_dir)
    if data_dir.is_file():
        tables = [data_dir]
        base_dir = data_dir.parent
    else:
        preferred = ("validated.tsv", "metadata.csv", "index.tsv", "clips.tsv", "transcript.txt")
        tables = [p for name in preferred for p in sorted(data_dir.rglob(name))]
        if not tables:
            tables = sorted(
                p for ext in ("*.tsv", "*.csv") for p in data_dir.rglob(ext) if p.is_file()
            )
        base_dir = data_dir
    if not tables:
        raise FileNotFoundError(f"no .tsv/.csv metadata table found under {data_dir}")

    yielded = 0
    for table in tables:
        if max_rows is not None and yielded >= max_rows:
            return
        sample_line = ""
        with table.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    sample_line = line
                    break
        if not sample_line:
            continue
        delimiter = "\t" if "\t" in sample_line else ("|" if "|" in sample_line else ",")
        with table.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f, delimiter=delimiter)
            rows = [r for r in reader if r and any(cell.strip() for cell in r)]
        if not rows:
            continue
        header = [c.strip().lower() for c in rows[0]]
        has_header = any(c in _TEXT_COLUMNS or c in _AUDIO_COLUMNS for c in header)
        if has_header:
            a_col = (
                header.index(audio_col.lower())
                if audio_col and audio_col.lower() in header
                else next((header.index(c) for c in _AUDIO_COLUMNS if c in header), 0)
            )
            t_col = (
                header.index(text_col.lower())
                if text_col and text_col.lower() in header
                else next((header.index(c) for c in _TEXT_COLUMNS if c in header), None)
            )
            if t_col is None:
                raise ValueError(f"no text column found in {table.name}; header: {rows[0]}")
            s_col = (
                header.index(speaker_col.lower())
                if speaker_col and speaker_col.lower() in header
                else next(
                    (
                        header.index(c)
                        for c in ("speaker_id", "speaker", "client_id")
                        if c in header
                    ),
                    None,
                )
            )
            data_rows = rows[1:]
        else:
            a_col, t_col, s_col = 0, 1, None
            data_rows = rows

        table_root = table.parent
        for idx, cells in enumerate(data_rows):
            if max_rows is not None and yielded >= max_rows:
                return
            if max(a_col, t_col) >= len(cells):
                continue
            ref = cells[a_col].strip()
            resolved = _resolve_audio_file(table_root, ref) or _resolve_audio_file(base_dir, ref)
            speaker = (
                cells[s_col].strip()
                if s_col is not None and s_col < len(cells) and cells[s_col].strip()
                else default_speaker
            )
            yield {
                "utterance_id": Path(ref).stem or f"{table.stem}_{idx:06d}",
                "text": cells[t_col].strip(),
                "audio_path": resolved,
                "speaker_id": speaker,
            }
            yielded += 1


def _normalize_text(text: str, language: Language) -> str:
    if language == "high_valyrian":
        return normalize_hv(text)
    return " ".join(unicodedata.normalize("NFC", text).split())


def _split_score(leak_key: str, seed: int) -> float:
    digest = hashlib.blake2b(f"{seed}:{leak_key}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") / (1 << 64)


def prepare_manifest(
    records: Iterable[dict],
    out_dir: Path,
    *,
    language: Language,
    source: str,
    license: str,
    phonemize_fn: Callable[[str], str],
    sample_rate: int = 22_050,
    min_duration: float = 0.5,
    max_duration: float = 15.0,
    val_fraction: float = 0.05,
    seed: int = 0,
    workers: int | None = None,
) -> tuple[Path, dict]:
    """Convert audio, filter by quality/phonemizer, assign sentence-disjoint splits, save."""
    out_dir = Path(out_dir)
    wav_dir = out_dir / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    thresholds = AudioThresholds(min_duration=min_duration, max_duration=max_duration)
    n_workers = workers if workers is not None else min(8, os.cpu_count() or 1)

    total = 0
    skipped: Counter[str] = Counter()
    seen_ids: set[str] = set()
    seen_checksums: set[str] = set()
    candidates: list[dict] = []

    def _convert_and_inspect(
        job: tuple[str, Path | bytes, str],
    ) -> tuple[Path, dict | None]:
        uid, audio_src, src_suffix = job
        wav_path = wav_dir / f"{uid}.wav"
        try:
            convert_to_wav(audio_src, wav_path, sample_rate=sample_rate, src_suffix=src_suffix)
            return wav_path, inspect_audio(wav_path, thresholds)
        except (subprocess.CalledProcessError, sf.LibsndfileError, OSError, RuntimeError):
            wav_path.unlink(missing_ok=True)
            return wav_path, None

    rec_iter = iter(records)
    chunk_size = max(1, n_workers * 4)
    with ThreadPoolExecutor(max_workers=max(1, n_workers)) as pool:
        while chunk := list(islice(rec_iter, chunk_size)):
            prepared_jobs: list[tuple[str, str, str, str, tuple[str, Path | bytes, str]]] = []
            for rec in chunk:
                idx = total
                total += 1
                raw_uid = str(rec.get("utterance_id") or f"{source}_{idx:06d}")
                uid = raw_uid.replace("/", "_").replace("\\", "_").replace("..", "_")
                if uid in seen_ids:
                    skipped["duplicate_id"] += 1
                    continue

                raw_text = str(rec.get("text") or "").strip()
                if not raw_text:
                    skipped["empty_text"] += 1
                    continue

                try:
                    normalized_text = _normalize_text(raw_text, language)
                except ValueError:
                    skipped["normalize_error"] += 1
                    continue
                if not normalized_text:
                    skipped["empty_text"] += 1
                    continue

                audio_src = rec.get("audio_path")
                if audio_src is not None:
                    audio_src = Path(audio_src)
                    src_suffix = audio_src.suffix or ".wav"
                else:
                    audio_src = rec.get("audio_bytes")
                    src_suffix = str(rec.get("audio_suffix") or ".wav")
                if audio_src is None:
                    skipped["missing_audio"] += 1
                    continue

                seen_ids.add(uid)
                speaker_id = str(rec.get("speaker_id") or "spk0")
                prepared_jobs.append(
                    (uid, raw_text, normalized_text, speaker_id, (uid, audio_src, src_suffix))
                )

            results = list(pool.map(_convert_and_inspect, [j[4] for j in prepared_jobs]))
            for (uid, raw_text, normalized_text, speaker_id, _), (wav_path, info) in zip(
                prepared_jobs, results, strict=True
            ):
                if info is None:
                    skipped["audio_error"] += 1
                    continue

                reject = next((f for f in _REJECT_FLAGS if f in info["flags"]), None)
                if reject is None and not (min_duration <= info["duration"] <= max_duration):
                    reject = "too_short" if info["duration"] < min_duration else "too_long"
                if reject is not None:
                    wav_path.unlink(missing_ok=True)
                    skipped[reject] += 1
                    continue

                if info["checksum"] in seen_checksums:
                    wav_path.unlink(missing_ok=True)
                    skipped["duplicate_audio"] += 1
                    continue

                try:
                    phonemes = phonemize_fn(normalized_text)
                except ValueError:
                    wav_path.unlink(missing_ok=True)
                    skipped["phonemize_error"] += 1
                    continue
                if not phonemes or not phonemes.strip():
                    wav_path.unlink(missing_ok=True)
                    skipped["empty_phonemes"] += 1
                    continue

                # Reject severely misaligned audiobook clips where text outnumbers acoustic frames
                # (MAS requires at least one mel frame per phoneme token).
                n_frames = int(round(info["duration"] * sample_rate)) // TTS_22K.hop_length
                if len(tokenizer.split_shared(phonemes)) > n_frames:
                    wav_path.unlink(missing_ok=True)
                    skipped["unalignable"] += 1
                    continue

                seen_checksums.add(info["checksum"])
                candidates.append(
                    {
                        "utterance_id": uid,
                        "audio_path": f"wav/{uid}.wav",
                        "raw_text": raw_text,
                        "normalized_text": normalized_text,
                        "leak_key": _leak_key(normalized_text),
                        "phonemes": phonemes,
                        "speaker_id": speaker_id,
                        "info": info,
                    }
                )

    unique_keys = {c["leak_key"] for c in candidates}
    rows: list[Utterance] = []
    for c in candidates:
        split = (
            "validation"
            if len(unique_keys) > 1 and _split_score(c["leak_key"], seed) < val_fraction
            else "train"
        )
        info = c["info"]
        rows.append(
            Utterance(
                utterance_id=c["utterance_id"],
                audio_path=c["audio_path"],
                raw_text=c["raw_text"],
                normalized_text=c["normalized_text"],
                phonemes=c["phonemes"],
                speaker_id=c["speaker_id"],
                language=language,
                sample_rate=info["sample_rate"],
                duration=info["duration"],
                source=source,
                license=license,
                consent_status="not_required",
                split=split,
                synthetic=False,
                quality_metrics=info["metrics"],
                checksum=info["checksum"],
            )
        )

    manifest_path = out_dir / "manifest.jsonl"
    save(rows, manifest_path)
    summary = {
        "total": total,
        "kept": len(rows),
        "train": sum(r.split == "train" for r in rows),
        "validation": sum(r.split == "validation" for r in rows),
        "hours": round(sum(r.duration for r in rows) / 3600, 4),
        "skipped": dict(skipped),
    }
    return manifest_path, summary


def merge_manifests(
    manifest_paths: Sequence[Path],
    out_path: Path,
    *,
    max_hours_per_source: float | None = None,
    seed: int = 0,
) -> Path:
    """Merge manifests, rebasing audio paths relative to out_path.parent."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_root = out_path.parent.resolve()

    seen_ids: set[str] = set()
    rebased: list[Utterance] = []

    for mp in manifest_paths:
        mp = Path(mp)
        for row in load(mp):
            abs_audio = (mp.parent / row.audio_path).resolve()
            rel = Path(os.path.relpath(abs_audio, out_root))
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(
                    f"audio path {abs_audio} escapes {out_root}; "
                    f"put {out_path.name} in a shared parent directory"
                )
            uid = row.utterance_id
            if uid in seen_ids:
                uid = f"{row.source}_{row.utterance_id}"
                suffix = 2
                while uid in seen_ids:
                    uid = f"{row.source}_{row.utterance_id}_{suffix}"
                    suffix += 1
            seen_ids.add(uid)
            rebased.append(
                row.model_copy(update={"utterance_id": uid, "audio_path": rel.as_posix()})
            )

    if max_hours_per_source is not None:
        max_seconds = max_hours_per_source * 3600.0
        rng = np.random.default_rng(seed)
        train_indices_by_source: dict[str, list[int]] = defaultdict(list)
        for idx, row in enumerate(rebased):
            if row.split == "train":
                train_indices_by_source[row.source].append(idx)

        drop_indices: set[int] = set()
        for source in sorted(train_indices_by_source):
            indices = train_indices_by_source[source]
            if sum(rebased[i].duration for i in indices) <= max_seconds:
                continue
            acc = 0.0
            kept: set[int] = set()
            for pos in rng.permutation(len(indices)):
                row_idx = indices[int(pos)]
                dur = rebased[row_idx].duration
                if acc + dur <= max_seconds:
                    kept.add(row_idx)
                    acc += dur
            drop_indices.update(i for i in indices if i not in kept)

        rebased = [row for idx, row in enumerate(rebased) if idx not in drop_indices]

    save(rebased, out_path)
    return out_path
