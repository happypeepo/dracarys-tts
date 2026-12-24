"""Audio metadata and basic quality checks. Reads only; never modifies a recording."""

import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf
from pydantic import BaseModel, ConfigDict

LOSSLESS = {"WAV", "WAVEX", "FLAC"}
FLOOR_DB = -120.0


class AudioThresholds(BaseModel):
    """Limits for flags. Starting points, not validated against High Valyrian recordings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    min_duration: float = 0.5
    max_duration: float = 20.0
    max_clipped_ratio: float = 1e-4
    min_snr_db: float = 20.0
    min_speech_dbfs: float = -40.0
    max_edge_silence: float = 1.0
    silence_below_peak_db: float = 40.0


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return "sha256:" + hashlib.file_digest(f, "sha256").hexdigest()


def _db(x: np.ndarray | float) -> np.ndarray:
    return np.maximum(20 * np.log10(np.maximum(x, 1e-12)), FLOOR_DB)


def frame_levels(mono: np.ndarray, rate: int) -> np.ndarray:
    """RMS level in dBFS of consecutive 20 ms frames."""
    size = max(1, rate // 50)
    n = max(1, len(mono) // size)
    frames = np.resize(mono, size) if len(mono) < size else mono[: n * size]
    return _db(np.sqrt(np.mean(frames.reshape(n, size) ** 2, axis=1)))


def estimate_snr(levels: np.ndarray) -> float | None:
    """Loud frames (95th percentile) against quiet frames (10th), in dB.

    Needs some pause to measure the noise, so it returns None for very short clips and for
    clips padded with digital silence. It is a screening number, not a calibrated SNR.
    """
    quiet, loud = np.percentile(levels, [10, 95])
    if len(levels) < 10 or quiet <= FLOOR_DB:
        return None
    signal = 10 ** (loud / 10) - 10 ** (quiet / 10)
    return float(10 * np.log10(max(signal, 1e-12)) - quiet)


def inspect_audio(path: str | Path, thresholds: AudioThresholds | None = None) -> dict:
    """Metadata, quality metrics and the names of any failed checks, as JSON-ready values."""
    t = thresholds or AudioThresholds()
    path = Path(path)
    info = sf.info(path)
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    meta = {
        "path": str(path),
        "format": info.format,
        "subtype": info.subtype,
        "sample_rate": rate,
        "channels": info.channels,
        "duration": round(len(samples) / rate, 6),
        "checksum": sha256(path),
    }
    if not len(samples):
        return meta | {"metrics": {}, "flags": ["empty"]}
    if not np.isfinite(samples).all():
        return meta | {"metrics": {}, "flags": ["non_finite_samples"]}

    mono = samples.mean(axis=1)
    levels = frame_levels(mono, rate)
    # Silence is far below the peak, or close to the background noise when that is louder.
    peak, noise = levels.max(), np.percentile(levels, 10)
    limit = max(peak - t.silence_below_peak_db, min(noise + 10, peak - 10), FLOOR_DB)
    active = np.flatnonzero(levels > limit)
    frame_seconds = max(1, rate // 50) / rate
    # Full-scale samples in runs of three or more: one lone peak at 1.0 is not clipping.
    full = np.abs(samples) >= 0.999
    runs = full[2:] & full[1:-1] & full[:-2]
    snr = estimate_snr(levels)
    metrics = {
        "peak_dbfs": round(float(_db(np.abs(samples).max())), 2),
        "speech_dbfs": round(float(levels[active].mean()), 2) if len(active) else FLOOR_DB,
        "clipped_ratio": round(float(runs.any(axis=1).mean()), 6) if len(runs) else 0.0,
        "dc_offset": round(float(mono.mean()), 6),
        "snr_db_estimate": None if snr is None else round(snr, 1),
        "silence_ratio": round(1 - len(active) / len(levels), 4),
        "leading_silence": round(float(active[0] * frame_seconds), 3) if len(active) else None,
        "trailing_silence": round(float((len(levels) - 1 - active[-1]) * frame_seconds), 3)
        if len(active)
        else None,
    }
    checks = {
        "lossy_format": info.format not in LOSSLESS,
        "not_mono": info.channels != 1,
        "too_short": meta["duration"] < t.min_duration,
        "too_long": meta["duration"] > t.max_duration,
        "silent": not len(active),
        "clipping": metrics["clipped_ratio"] > t.max_clipped_ratio,
        "low_level": metrics["speech_dbfs"] < t.min_speech_dbfs,
        "low_snr": snr is not None and snr < t.min_snr_db,
        "edge_silence": max(metrics["leading_silence"] or 0, metrics["trailing_silence"] or 0)
        > t.max_edge_silence,
    }
    return meta | {"metrics": metrics, "flags": [name for name, bad in checks.items() if bad]}
