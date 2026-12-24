import numpy as np
import pytest
import soundfile as sf

from hv_speech.audio.inspect import inspect_audio
from hv_speech.data.manifest import Utterance, save
from hv_speech.linguistics.text import normalize
from hv_speech.linguistics.tokenizer import text_to_symbols


def tone(seconds=1.0, rate=16_000, hz=220.0, noise=1e-3, pause=0.2, seed=0):
    """A tone between two noisy pauses. Stands in for speech; it is not speech."""
    t = np.arange(round(seconds * rate)) / rate
    wave = 0.3 * np.sin(2 * np.pi * hz * t) * ((t > pause) & (t < seconds - pause))
    return (wave + noise * np.random.default_rng(seed).standard_normal(len(t))).astype("float32")


@pytest.fixture
def make_manifest(tmp_path):
    """Build a manifest from (text, overrides) pairs, with matching audio files."""

    def make(*specs):
        rows = []
        for i, (text, overrides) in enumerate(specs):
            path = tmp_path / "audio" / f"{i}.flac"
            path.parent.mkdir(exist_ok=True)
            sf.write(path, tone(hz=200 + 10 * i, seed=i), 16_000)
            info = inspect_audio(path)
            row = Utterance(
                utterance_id=f"utt-{i}",
                audio_path=f"audio/{i}.flac",
                raw_text=text,
                normalized_text=normalize(text),
                phonemes="".join(text_to_symbols(text)),
                speaker_id=f"spk-{i}",
                language="high_valyrian",
                sample_rate=info["sample_rate"],
                duration=info["duration"],
                source="original-recordings",
                license="CC0-1.0",
                consent_status="not_required",
                split="train",
                synthetic=False,
                checksum=info["checksum"],
            )
            rows.append(row.model_copy(update=overrides))
        save(rows, tmp_path / "manifest.jsonl")
        return tmp_path / "manifest.jsonl"

    return make
