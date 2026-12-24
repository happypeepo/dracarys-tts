import numpy as np
import pytest
import soundfile as sf
import torch
from conftest import tone

from hv_speech.asr.model import CTCModel, ctc_loss
from hv_speech.audio.inspect import inspect_audio
from hv_speech.audio.mel import ASR_16K, TTS_22K, log_mel
from hv_speech.data.loader import SpeechLoader
from hv_speech.data.manifest import Utterance, save
from hv_speech.linguistics import tokenizer
from hv_speech.linguistics.g2p import STRESS
from hv_speech.linguistics.text import PAUSES, normalize


def _wav_manifest(tmp_path, specs, *, rate=16_000):
    """Write short generated WAV files and a matching manifest.jsonl."""
    rows = []
    audio_dir = tmp_path / "wav"
    audio_dir.mkdir(exist_ok=True)
    for i, (seconds, text, overrides) in enumerate(specs):
        path = audio_dir / f"clip_{i:02d}.wav"
        wave = tone(seconds=seconds, rate=rate, hz=200 + 15 * i, pause=min(0.05, seconds / 5),
                    seed=i)  # fmt: skip
        sf.write(path, wave, rate, subtype="FLOAT")
        info = inspect_audio(path)
        lang = overrides.get("language", "high_valyrian")
        row = Utterance(
            utterance_id=f"utt-{i:02d}",
            audio_path=f"wav/clip_{i:02d}.wav",
            raw_text=text,
            normalized_text=normalize(text) if lang == "high_valyrian" else text.lower(),
            phonemes="".join(tokenizer.text_to_symbols(text)) if lang == "high_valyrian" else None,
            speaker_id=f"spk-{i % 3}",
            language=lang,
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
    manifest_path = tmp_path / "manifest.jsonl"
    save(rows, manifest_path)
    return manifest_path


def test_loads_wavs_computes_log_mel_and_zero_pads(tmp_path):
    specs = [(0.3, "issa", {}), (0.6, "daor", {}), (0.9, "valar", {})]
    manifest = _wav_manifest(tmp_path, specs)
    loader = SpeechLoader(manifest, ASR_16K, batch_size=3, shuffle=False)
    assert len(loader) == 1

    [batch] = list(loader)
    expected_lengths = [round(s * ASR_16K.sample_rate) // ASR_16K.hop_length for s, _, _ in specs]
    assert batch.mels.shape == (3, max(expected_lengths), ASR_16K.n_mels)
    assert batch.mel_lengths.tolist() == expected_lengths
    assert batch.tokens is None and batch.token_lengths is None

    for idx, (u, length) in enumerate(zip(batch.utterances, expected_lengths, strict=True)):
        wave, _ = sf.read(tmp_path / u.audio_path, dtype="float32")
        expected = log_mel(torch.from_numpy(wave), ASR_16K).T
        torch.testing.assert_close(batch.mels[idx, :length], expected)
        if length < batch.mels.shape[1]:
            assert (batch.mels[idx, length:] == 0).all()


def test_batches_clips_of_similar_length_and_keeps_partial_batch(tmp_path):
    # Deliberately scramble short, medium and long durations in the manifest.
    durations = [2.0, 0.3, 1.0, 2.1, 0.35, 1.05, 2.05, 0.32, 1.02, 0.34]
    specs = [(d, "issa", {}) for d in durations]
    manifest = _wav_manifest(tmp_path, specs)

    loader = SpeechLoader(manifest, ASR_16K, batch_size=4, seed=7)
    batches = list(loader)
    assert len(batches) == len(loader) == 3
    assert sorted(len(b.utterances) for b in batches) == [2, 4, 4]

    seen = [u.utterance_id for b in batches for u in b.utterances]
    assert sorted(seen) == [f"utt-{i:02d}" for i in range(len(durations))]

    # Each batch should hold clips from one tight duration band, not mix 0.3 s with 2.0 s.
    for batch in batches:
        durs = [u.duration for u in batch.utterances]
        assert max(durs) - min(durs) < 1.1

    # Multi-pool bucketing also covers every item once with no duplicates.
    multi = SpeechLoader(manifest, ASR_16K, batch_size=2, seed=7, pool_batches=2)
    multi_ids = [u.utterance_id for b in multi for u in b.utterances]
    assert sorted(multi_ids) == [f"utt-{i:02d}" for i in range(len(durations))]


def test_same_seed_reproduces_exact_order_and_different_seed_or_epoch_changes_it(tmp_path):
    durations = [0.25 + 0.1 * i for i in range(16)]
    manifest = _wav_manifest(tmp_path, [(d, "issa", {}) for d in durations])

    a = SpeechLoader(manifest, ASR_16K, batch_size=2, seed=42)
    b = SpeechLoader(manifest, ASR_16K, batch_size=2, seed=42)
    batches_a, batches_b = list(a), list(b)

    ids_a = [[u.utterance_id for u in batch.utterances] for batch in batches_a]
    ids_b = [[u.utterance_id for u in batch.utterances] for batch in batches_b]
    assert ids_a == ids_b
    for ba, bb in zip(batches_a, batches_b, strict=True):
        assert torch.equal(ba.mels, bb.mels)
        assert torch.equal(ba.mel_lengths, bb.mel_lengths)

    other_seed = [[u.utterance_id for u in batch.utterances]
                  for batch in SpeechLoader(manifest, ASR_16K, batch_size=2, seed=99)]  # fmt: skip
    next_epoch = [[u.utterance_id for u in batch.utterances] for batch in a.iter_batches(epoch=1)]
    assert ids_a != other_seed
    assert ids_a != next_epoch

    # Unshuffled eval order ignores the seed and sorts shortest to longest.
    eval_a = SpeechLoader(manifest, ASR_16K, batch_size=4, seed=1, shuffle=False).plan()
    eval_b = SpeechLoader(manifest, ASR_16K, batch_size=4, seed=9, shuffle=False).plan()
    assert eval_a == eval_b
    flat = [i for batch in eval_a for i in batch]
    assert flat == list(range(16))


def test_split_filtering_and_tts_22k_mel_settings(tmp_path):
    specs = [
        (0.4, "Valar morghūlis.", {"split": "train"}),
        (0.5, "Issa daor!", {"split": "validation"}),
        (0.6, "Sōvēs.", {"split": "train"}),
    ]
    manifest = _wav_manifest(tmp_path, specs, rate=TTS_22K.sample_rate)

    train_loader = SpeechLoader(manifest, TTS_22K, batch_size=4, split="train", shuffle=False)
    val_loader = SpeechLoader(manifest, TTS_22K, batch_size=4, split="validation", shuffle=False)

    [train_batch] = list(train_loader)
    [val_batch] = list(val_loader)
    assert [u.utterance_id for u in train_batch.utterances] == ["utt-00", "utt-02"]
    assert [u.utterance_id for u in val_batch.utterances] == ["utt-01"]
    assert train_batch.mels.shape[2] == TTS_22K.n_mels

    wave, _ = sf.read(tmp_path / val_batch.utterances[0].audio_path, dtype="float32")
    torch.testing.assert_close(val_batch.mels[0], log_mel(torch.from_numpy(wave), TTS_22K).T)


def test_optional_encoder_and_ctc_model_forward_backward(tmp_path):
    specs = [(0.5, "Issa.", {}), (0.8, "Valar morghūlis.", {})]
    manifest = _wav_manifest(tmp_path, specs)

    def encode_ctc(u: Utterance) -> list[int]:
        assert u.phonemes is not None
        return tokenizer.encode(
            [s for s in tokenizer.split(u.phonemes) if s != STRESS and s not in PAUSES]
        )

    loader = SpeechLoader(manifest, ASR_16K, batch_size=2, shuffle=False, encode=encode_ctc)
    [batch] = list(loader)
    assert batch.tokens is not None and batch.token_lengths is not None
    assert batch.tokens.shape == (2, int(batch.token_lengths.max()))
    short_len = int(batch.token_lengths[0])
    assert (batch.tokens[0, short_len:] == 0).all()

    torch.manual_seed(0)
    model = CTCModel(n_mels=ASR_16K.n_mels, vocab=len(tokenizer.SYMBOLS), channels=8, hidden=16,
                     layers=1)  # fmt: skip
    log_probs, out_lengths = model(batch.mels, batch.mel_lengths)
    targets = [t[:n].tolist() for t, n in zip(batch.tokens, batch.token_lengths, strict=True)]
    loss = ctc_loss(log_probs, out_lengths, targets)
    assert torch.isfinite(loss)
    loss.backward()


def test_stereo_wav_is_mixed_to_mono_and_english_works_without_phonemes(tmp_path):
    specs = [(0.4, "hello world", {"language": "english"})]
    manifest = _wav_manifest(tmp_path, specs)
    wav_path = tmp_path / "wav" / "clip_00.wav"
    left = tone(seconds=0.4, rate=16_000, hz=220.0, pause=0.05, seed=0)
    right = tone(seconds=0.4, rate=16_000, hz=440.0, pause=0.05, seed=1)
    sf.write(wav_path, np.stack([left, right], axis=1), 16_000, subtype="FLOAT")

    [batch] = list(SpeechLoader(manifest, ASR_16K, batch_size=1, shuffle=False))
    expected = log_mel(torch.from_numpy((left + right) / 2), ASR_16K).T
    torch.testing.assert_close(batch.mels[0], expected)


def test_rejects_invalid_arguments_and_corrupt_audio(tmp_path):
    manifest = _wav_manifest(tmp_path, [(0.4, "issa", {})])

    with pytest.raises(ValueError, match="batch_size"):
        SpeechLoader(manifest, ASR_16K, batch_size=0)
    with pytest.raises(ValueError, match="pool_batches"):
        SpeechLoader(manifest, ASR_16K, batch_size=1, pool_batches=0)
    with pytest.raises(ValueError, match="seed"):
        SpeechLoader(manifest, ASR_16K, batch_size=1, seed=-1)
    with pytest.raises(ValueError, match="max_rows"):
        SpeechLoader(manifest, ASR_16K, batch_size=1, max_rows=0)
    with pytest.raises(ValueError, match="no utterances"):
        SpeechLoader(manifest, ASR_16K, batch_size=1, split="test")
    with pytest.raises(ValueError, match="sample_rate"):
        SpeechLoader(manifest, TTS_22K, batch_size=1)

    loader = SpeechLoader(manifest, ASR_16K, batch_size=1, shuffle=False)
    with pytest.raises(ValueError, match="epoch"):
        loader.plan(epoch=-1)

    # Empty encoded target fails loudly with utterance id.
    empty_enc = SpeechLoader(manifest, ASR_16K, batch_size=1, encode=lambda _: [])
    with pytest.raises(ValueError, match="utt-00"):
        list(empty_enc)

    # Too-short WAV fails with utterance id.
    wav_path = tmp_path / "wav" / "clip_00.wav"
    sf.write(wav_path, np.zeros(100, dtype="float32"), 16_000)
    with pytest.raises(ValueError, match="utt-00.*samples"):
        list(loader)

    # Actual WAV sample rate mismatch is caught even if manifest claims 16 kHz.
    sf.write(wav_path, tone(seconds=0.4, rate=22_050), 22_050)
    with pytest.raises(ValueError, match="utt-00.*22050 Hz"):
        list(loader)

    # Missing WAV raises FileNotFoundError.
    wav_path.unlink()
    with pytest.raises(FileNotFoundError):
        list(loader)
