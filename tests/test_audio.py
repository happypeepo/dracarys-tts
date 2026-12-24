import numpy as np
import pytest
import soundfile as sf
import torch
from conftest import tone

from hv_speech.audio.inspect import inspect_audio
from hv_speech.audio.mel import ASR_16K, TTS_22K, hz_to_mel, log_mel, mel_filters, mel_to_hz


def write(path, wave, rate=16_000, **kwargs):
    sf.write(path, wave, rate, **kwargs)
    return inspect_audio(path)


def test_clean_clip_has_no_flags(tmp_path):
    r = write(tmp_path / "a.wav", tone())
    assert r["flags"] == []
    assert (r["sample_rate"], r["channels"], r["duration"]) == (16_000, 1, 1.0)
    assert r["metrics"]["leading_silence"] == pytest.approx(0.2, abs=0.03)
    assert r["metrics"]["trailing_silence"] == pytest.approx(0.2, abs=0.03)


@pytest.mark.parametrize("target", [10, 20, 30])
def test_snr_estimate_tracks_known_snr(tmp_path, target):
    noise = (0.3 / np.sqrt(2)) / 10 ** (target / 20)
    r = write(tmp_path / "a.wav", tone(seconds=2, noise=noise), subtype="FLOAT")
    assert r["metrics"]["snr_db_estimate"] == pytest.approx(target, abs=1.5)
    assert ("low_snr" in r["flags"]) == (target < 20 or r["metrics"]["snr_db_estimate"] < 20)


@pytest.mark.parametrize(
    ("wave", "flag"),
    [
        (np.clip(tone() * 10, -1, 1), "clipping"),
        (np.stack([tone(), tone()], axis=1), "not_mono"),
        (tone(seconds=0.3, pause=0.05), "too_short"),
        (np.zeros(16_000, "float32"), "silent"),
        (np.zeros(0, "float32"), "empty"),
        (tone() * 0.01, "low_level"),
        (tone(seconds=4, pause=1.5), "edge_silence"),
    ],
)
def test_defects_are_flagged(tmp_path, wave, flag):
    assert flag in write(tmp_path / "a.wav", wave)["flags"]


@pytest.mark.parametrize("noise", [1e-3, 3e-3, 1e-2, 3e-2])
def test_edge_silence_is_found_in_noisy_recordings(tmp_path, noise):
    r = write(tmp_path / "a.wav", tone(seconds=8, pause=3, noise=noise), subtype="FLOAT")
    assert r["metrics"]["leading_silence"] == pytest.approx(3, abs=0.05)
    assert "edge_silence" in r["flags"] and "low_level" not in r["flags"]


def test_clip_without_pauses_has_no_silence(tmp_path):
    r = write(tmp_path / "a.wav", tone(pause=-1))
    assert r["metrics"]["silence_ratio"] == 0


def test_non_finite_samples_are_flagged(tmp_path):
    wave = tone()
    wave[5] = np.nan
    assert write(tmp_path / "a.wav", wave, subtype="FLOAT")["flags"] == ["non_finite_samples"]


@pytest.mark.parametrize("config", [ASR_16K, TTS_22K])
def test_pure_tone_lands_in_the_right_mel_band(config):
    hz = 1000.0
    t = torch.arange(config.sample_rate) / config.sample_rate
    mel = log_mel(torch.sin(2 * torch.pi * hz * t), config)
    assert mel.shape == (80, config.sample_rate // config.hop_length)
    edges = hz_to_mel(torch.tensor([0.0, config.f_max], dtype=torch.float64))
    centers = mel_to_hz(torch.linspace(*edges.tolist(), config.n_mels + 2, dtype=torch.float64))
    nearest = (centers[1:-1] - hz).abs().argmin()
    assert abs(mel.mean(dim=1).argmax() - nearest) <= 1


def test_mel_batches_and_scale_inverts():
    wave = torch.randn(3, 8_000, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(log_mel(wave, ASR_16K)[1], log_mel(wave[1], ASR_16K), atol=1e-5)
    hz = torch.tensor([0.0, 440, 1000, 7999], dtype=torch.float64)
    assert torch.allclose(mel_to_hz(hz_to_mel(hz)), hz)
    assert (mel_filters(ASR_16K).sum(dim=1) > 0).all()  # no dead bands
    with pytest.raises(ValueError, match="samples"):
        log_mel(torch.zeros(100), ASR_16K)
