"""Log-mel spectrograms, written out in full because they are the input to everything else.

waveform -> overlapping windows -> |FFT| -> triangular mel filters -> log
"""

from dataclasses import dataclass
from functools import lru_cache

import torch
from torch import Tensor


@dataclass(frozen=True)
class MelConfig:
    sample_rate: int
    n_fft: int
    win_length: int
    hop_length: int
    n_mels: int
    f_max: float
    f_min: float = 0.0
    power: int = 2  # 2 = energy, 1 = magnitude
    floor: float = 1e-10


# 25 ms windows every 10 ms.
ASR_16K = MelConfig(16_000, 512, 400, 160, 80, f_max=8_000)
# The settings HiFi-GAN V1 was published with, so its vocoder can serve as a baseline.
TTS_22K = MelConfig(22_050, 1024, 1024, 256, 80, f_max=8_000, power=1, floor=1e-5)


def hz_to_mel(hz: Tensor) -> Tensor:
    """Slaney scale: linear below 1 kHz, logarithmic above, like perceived pitch."""
    log_step = torch.log(torch.tensor(6.4, dtype=torch.float64)) / 27
    return torch.where(
        hz < 1000, hz * 3 / 200, 15 + torch.log(hz.clamp(min=1e-9) / 1000) / log_step
    )


def mel_to_hz(mel: Tensor) -> Tensor:
    log_step = torch.log(torch.tensor(6.4, dtype=torch.float64)) / 27
    return torch.where(mel < 15, mel * 200 / 3, 1000 * torch.exp((mel - 15) * log_step))


@lru_cache
def mel_filters(config: MelConfig) -> Tensor:
    """(n_mels, n_fft // 2 + 1) triangles, each scaled to unit area."""
    if config.f_max > config.sample_rate / 2:
        raise ValueError("f_max is above the Nyquist frequency")
    bins = torch.linspace(0, config.sample_rate / 2, config.n_fft // 2 + 1, dtype=torch.float64)
    low, high = hz_to_mel(torch.tensor([config.f_min, config.f_max], dtype=torch.float64)).tolist()
    edges = mel_to_hz(torch.linspace(low, high, config.n_mels + 2, dtype=torch.float64))
    left, center, right = (e.unsqueeze(1) for e in (edges[:-2], edges[1:-1], edges[2:]))
    rising = (bins - left) / (center - left)
    falling = (right - bins) / (right - center)
    return (torch.minimum(rising, falling).clamp(min=0) * 2 / (right - left)).float()


def log_mel(waveform: Tensor, config: MelConfig) -> Tensor:
    """(..., samples) in [-1, 1] -> (..., n_mels, samples // hop_length)."""
    pad = config.n_fft - config.hop_length
    if waveform.shape[-1] <= pad:
        raise ValueError(f"need more than {pad} samples, got {waveform.shape[-1]}")
    flat = waveform.reshape(-1, 1, waveform.shape[-1])
    # Padding this much gives exactly one frame per hop, so frames line up with samples.
    flat = torch.nn.functional.pad(flat, (pad // 2, pad - pad // 2), mode="reflect").squeeze(1)
    spectrum = torch.stft(
        flat,
        config.n_fft,
        config.hop_length,
        config.win_length,
        window=torch.hann_window(config.win_length, device=waveform.device),
        center=False,
        return_complex=True,
    ).abs()
    mel = mel_filters(config).to(waveform.device) @ spectrum**config.power
    return mel.clamp(min=config.floor).log().reshape(*waveform.shape[:-1], config.n_mels, -1)
