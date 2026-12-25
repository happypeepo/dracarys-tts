"""Neural vocoding (HiFi-GAN) and a pure-PyTorch Griffin-Lim fallback.

Mel spectrograms discard phase, so turning a `(batch, frames, 80)` log-mel spectrogram back into a
22.05 kHz waveform means reconstructing 256 audio samples per frame together with coherent phase:

    Griffin-Lim : pseudo-inverse mel filterbank -> iterative STFT/iSTFT phase recovery
    HiFi-GAN    : transposed-conv upsampling + multi-receptive-field residual blocks, trained
                  against multi-period (MPD) and multi-scale (MSD) discriminators + mel L1 loss.
"""

import math
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils.parametrizations import spectral_norm, weight_norm

from ..audio.mel import TTS_22K, MelConfig, log_mel, mel_filters

LRELU_SLOPE = 0.1


def _wn_conv1d(*args, **kwargs) -> nn.Conv1d:
    conv = nn.Conv1d(*args, **kwargs)
    nn.init.normal_(conv.weight, 0.0, 0.01)
    return weight_norm(conv)


def _wn_conv_transpose1d(*args, **kwargs) -> nn.ConvTranspose1d:
    conv = nn.ConvTranspose1d(*args, **kwargs)
    nn.init.normal_(conv.weight, 0.0, 0.01)
    return weight_norm(conv)


@torch.no_grad()
def griffin_lim(mels: Tensor, config: MelConfig = TTS_22K, n_iter: int = 32) -> Tensor:
    """Invert log-mel `(frames, n_mels)` or `(batch, frames, n_mels)` to `(batch, samples)`.

    Pure-PyTorch fallback for inspecting acoustic-model spectrograms before HiFi-GAN is trained.
    """
    if n_iter < 1:
        raise ValueError("n_iter must be at least 1")
    if mels.ndim == 2:
        mels = mels.unsqueeze(0)
    if mels.ndim != 3 or mels.shape[-1] != config.n_mels:
        raise ValueError(f"expected (..., frames, {config.n_mels}), got {tuple(mels.shape)}")

    device = mels.device
    frames = mels.shape[1]
    n_samples = frames * config.hop_length

    # mel = filters @ |STFT|^power  =>  |STFT|^power ≈ pinv(filters) @ exp(log_mel).
    mel_linear = mels.float().exp().transpose(1, 2)  # (batch, n_mels, frames)
    pinv = torch.linalg.pinv(mel_filters(config).to(device, dtype=torch.float32), rcond=1e-3)
    power_spec = (pinv @ mel_linear).clamp(min=1e-5)
    magnitude = power_spec if config.power == 1 else power_spec ** (1.0 / config.power)

    # `torch.istft(..., center=True)` expects `n_samples // hop_length + 1` frames; replicating the
    # final frame avoids edge NOLA failures while keeping exact length `frames * hop_length`.
    magnitude = F.pad(magnitude, (0, 1), mode="replicate")
    window = torch.hann_window(config.win_length, device=device)

    # Deterministic random initial phase avoids coherent impulse artifacts at frame boundaries.
    gen = torch.Generator(device=device).manual_seed(0)
    angles = 2.0 * math.pi * torch.rand(magnitude.shape, generator=gen, device=device)
    complex_spec = torch.polar(magnitude, angles)

    for _ in range(n_iter):
        wav = torch.istft(
            complex_spec,
            n_fft=config.n_fft,
            hop_length=config.hop_length,
            win_length=config.win_length,
            window=window,
            center=True,
            length=n_samples,
        )
        est = torch.stft(
            wav,
            n_fft=config.n_fft,
            hop_length=config.hop_length,
            win_length=config.win_length,
            window=window,
            center=True,
            return_complex=True,
        )
        complex_spec = torch.polar(magnitude, est.angle())

    wav = torch.istft(
        complex_spec,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.win_length,
        window=window,
        center=True,
        length=n_samples,
    )
    peak = wav.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
    return (wav / peak).float()


class ResBlock(nn.Module):
    """Multi-receptive-field residual block with dilated 1D convolutions (HiFi-GAN Type 1)."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilations: tuple[int, ...] = (1, 3, 5),
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")
        self.convs1 = nn.ModuleList(
            [
                _wn_conv1d(
                    channels,
                    channels,
                    kernel_size,
                    dilation=d,
                    padding=d * (kernel_size - 1) // 2,
                )
                for d in dilations
            ]
        )
        self.convs2 = nn.ModuleList(
            [
                _wn_conv1d(
                    channels, channels, kernel_size, dilation=1, padding=(kernel_size - 1) // 2
                )
                for _ in dilations
            ]
        )

    def forward(self, x: Tensor) -> Tensor:
        # x: (batch, channels, time)
        for c1, c2 in zip(self.convs1, self.convs2, strict=True):
            xt = c1(F.leaky_relu(x, LRELU_SLOPE))
            xt = c2(F.leaky_relu(xt, LRELU_SLOPE))
            x = x + xt
        return x


class HiFiGANGenerator(nn.Module):
    """Compact HiFi-GAN generator: `(batch, frames, n_mels)` -> `(batch, frames * 256)`.

    Defaults follow HiFi-GAN V2 (`channels=128`) for fast Colab training; set `channels=512` for V1.
    """

    def __init__(
        self,
        n_mels: int = 80,
        channels: int = 128,
        upsample_rates: tuple[int, ...] = (8, 8, 2, 2),
        upsample_kernels: tuple[int, ...] = (16, 16, 4, 4),
        resblock_kernels: tuple[int, ...] = (3, 7, 11),
        resblock_dilations: tuple[int, ...] = (1, 3, 5),
    ) -> None:
        super().__init__()
        if len(upsample_rates) != len(upsample_kernels):
            raise ValueError("upsample_rates and upsample_kernels must have the same length")
        if math.prod(upsample_rates) != TTS_22K.hop_length:
            raise ValueError(
                f"prod(upsample_rates)={math.prod(upsample_rates)} must equal "
                f"TTS_22K.hop_length ({TTS_22K.hop_length})"
            )
        if channels % (2 ** len(upsample_rates)) != 0:
            raise ValueError(f"channels ({channels}) must be divisible by 2**{len(upsample_rates)}")

        self.conv_pre = _wn_conv1d(n_mels, channels, 7, padding=3)
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()

        ch = channels
        for rate, kernel in zip(upsample_rates, upsample_kernels, strict=True):
            if kernel < rate or (kernel - rate) % 2 != 0:
                raise ValueError(
                    f"upsample kernel ({kernel}) must be >= rate ({rate}) with even (kernel - rate)"
                )
            next_ch = ch // 2
            self.ups.append(
                _wn_conv_transpose1d(ch, next_ch, kernel, stride=rate, padding=(kernel - rate) // 2)
            )
            self.resblocks.append(
                nn.ModuleList(
                    [ResBlock(next_ch, rk, resblock_dilations) for rk in resblock_kernels]
                )
            )
            ch = next_ch

        self.conv_post = _wn_conv1d(ch, 1, 7, padding=3)

    def forward(self, mels: Tensor) -> Tensor:
        """`(batch, frames, n_mels)` -> `(batch, frames * 256)` float32 waveform in `[-1, 1]`."""
        x = self.conv_pre(mels.transpose(1, 2))  # (batch, channels, frames)
        for up, mrf in zip(self.ups, self.resblocks, strict=True):
            x = up(F.leaky_relu(x, LRELU_SLOPE))
            x = sum(block(x) for block in mrf) / len(mrf)
        x = self.conv_post(F.leaky_relu(x, LRELU_SLOPE))
        return torch.tanh(x).squeeze(1)


class PeriodDiscriminator(nn.Module):
    """Folds 1D audio into 2D `(B, 1, T // p, p)` so strided Conv2d inspects periodic harmonics."""

    def __init__(self, period: int, base_channels: int = 32) -> None:
        super().__init__()
        if period < 2:
            raise ValueError(f"period must be >= 2, got {period}")
        self.period = period
        widths = (
            base_channels,
            base_channels * 4,
            base_channels * 16,
            base_channels * 32,
            base_channels * 32,
        )
        strides = (3, 3, 3, 3, 1)
        in_ch = 1
        layers: list[nn.Module] = []
        for out_ch, stride in zip(widths, strides, strict=True):
            layers.append(
                weight_norm(nn.Conv2d(in_ch, out_ch, (5, 1), stride=(stride, 1), padding=(2, 0)))
            )
            in_ch = out_ch
        self.convs = nn.ModuleList(layers)
        self.conv_post = weight_norm(nn.Conv2d(in_ch, 1, (3, 1), padding=(1, 0)))

    def forward(self, wav: Tensor) -> tuple[Tensor, list[Tensor]]:
        x = wav.unsqueeze(1) if wav.ndim == 2 else wav  # (B, 1, T)
        if pad := (-x.shape[-1]) % self.period:
            x = F.pad(x, (0, pad), mode="reflect")
        x = x.reshape(x.shape[0], 1, x.shape[-1] // self.period, self.period)

        fmaps: list[Tensor] = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), LRELU_SLOPE)
            fmaps.append(x)
        x = self.conv_post(x)
        fmaps.append(x)
        return x.flatten(1), fmaps


class MultiPeriodDiscriminator(nn.Module):
    """Ensemble of `PeriodDiscriminator`s at prime periods to cover disjoint harmonic structures."""

    def __init__(
        self, periods: tuple[int, ...] = (2, 3, 5, 7, 11), base_channels: int = 32
    ) -> None:
        super().__init__()
        self.discriminators = nn.ModuleList(
            [PeriodDiscriminator(p, base_channels=base_channels) for p in periods]
        )

    def forward(self, wav: Tensor) -> tuple[list[Tensor], list[list[Tensor]]]:
        scores: list[Tensor] = []
        fmaps: list[list[Tensor]] = []
        for disc in self.discriminators:
            score, fmap = disc(wav)
            scores.append(score)
            fmaps.append(fmap)
        return scores, fmaps


class ScaleDiscriminator(nn.Module):
    """1D grouped-convolution discriminator operating on raw or average-pooled waveforms."""

    def __init__(self, *, use_spectral_norm: bool = False, base_channels: int = 32) -> None:
        super().__init__()
        norm = spectral_norm if use_spectral_norm else weight_norm
        c = base_channels
        # (out_channels, kernel, stride, groups) — grouped convs keep receptive fields wide & cheap.
        spec = (
            (c * 4, 15, 1, 1),
            (c * 4, 41, 2, 4),
            (c * 8, 41, 2, 16 if c >= 4 else 4),
            (c * 16, 41, 4, 16 if c >= 4 else 4),
            (c * 32, 41, 4, 16 if c >= 4 else 4),
            (c * 32, 41, 1, 16 if c >= 4 else 4),
            (c * 32, 5, 1, 1),
        )
        in_ch = 1
        layers: list[nn.Module] = []
        for out_ch, kernel, stride, groups in spec:
            layers.append(
                norm(
                    nn.Conv1d(
                        in_ch, out_ch, kernel, stride=stride, padding=kernel // 2, groups=groups
                    )
                )
            )
            in_ch = out_ch
        self.convs = nn.ModuleList(layers)
        self.conv_post = norm(nn.Conv1d(in_ch, 1, 3, padding=1))

    def forward(self, wav: Tensor) -> tuple[Tensor, list[Tensor]]:
        x = wav.unsqueeze(1) if wav.ndim == 2 else wav  # (B, 1, T)
        fmaps: list[Tensor] = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), LRELU_SLOPE)
            fmaps.append(x)
        x = self.conv_post(x)
        fmaps.append(x)
        return x.flatten(1), fmaps


class MultiScaleDiscriminator(nn.Module):
    """Evaluates consecutive 1x, 2x, 4x average-pooled scales to catch long-range envelopes."""

    def __init__(self, n_scales: int = 3, base_channels: int = 32) -> None:
        super().__init__()
        if n_scales < 1:
            raise ValueError("n_scales must be at least 1")
        self.discriminators = nn.ModuleList(
            [
                ScaleDiscriminator(use_spectral_norm=(i == 0), base_channels=base_channels)
                for i in range(n_scales)
            ]
        )
        self.pools = nn.ModuleList([nn.AvgPool1d(4, 2, padding=2) for _ in range(n_scales - 1)])

    def forward(self, wav: Tensor) -> tuple[list[Tensor], list[list[Tensor]]]:
        x = wav.unsqueeze(1) if wav.ndim == 2 else wav
        scores: list[Tensor] = []
        fmaps: list[list[Tensor]] = []
        for i, disc in enumerate(self.discriminators):
            if i > 0:
                x = self.pools[i - 1](x)
            score, fmap = disc(x)
            scores.append(score)
            fmaps.append(fmap)
        return scores, fmaps


def discriminator_loss(real_scores: list[Tensor], fake_scores: list[Tensor]) -> Tensor:
    """LSGAN discriminator objective: push real scores toward 1 and generated scores toward 0."""
    loss = real_scores[0].new_zeros(())
    for real, fake in zip(real_scores, fake_scores, strict=True):
        loss = loss + ((real - 1.0) ** 2).mean() + (fake**2).mean()
    return loss


def generator_adv_loss(fake_scores: list[Tensor]) -> Tensor:
    """LSGAN generator objective: push discriminator scores on generated audio toward 1."""
    loss = fake_scores[0].new_zeros(())
    for fake in fake_scores:
        loss = loss + ((fake - 1.0) ** 2).mean()
    return loss


def feature_matching_loss(real_fmaps: list[list[Tensor]], fake_fmaps: list[list[Tensor]]) -> Tensor:
    """L1 distance across every intermediate discriminator layer (real features detached)."""
    loss = real_fmaps[0][0].new_zeros(())
    for real_list, fake_list in zip(real_fmaps, fake_fmaps, strict=True):
        for real_f, fake_f in zip(real_list, fake_list, strict=True):
            loss = loss + F.l1_loss(fake_f, real_f.detach())
    return loss


def mel_l1_loss(real_wav: Tensor, fake_wav: Tensor, config: MelConfig = TTS_22K) -> Tensor:
    """L1 distance between ground-truth and generated log-mel spectrograms."""
    return F.l1_loss(log_mel(fake_wav, config), log_mel(real_wav, config))


def _translate_hifigan_v1_state(raw_sd: dict[str, Tensor], n_kernels: int = 3) -> dict[str, Tensor]:
    """Translate official jik876/hifi-gan `g_02500000` weights into `HiFiGANGenerator` keys."""
    out: dict[str, Tensor] = {}
    res_pat = re.compile(r"^resblocks\.(\d+)\.(.*)$")
    for key, val in raw_sd.items():
        m = res_pat.match(key)
        if m:
            idx = int(m.group(1))
            key = f"resblocks.{idx // n_kernels}.{idx % n_kernels}.{m.group(2)}"
        if key.endswith(".weight_g"):
            key = key[: -len(".weight_g")] + ".parametrizations.weight.original0"
        elif key.endswith(".weight_v"):
            key = key[: -len(".weight_v")] + ".parametrizations.weight.original1"
        out[key] = val
    return out


def load_vocoder_checkpoint(
    checkpoint: Path, device: torch.device
) -> tuple[HiFiGANGenerator, int | None, str]:
    """Load either a Category A `hv train vocoder` checkpoint or official MIT HiFi-GAN V1 Universal.

    Returns `(generator.eval(), step_or_None, category)` where `category` is `"A"` or `"B"`.
    """
    from .train_vocoder import VocoderTrainConfig, build_generator

    state = torch.load(Path(checkpoint), map_location=device, weights_only=True)
    if not isinstance(state, dict) or "generator" not in state:
        raise ValueError(f"unrecognized vocoder checkpoint format at {checkpoint}")

    if "config" in state:
        voc_cfg = VocoderTrainConfig.model_validate(state["config"])
        gen = build_generator(voc_cfg.model).to(device)
        gen.load_state_dict(state["generator"])
        gen.eval()
        return gen, state.get("step"), "A"

    # Official jik876/hifi-gan UNIVERSAL_V1 (`g_02500000`, MIT license, 22.05 kHz TTS_22K).
    gen = HiFiGANGenerator(
        n_mels=TTS_22K.n_mels,
        channels=512,
        upsample_rates=(8, 8, 2, 2),
        upsample_kernels=(16, 16, 4, 4),
        resblock_kernels=(3, 7, 11),
        resblock_dilations=(1, 3, 5),
    ).to(device)
    gen.load_state_dict(_translate_hifigan_v1_state(state["generator"]), strict=True)
    gen.eval()
    return gen, None, "B"
