"""Optimal-Transport Conditional Flow Matching (OT-CFM) decoder using a masked 1D U-Net.

Learns a time-dependent velocity field `v(x_t, t | mu, spk)` transporting Gaussian noise `x_0`
along straight paths to normalized mel spectrograms `x_1`:
    x_t = (1 - (1 - sigma_min) * t) * x_0 + t * x_1
    u_t = x_1 - (1 - sigma_min) * x_0

Every block normalizes per frame across channels (never across time) and zeroes padded frames,
so changing the batch padding length never changes predictions on valid frames.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _frame_mask(max_len: int, lengths: Tensor, device: torch.device) -> Tensor:
    """`(B, max_len)` boolean mask: True on valid frames, False on padding."""
    return torch.arange(max_len, device=device) < lengths.to(device).unsqueeze(1)


def _sinusoidal_time(t: Tensor, dim: int) -> Tensor:
    """`(B,)` scalar times in `[0, 1]` -> `(B, dim)` sinusoidal embedding."""
    # Scale t by 1000 so low frequencies actually vary across t in [0, 1].
    half = dim // 2
    freqs = torch.exp(
        torch.arange(half, device=t.device, dtype=torch.float32)
        * (-math.log(10_000.0) / max(1, half))
    )
    angles = (t.float() * 1000.0).unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.zeros(t.shape[0], dim, device=t.device, dtype=torch.float32)
    emb[:, 0 : 2 * half : 2] = torch.sin(angles)
    emb[:, 1 : 2 * half : 2] = torch.cos(angles)
    return emb.to(t.dtype)


class _ChannelNorm(nn.Module):
    """Per-frame LayerNorm over channels for `(B, C, T)` tensors — independent of time padding."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class _MaskedResBlock1D(nn.Module):
    """Residual Conv1d block conditioned on `(time + speaker)` with strict frame masking."""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm1 = _ChannelNorm(out_ch)
        self.cond_proj = nn.Linear(cond_dim, out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = _ChannelNorm(out_ch)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: Tensor, cond: Tensor, mask: Tensor) -> Tensor:
        """`x`: `(B, in_ch, T)`, `cond`: `(B, cond_dim)`, `mask`: `(B, 1, T)`."""
        h = F.silu(self.norm1(self.conv1(x * mask)))
        h = (h + self.cond_proj(cond).unsqueeze(-1)) * mask
        h = self.drop(F.silu(self.norm2(self.conv2(h))))
        return (h + self.skip(x * mask)) * mask


class CFMDecoder(nn.Module):
    """2-stage masked 1D U-Net predicting OT-CFM velocity fields on `(B, T_mel, n_mels)`."""

    def __init__(
        self,
        n_mels: int = 80,
        channels: int = 128,
        speaker_dim: int = 0,
        dropout: float = 0.1,
        sigma_min: float = 1e-4,
    ) -> None:
        super().__init__()
        self.n_mels = n_mels
        self.sigma_min = sigma_min
        cond_dim = channels * 2
        self.time_dim = channels

        self.time_mlp = nn.Sequential(
            nn.Linear(channels, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.speaker_proj = nn.Linear(speaker_dim, cond_dim) if speaker_dim > 0 else None

        # Input concatenates noisy state x_t and aligned prior mu along the channel axis.
        self.in_conv = nn.Conv1d(2 * n_mels, channels, kernel_size=3, padding=1)

        self.down0 = _MaskedResBlock1D(channels, channels, cond_dim, dropout)
        self.downsample0 = nn.Conv1d(channels, channels * 2, kernel_size=3, stride=2, padding=1)
        self.down1 = _MaskedResBlock1D(channels * 2, channels * 2, cond_dim, dropout)
        self.downsample1 = nn.Conv1d(channels * 2, channels * 2, kernel_size=3, stride=2, padding=1)

        self.mid = _MaskedResBlock1D(channels * 2, channels * 2, cond_dim, dropout)
        # Bottleneck self-attention gives the flow decoder global sentence prosody and smooth
        # pitch/phrasing contours across seconds (as in Matcha-TTS), at 1/4 frame resolution.
        attn_layer = nn.TransformerEncoderLayer(
            d_model=channels * 2,
            nhead=4,
            dim_feedforward=channels * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.mid_attn = nn.TransformerEncoder(
            attn_layer, num_layers=2, norm=nn.LayerNorm(channels * 2), enable_nested_tensor=False
        )

        self.upsample1 = nn.Conv1d(channels * 2, channels * 2, kernel_size=3, padding=1)
        self.up1 = _MaskedResBlock1D(channels * 4, channels * 2, cond_dim, dropout)
        self.upsample0 = nn.Conv1d(channels * 2, channels, kernel_size=3, padding=1)
        self.up0 = _MaskedResBlock1D(channels * 2, channels, cond_dim, dropout)

        self.out_norm = _ChannelNorm(channels)
        self.out_conv = nn.Conv1d(channels, n_mels, kernel_size=1)

    def forward(
        self,
        x: Tensor,
        t: Tensor,
        mu: Tensor,
        mel_lengths: Tensor,
        spk_emb: Tensor | None = None,
    ) -> Tensor:
        """Predict velocity `(B, T_mel, n_mels)` at flow time `t` `(B,)` given aligned `mu`."""
        orig_len = x.shape[1]
        # Pad time to a multiple of 4 so 2 down/up stages divide and restore length cleanly.
        pad = (4 - orig_len % 4) % 4
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
            mu = F.pad(mu, (0, 0, 0, pad))

        padded_len = x.shape[1]
        len1 = (mel_lengths + 1) // 2
        len2 = (len1 + 1) // 2
        m0 = _frame_mask(padded_len, mel_lengths, x.device).unsqueeze(1).to(x.dtype)
        m1 = _frame_mask(padded_len // 2, len1, x.device).unsqueeze(1).to(x.dtype)
        m2 = _frame_mask(padded_len // 4, len2, x.device).unsqueeze(1).to(x.dtype)

        cond = self.time_mlp(_sinusoidal_time(t, self.time_dim))
        if self.speaker_proj is not None and spk_emb is not None:
            cond = cond + self.speaker_proj(spk_emb)

        # Channels-first `(B, 2 * n_mels, T_pad)` for 1D convolutions.
        h = torch.cat([x, mu], dim=-1).transpose(1, 2) * m0
        h = self.in_conv(h) * m0

        s0 = self.down0(h, cond, m0)
        h = self.downsample0(s0 * m0) * m1
        s1 = self.down1(h, cond, m1)
        h = self.downsample1(s1 * m1) * m2

        h = self.mid(h, cond, m2)
        m2_valid = _frame_mask(padded_len // 4, len2, x.device)
        h = self.mid_attn(h.transpose(1, 2), src_key_padding_mask=~m2_valid).transpose(1, 2) * m2

        h = F.interpolate(h, scale_factor=2, mode="nearest") * m1
        h = self.upsample1(h) * m1
        h = self.up1(torch.cat([h, s1], dim=1), cond, m1)

        h = F.interpolate(h, scale_factor=2, mode="nearest") * m0
        h = self.upsample0(h) * m0
        h = self.up0(torch.cat([h, s0], dim=1), cond, m0)

        out = self.out_conv(F.silu(self.out_norm(h)) * m0) * m0
        return out[:, :, :orig_len].transpose(1, 2)

    def compute_loss(
        self,
        x1: Tensor,
        mu: Tensor,
        mel_lengths: Tensor,
        spk_emb: Tensor | None = None,
    ) -> Tensor:
        """OT-CFM velocity MSE averaged over valid `(frame, mel_bin)` entries."""
        batch = x1.shape[0]
        t = torch.rand(batch, device=x1.device, dtype=x1.dtype)
        x0 = torch.randn_like(x1)
        t_view = t[:, None, None]
        one_minus_sigma = 1.0 - self.sigma_min

        x_t = (1.0 - one_minus_sigma * t_view) * x0 + t_view * x1
        u_t = x1 - one_minus_sigma * x0

        v = self.forward(x_t, t, mu, mel_lengths, spk_emb=spk_emb)
        mask = _frame_mask(x1.shape[1], mel_lengths, x1.device).unsqueeze(-1)
        sq_err = (v.float() - u_t.float()).pow(2) * mask
        return sq_err.sum() / (mask.sum() * x1.shape[-1]).clamp(min=1)

    @torch.no_grad()
    def sample(
        self,
        mu: Tensor,
        mel_lengths: Tensor,
        spk_emb: Tensor | None = None,
        n_steps: int = 10,
        temperature: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Euler ODE integration from `t = 0` to `t = 1` -> normalized `(B, T_mel, n_mels)`."""
        if n_steps <= 0:
            raise ValueError(f"n_steps must be positive, got {n_steps}")
        if temperature < 0:
            raise ValueError(f"temperature must be non-negative, got {temperature}")

        mask = _frame_mask(mu.shape[1], mel_lengths, mu.device).unsqueeze(-1).to(mu.dtype)
        if generator is not None and generator.device != mu.device:
            noise = torch.randn(mu.shape, device=generator.device, generator=generator).to(
                device=mu.device, dtype=mu.dtype
            )
        else:
            noise = torch.randn(mu.shape, device=mu.device, dtype=mu.dtype, generator=generator)
        x = noise * temperature * mask

        dt = 1.0 / n_steps
        batch = mu.shape[0]
        for step in range(n_steps):
            t = torch.full((batch,), step * dt, device=mu.device, dtype=mu.dtype)
            v = self.forward(x, t, mu, mel_lengths, spk_emb=spk_emb)
            x = (x + dt * v) * mask
        return x
