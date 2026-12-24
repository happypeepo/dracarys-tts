"""Text encoder, duration predictor, and length regulator for Matcha-TTS.

Maps phoneme token IDs `(B, T_tok)` to:
  - `mu`: per-token acoustic prior mean `(B, T_tok, n_mels)` used for MAS and conditioning the flow
  - `log_durations`: predicted `log(duration + 1)` per token `(B, T_tok)`

Every layer masks padded positions to zero so padding length never alters valid outputs.
"""

import math

import torch
from torch import Tensor, nn


def _token_mask(max_len: int, lengths: Tensor, device: torch.device) -> Tensor:
    """`(B, max_len)` boolean mask: True for valid positions, False for padding."""
    return torch.arange(max_len, device=device) < lengths.to(device).unsqueeze(1)


def _sinusoidal_positions(
    length: int, dim: int, device: torch.device, dtype: torch.dtype
) -> Tensor:
    """`(1, length, dim)` fixed sinusoidal positional encoding."""
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    half = dim // 2
    freq = torch.exp(
        torch.arange(half, device=device, dtype=torch.float32)
        * (-math.log(10_000.0) / max(1, half))
    )
    angles = pos * freq.unsqueeze(0)
    emb = torch.zeros(length, dim, device=device, dtype=torch.float32)
    emb[:, 0 : 2 * half : 2] = torch.sin(angles)
    emb[:, 1 : 2 * half : 2] = torch.cos(angles)
    return emb.unsqueeze(0).to(dtype)


class DurationPredictor(nn.Module):
    """Two masked Conv1d blocks predicting `log(frames + 1)` per token from `(B, T_tok, hidden)`.

    Zeroing padded positions before every convolution keeps the last valid token identical whether
    or not trailing padding exists in the batch.
    """

    def __init__(self, hidden: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        self.norm1 = nn.LayerNorm(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        self.norm2 = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden, 1)

    def forward(self, h: Tensor, mask: Tensor) -> Tensor:
        """`h`: `(B, T_tok, hidden)`, `mask`: `(B, T_tok)` bool -> `(B, T_tok)`."""
        m = mask.unsqueeze(-1)
        x = h * m
        for conv, norm in ((self.conv1, self.norm1), (self.conv2, self.norm2)):
            x = conv(x.transpose(1, 2)).transpose(1, 2)
            x = self.drop(torch.relu(norm(x))) * m
        return (self.proj(x) * m).squeeze(-1)


class TextEncoder(nn.Module):
    """Transformer text encoder producing `(mu, log_durations)` for Matcha-TTS."""

    def __init__(
        self,
        vocab: int,
        n_mels: int,
        hidden: int = 192,
        layers: int = 6,
        heads: int = 2,
        speaker_dim: int = 0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden = hidden
        self.embed = nn.Embedding(vocab, hidden, padding_idx=0)
        self.speaker_proj = nn.Linear(speaker_dim, hidden) if speaker_dim > 0 else None
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=heads,
            dim_feedforward=hidden * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=layers, norm=nn.LayerNorm(hidden), enable_nested_tensor=False
        )
        self.proj_mu = nn.Linear(hidden, n_mels)
        self.duration_predictor = DurationPredictor(hidden, dropout=dropout)

    def forward(
        self, tokens: Tensor, token_lengths: Tensor, spk_emb: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """`(B, T_tok)` tokens -> `mu` `(B, T_tok, n_mels)` and `log_durations` `(B, T_tok)`."""
        valid = _token_mask(tokens.shape[1], token_lengths, tokens.device)
        m = valid.unsqueeze(-1)

        x = self.embed(tokens) * math.sqrt(self.hidden)
        x = x + _sinusoidal_positions(tokens.shape[1], self.hidden, x.device, x.dtype)
        if self.speaker_proj is not None and spk_emb is not None:
            x = x + self.speaker_proj(spk_emb).unsqueeze(1)
        x = x * m

        h = self.transformer(x, src_key_padding_mask=~valid) * m
        mu = self.proj_mu(h) * m
        # Stop gradients into the encoder so duration regression does not distort acoustic priors.
        log_durations = self.duration_predictor(h.detach(), valid)
        return mu, log_durations


def length_regulate(mu: Tensor, durations: Tensor) -> tuple[Tensor, Tensor]:
    """Expand token features `(B, T_tok, C)` by integer frame counts `(B, T_tok)`.

    Returns zero-padded `(B, max_T_mel, C)` and `mel_lengths` `(B,)` int64.
    """
    mel_lengths = durations.sum(dim=1).long()
    expanded = [
        torch.repeat_interleave(seq, dur.long(), dim=0)
        for seq, dur in zip(mu, durations, strict=True)
    ]
    if int(mel_lengths.max()) == 0:
        return mu.new_zeros((mu.shape[0], 0, mu.shape[2])), mel_lengths
    return nn.utils.rnn.pad_sequence(expanded, batch_first=True), mel_lengths
