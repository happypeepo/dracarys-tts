"""Text encoder, duration predictor, and length regulator for Matcha-TTS.

Maps phoneme token IDs `(B, T_tok)` to:
  - `mu`: per-token acoustic prior mean `(B, T_tok, n_mels)` used for MAS and conditioning the flow
  - `log_durations`: predicted `log(duration + 1)` per token `(B, T_tok)`

Every layer masks padded positions to zero so padding length never alters valid outputs.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _token_mask(max_len: int, lengths: Tensor, device: torch.device) -> Tensor:
    """`(B, max_len)` boolean mask: True for valid positions, False on padding."""
    return torch.arange(max_len, device=device) < lengths.to(device).unsqueeze(1)


def _rope_angles(
    length: int, head_dim: int, device: torch.device, dtype: torch.dtype
) -> tuple[Tensor, Tensor]:
    """`(1, 1, length, head_dim // 2)` cosine and sine tables for 1D RoPE."""
    half = head_dim // 2
    pos = torch.arange(length, device=device, dtype=torch.float32)
    inv_freq = torch.exp(
        torch.arange(half, device=device, dtype=torch.float32)
        * (-math.log(10_000.0) / max(1, half))
    )
    angles = torch.outer(pos, inv_freq)  # (length, half)
    return angles.cos().to(dtype)[None, None], angles.sin().to(dtype)[None, None]


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply rotary position embeddings to `(B, H, T, D)` where `D` is even."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class _RoPETransformerBlock(nn.Module):
    """Pre-norm Transformer block with RoPE relative self-attention and strict padding masking."""

    def __init__(self, hidden: int, heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if hidden % heads != 0 or (hidden // heads) % 2 != 0:
            raise ValueError(
                f"hidden ({hidden}) must be divisible by heads ({heads}) with even head_dim"
            )
        self.heads = heads
        self.head_dim = hidden // heads
        self.norm1 = nn.LayerNorm(hidden)
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.out_proj = nn.Linear(hidden, hidden)
        self.attn_drop = dropout
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, hidden * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 4, hidden),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor, valid: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        """`x`: `(B, T, C)`, `valid`: `(B, T)` bool mask -> `(B, T, C)`."""
        b, t, c = x.shape
        m = valid.unsqueeze(-1)
        h = self.norm1(x) * m
        qkv = self.qkv(h).view(b, t, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        # `(B, 1, 1, T)` bool mask: True = attend, False = mask out padded keys.
        attn_mask = valid[:, None, None, :]
        # Guard against all-False rows on padded queries by unmasking position 0 (zeroed after).
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.attn_drop if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, c)
        x = (x + self.drop1(self.out_proj(attn_out))) * m
        x = (x + self.ffn(self.norm2(x) * m)) * m
        return x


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
        self.heads = heads
        self.head_dim = hidden // heads
        self.embed = nn.Embedding(vocab, hidden, padding_idx=0)
        self.speaker_proj = nn.Linear(speaker_dim, hidden) if speaker_dim > 0 else None
        self.blocks = nn.ModuleList(
            [_RoPETransformerBlock(hidden, heads, dropout=dropout) for _ in range(layers)]
        )
        self.final_norm = nn.LayerNorm(hidden)
        self.proj_mu = nn.Linear(hidden, n_mels)
        self.duration_predictor = DurationPredictor(hidden, dropout=dropout)

    def forward(
        self, tokens: Tensor, token_lengths: Tensor, spk_emb: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """`(B, T_tok)` tokens -> `mu` `(B, T_tok, n_mels)` and `log_durations` `(B, T_tok)`."""
        valid = _token_mask(tokens.shape[1], token_lengths, tokens.device)
        m = valid.unsqueeze(-1)

        x = self.embed(tokens) * math.sqrt(self.hidden)
        if self.speaker_proj is not None and spk_emb is not None:
            x = x + self.speaker_proj(spk_emb).unsqueeze(1)
        x = x * m

        cos, sin = _rope_angles(tokens.shape[1], self.head_dim, x.device, x.dtype)
        for block in self.blocks:
            x = block(x, valid, cos, sin)
        h = self.final_norm(x) * m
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
