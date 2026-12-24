"""Matcha-TTS acoustic model: TextEncoder + MAS + OT-CFM 1D U-Net decoder.

Accepts raw `TTS_22K` log-mel spectrograms `(B, T_mel, n_mels)` during training, normalizes them
with stored `mel_mean`/`mel_std` buffers (saved inside `state_dict`), and denormalizes outputs
back to `TTS_22K` log-mel scale inside `synthesize()`.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .decoder import CFMDecoder
from .encoder import TextEncoder, length_regulate
from .mas import monotonic_alignment_search


def _mask(max_len: int, lengths: Tensor, device: torch.device) -> Tensor:
    return torch.arange(max_len, device=device) < lengths.to(device).unsqueeze(1)


class MatchaTTS(nn.Module):
    """Non-autoregressive phoneme-to-mel acoustic model trained with MAS + OT-CFM."""

    def __init__(
        self,
        vocab: int,
        n_mels: int = 80,
        hidden: int = 192,
        encoder_layers: int = 6,
        encoder_heads: int = 2,
        decoder_channels: int = 128,
        n_speakers: int = 1,
        speaker_dim: int = 64,
        dropout: float = 0.1,
        sigma_min: float = 1e-4,
    ) -> None:
        super().__init__()
        if n_speakers <= 0:
            raise ValueError(f"n_speakers must be positive, got {n_speakers}")
        self.vocab = vocab
        self.n_mels = n_mels
        self.n_speakers = n_speakers

        eff_speaker_dim = speaker_dim if n_speakers > 1 else 0
        self.speaker_emb = nn.Embedding(n_speakers, speaker_dim) if n_speakers > 1 else None
        self.encoder = TextEncoder(
            vocab=vocab,
            n_mels=n_mels,
            hidden=hidden,
            layers=encoder_layers,
            heads=encoder_heads,
            speaker_dim=eff_speaker_dim,
            dropout=dropout,
        )
        self.decoder = CFMDecoder(
            n_mels=n_mels,
            channels=decoder_channels,
            speaker_dim=eff_speaker_dim,
            dropout=dropout,
            sigma_min=sigma_min,
        )
        self.register_buffer("mel_mean", torch.zeros(n_mels))
        self.register_buffer("mel_std", torch.ones(n_mels))

    def set_mel_stats(self, mean: Tensor, std: Tensor) -> None:
        """Store dataset-level per-bin log-mel mean and std inside the checkpointed buffers."""
        if mean.shape != (self.n_mels,) or std.shape != (self.n_mels,):
            raise ValueError(
                f"expected mel stats of shape ({self.n_mels},), got {tuple(mean.shape)} and "
                f"{tuple(std.shape)}"
            )
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
            raise ValueError("mel_mean and mel_std must be finite")
        self.mel_mean.copy_(mean.to(device=self.mel_mean.device, dtype=self.mel_mean.dtype))
        self.mel_std.copy_(
            std.to(device=self.mel_std.device, dtype=self.mel_std.dtype).clamp(min=1e-5)
        )

    def _speaker_embedding(self, speaker_ids: Tensor | None) -> Tensor | None:
        if self.speaker_emb is None:
            return None
        if speaker_ids is None:
            raise ValueError("speaker_ids must be provided when n_speakers > 1")
        return self.speaker_emb(speaker_ids)

    def forward(
        self,
        tokens: Tensor,
        token_lengths: Tensor,
        mels: Tensor,
        mel_lengths: Tensor,
        speaker_ids: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute prior NLL, duration MSE, OT-CFM velocity MSE, and MAS durations."""
        spk_emb = self._speaker_embedding(speaker_ids)
        tok_mask = _mask(tokens.shape[1], token_lengths, tokens.device)
        mel_mask = _mask(mels.shape[1], mel_lengths, mels.device)

        # Normalize raw TTS_22K log-mels to zero mean / unit variance and keep padding at zero.
        x1 = ((mels - self.mel_mean) / self.mel_std) * mel_mask.unsqueeze(-1)

        mu_tok, log_durations = self.encoder(tokens, token_lengths, spk_emb=spk_emb)

        # Pairwise unit-variance Gaussian log-likelihood `(B, T_tok, T_mel)` without a 4D tensor:
        # ||x - mu||^2 = ||mu||^2 + ||x||^2 - 2 * mu @ x^T.
        with torch.no_grad():
            x_f = x1.detach().float()
            mu_f = mu_tok.detach().float()
            sq_dist = (
                mu_f.pow(2).sum(dim=-1, keepdim=True)
                + x_f.pow(2).sum(dim=-1).unsqueeze(1)
                - 2.0 * torch.bmm(mu_f, x_f.transpose(1, 2))
            )
            log_prob = -0.5 * (sq_dist + self.n_mels * math.log(2.0 * math.pi))
            durations = monotonic_alignment_search(log_prob, token_lengths, mel_lengths)

        mu_mel, _ = length_regulate(mu_tok, durations)
        if mu_mel.shape[1] < mels.shape[1]:
            mu_mel = F.pad(mu_mel, (0, 0, 0, mels.shape[1] - mu_mel.shape[1]))

        prior_nll = 0.5 * ((x1.float() - mu_mel.float()).pow(2) + math.log(2.0 * math.pi))
        prior_loss = (prior_nll * mel_mask.unsqueeze(-1)).sum() / (
            mel_mask.sum() * self.n_mels
        ).clamp(min=1)

        target_log_dur = torch.log(durations.float() + 1.0)
        duration_loss = (
            (log_durations.float() - target_log_dur).pow(2) * tok_mask
        ).sum() / tok_mask.sum().clamp(min=1)

        flow_loss = self.decoder.compute_loss(x1, mu_mel, mel_lengths, spk_emb=spk_emb)
        loss = prior_loss + duration_loss + flow_loss
        return {
            "loss": loss,
            "prior_loss": prior_loss,
            "duration_loss": duration_loss,
            "flow_loss": flow_loss,
            "durations": durations,
        }

    @torch.no_grad()
    def synthesize(
        self,
        tokens: Tensor,
        token_lengths: Tensor,
        *,
        speaker_ids: Tensor | None = None,
        n_steps: int = 10,
        length_scale: float = 1.0,
        temperature: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Generate denormalized `(B, T_mel, n_mels)` log-mel spectrograms and `mel_lengths`."""
        if length_scale <= 0:
            raise ValueError(f"length_scale must be positive, got {length_scale}")
        spk_emb = self._speaker_embedding(speaker_ids)
        mu_tok, log_durations = self.encoder(tokens, token_lengths, spk_emb=spk_emb)

        tok_mask = _mask(tokens.shape[1], token_lengths, tokens.device)
        # Invert target `log(dur + 1)` with `expm1`; clamp upper bound so unconverged weights
        # cannot request thousands of frames for a single phoneme.
        raw_dur = torch.expm1(log_durations.float().clamp(max=6.0)) * length_scale
        durations = torch.where(
            tok_mask, raw_dur.round().clamp(min=1).long(), torch.zeros_like(tokens)
        )
        mu_mel, mel_lengths = length_regulate(mu_tok, durations)
        z = self.decoder.sample(
            mu_mel,
            mel_lengths,
            spk_emb=spk_emb,
            n_steps=n_steps,
            temperature=temperature,
            generator=generator,
        )
        mel_mask = _mask(z.shape[1], mel_lengths, z.device).unsqueeze(-1)
        mels = (z.float() * self.mel_std.float() + self.mel_mean.float()) * mel_mask
        return mels, mel_lengths
