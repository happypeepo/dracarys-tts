"""Convolution + BiLSTM + CTC: the smallest architecture that is a real speech recognizer."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _mask(x: Tensor, lengths: Tensor) -> Tensor:
    """Zero every frame past each item's length. x is (batch, channels, time, mels)."""
    keep = torch.arange(x.shape[2], device=x.device) < lengths.to(x.device).unsqueeze(1)
    return x * keep[:, None, :, None]


class CTCModel(nn.Module):
    """(batch, time, n_mels) -> log-probabilities at a quarter of the frame rate.

    Two strided convolutions shrink time by four, which makes the LSTM four times cheaper and
    still leaves about 25 frames per second, roughly twice the rate of phonemes in speech.
    """

    def __init__(self, n_mels: int, vocab: int, channels: int, hidden: int, layers: int,
                 dropout: float = 0.0):  # fmt: skip
        super().__init__()
        self.conv1 = nn.Conv2d(1, channels, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        self.project = nn.Linear(channels * self.reduced(self.reduced(n_mels)), hidden)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            hidden, hidden, layers, batch_first=True, bidirectional=True,
            dropout=dropout if layers > 1 else 0.0,
        )  # fmt: skip
        self.output = nn.Linear(2 * hidden, vocab)

    @staticmethod
    def reduced(length):
        """Output size of one convolution here: kernel 3, stride 2, padding 1."""
        return (length + 1) // 2

    def forward(self, mels: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor]:
        # Masking after each step makes a padded item give the same result as on its own.
        x = _mask(mels.unsqueeze(1), lengths)
        for conv in (self.conv1, self.conv2):
            lengths = self.reduced(lengths)
            x = _mask(F.gelu(conv(x)), lengths)
        x = self.dropout(self.project(x.transpose(1, 2).flatten(2)))
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        x, _ = nn.utils.rnn.pad_packed_sequence(self.lstm(packed)[0], batch_first=True)
        return self.output(self.dropout(x)).log_softmax(-1), lengths


def ctc_loss(log_probs: Tensor, lengths: Tensor, targets: list[list[int]]) -> Tensor:
    """Mean over the batch of -log P(target) / len(target), summed over all alignments.

    CTC needs one frame per symbol plus a blank between repeats. PyTorch's `zero_infinity`
    would hide clips that are too short, so they are an error here instead.
    """
    for i, (frames, target) in enumerate(zip(lengths.tolist(), targets, strict=True)):
        needed = len(target) + sum(a == b for a, b in zip(target, target[1:], strict=False))
        if not target or frames < needed:
            raise ValueError(f"item {i}: {frames} frames cannot align {len(target)} symbols")
    flat = [s for target in targets for s in target]
    return F.ctc_loss(
        log_probs.float().transpose(0, 1),
        torch.tensor(flat, device=log_probs.device),
        lengths.cpu(),
        torch.tensor([len(t) for t in targets]),
        blank=0,
    )


def greedy_decode(log_probs: Tensor, lengths: Tensor) -> list[list[int]]:
    """Best symbol per frame, repeats merged, blanks dropped."""
    decoded = []
    for best, length in zip(log_probs.argmax(-1).tolist(), lengths.tolist(), strict=True):
        path = best[:length]
        decoded.append(
            [s for s, prev in zip(path, [0, *path[:-1]], strict=True) if s not in (0, prev)]
        )
    return decoded
