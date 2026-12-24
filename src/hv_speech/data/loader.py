"""Real-speech data loader shared by STT and TTS.

Reads a manifest, computes log-mel spectrograms on the fly, groups clips of similar duration
to keep padding small, and yields zero-padded batches in a deterministic order for a given seed.
"""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf
import torch
from torch import Tensor

from ..audio.mel import MelConfig, log_mel
from .manifest import Utterance
from .manifest import load as load_manifest

Split = Literal["train", "validation", "test"]


@dataclass(frozen=True)
class SpeechBatch:
    """One padded batch of log-mel features and manifest metadata.

    `mels` has shape `(batch, max_frames, n_mels)` — transposed from `log_mel`'s `(n_mels, frames)`
    so it matches `CTCModel` directly and pads along time with `pad_sequence`. Models that want
    channels first can take `batch.mels.transpose(1, 2)`.
    """

    mels: Tensor
    mel_lengths: Tensor
    utterances: tuple[Utterance, ...]
    tokens: Tensor | None = None
    token_lengths: Tensor | None = None


def load_mel(path: Path, config: MelConfig, *, utterance_id: str = "") -> Tensor:
    """Read an audio file, mix to mono, and return `(frames, n_mels)` log-mel features."""
    if not path.is_file():
        raise FileNotFoundError(f"audio file not found: {path}")
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    label = f"{utterance_id}: " if utterance_id else ""
    if rate != config.sample_rate:
        raise ValueError(f"{label}audio is {rate} Hz, expected {config.sample_rate} Hz")
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError(f"{label}audio is empty or contains non-finite samples")
    mono = samples.mean(axis=1)
    try:
        return log_mel(torch.from_numpy(mono), config).T
    except ValueError as e:
        raise ValueError(f"{label}{e}") from None


class SpeechLoader:
    """Length-bucketed, reproducible batch loader backed by a manifest and audio files on disk.

    Training clips are shuffled into pools of `batch_size * pool_batches`, sorted by duration
    within each pool so clips in a batch have similar length, sliced into batches, and then the
    batch order itself is shuffled. The same `(seed, epoch)` always yields the exact same batches.
    """

    # shortcut: loads audio synchronously on the main thread; add prefetching or cached features
    # once GPU step time makes disk I/O or STFT a bottleneck.

    def __init__(
        self,
        manifest_path: str | Path,
        mel_config: MelConfig,
        batch_size: int,
        *,
        split: Split | None = None,
        seed: int = 0,
        shuffle: bool = True,
        pool_batches: int = 16,
        max_rows: int | None = None,
        encode: Callable[[Utterance], Sequence[int]] | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if pool_batches <= 0:
            raise ValueError("pool_batches must be positive")
        if seed < 0:
            raise ValueError("seed must be non-negative")
        if max_rows is not None and max_rows <= 0:
            raise ValueError("max_rows must be positive")

        manifest_path = Path(manifest_path)
        rows = load_manifest(manifest_path)
        if split is not None:
            rows = [r for r in rows if r.split == split]
        if max_rows is not None:
            rows = rows[:max_rows]
        if not rows:
            where = f" in split {split!r}" if split is not None else ""
            raise ValueError(f"no utterances found{where} in {manifest_path}")
        for row in rows:
            if row.sample_rate != mel_config.sample_rate:
                raise ValueError(
                    f"{row.utterance_id}: manifest sample_rate is {row.sample_rate} Hz, "
                    f"expected {mel_config.sample_rate} Hz"
                )

        self.root = manifest_path.parent
        self.rows = tuple(rows)
        self.mel_config = mel_config
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle
        self.pool_batches = pool_batches
        self.encode = encode

    def __len__(self) -> int:
        return (len(self.rows) + self.batch_size - 1) // self.batch_size

    def plan(self, epoch: int = 0) -> list[list[int]]:
        """Deterministic list of row-index batches for `(self.seed, epoch)`."""
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        if not self.shuffle:
            order = sorted(
                range(len(self.rows)),
                key=lambda i: (self.rows[i].duration, self.rows[i].utterance_id),
            )
            return [order[i : i + self.batch_size] for i in range(0, len(order), self.batch_size)]

        rng = np.random.default_rng([self.seed, epoch])
        perm = rng.permutation(len(self.rows)).tolist()
        pool_size = self.batch_size * self.pool_batches
        batches: list[list[int]] = []
        for start in range(0, len(perm), pool_size):
            # Stable sort keeps the rng-shuffled tie-breaking for equal-duration clips.
            pool = sorted(perm[start : start + pool_size], key=lambda i: self.rows[i].duration)
            for i in range(0, len(pool), self.batch_size):
                batches.append(pool[i : i + self.batch_size])
        return [batches[i] for i in rng.permutation(len(batches))]

    def collate(self, indices: Sequence[int]) -> SpeechBatch:
        """Load audio, compute log-mel features, and zero-pad one batch."""
        utterances = tuple(self.rows[i] for i in indices)
        mel_list = [
            load_mel(self.root / u.audio_path, self.mel_config, utterance_id=u.utterance_id)
            for u in utterances
        ]
        mels = torch.nn.utils.rnn.pad_sequence(mel_list, batch_first=True)
        mel_lengths = torch.tensor([m.shape[0] for m in mel_list], dtype=torch.long)

        tokens: Tensor | None = None
        token_lengths: Tensor | None = None
        if self.encode is not None:
            encoded = []
            for u in utterances:
                ids = list(self.encode(u))
                if not ids:
                    raise ValueError(f"{u.utterance_id}: encoded target is empty")
                encoded.append(torch.tensor(ids, dtype=torch.long))
            tokens = torch.nn.utils.rnn.pad_sequence(encoded, batch_first=True, padding_value=0)
            token_lengths = torch.tensor([len(t) for t in encoded], dtype=torch.long)

        return SpeechBatch(
            mels=mels,
            mel_lengths=mel_lengths,
            utterances=utterances,
            tokens=tokens,
            token_lengths=token_lengths,
        )

    def iter_batches(self, epoch: int = 0) -> Iterator[SpeechBatch]:
        for indices in self.plan(epoch):
            yield self.collate(indices)

    def __iter__(self) -> Iterator[SpeechBatch]:
        return self.iter_batches(0)
