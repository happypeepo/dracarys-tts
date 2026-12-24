"""Monotonic Alignment Search (MAS): Viterbi DP aligning text tokens to mel frames.

Given log-probabilities `log_prob[b, i, j] = log P(frame j | token i)`, finds the highest-scoring
monotonic alignment that starts at `(0, 0)`, ends at `(L - 1, T - 1)`, and at each frame either
stays on the current token or advances by one token. Every valid token therefore receives at least
one frame, and the resulting integer durations sum to `mel_lengths[b]`.
"""

import numpy as np
import torch
from torch import Tensor


def _mas_single(log_prob: np.ndarray) -> np.ndarray:
    """Exact Viterbi alignment for one `(L, T)` matrix -> integer durations of shape `(L,)`."""
    n_tok, n_mel = log_prob.shape
    # Q[i, j] = best cumulative log-prob ending at token i on frame j.
    q = np.full((n_tok, n_mel), -np.inf, dtype=np.float64)
    q[0, 0] = log_prob[0, 0]
    for j in range(1, n_mel):
        hi = min(j + 1, n_tok)
        stay = q[:hi, j - 1]
        advance = np.empty(hi, dtype=np.float64)
        advance[0] = -np.inf
        advance[1:] = q[: hi - 1, j - 1]
        q[:hi, j] = np.maximum(stay, advance) + log_prob[:hi, j]

    # Backtrack from (n_tok - 1, n_mel - 1) to (0, 0), counting frames spent on each token.
    durations = np.zeros(n_tok, dtype=np.int64)
    i = n_tok - 1
    for j in range(n_mel - 1, -1, -1):
        durations[i] += 1
        if j > 0 and i > 0 and (i == j or q[i - 1, j - 1] > q[i, j - 1]):
            i -= 1
    return durations


def monotonic_alignment_search(
    log_prob: Tensor, text_lengths: Tensor, mel_lengths: Tensor
) -> Tensor:
    """`(B, T_tok, T_mel)` log-probabilities -> `(B, T_tok)` int64 frame durations.

    Raises `ValueError` if any item has `text_length <= 0` or `mel_length < text_length`, because
    a monotonic alignment that visits every token needs at least one frame per token.
    """
    # shortcut: runs per-item in NumPy on CPU; replace with a Cython/Numba kernel only if MAS
    # ever becomes a measurable fraction of GPU step time.
    batch, max_tok, max_mel = log_prob.shape
    lp_cpu = log_prob.detach().to(device="cpu", dtype=torch.float64).numpy()
    t_lens = text_lengths.detach().cpu().tolist()
    m_lens = mel_lengths.detach().cpu().tolist()

    out = np.zeros((batch, max_tok), dtype=np.int64)
    for b, (n_tok, n_mel) in enumerate(zip(t_lens, m_lens, strict=True)):
        if n_tok <= 0 or n_mel < n_tok:
            raise ValueError(f"item {b}: {n_mel} mel frames cannot align {n_tok} tokens")
        if n_tok > max_tok or n_mel > max_mel:
            raise ValueError(
                f"item {b}: lengths ({n_tok}, {n_mel}) exceed tensor shape ({max_tok}, {max_mel})"
            )
        out[b, :n_tok] = _mas_single(lp_cpu[b, :n_tok, :n_mel])
    return torch.from_numpy(out).to(device=log_prob.device)
