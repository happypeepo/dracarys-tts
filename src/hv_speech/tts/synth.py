"""End-to-end text-to-speech synthesis: text -> phonemes -> Matcha-TTS mel -> waveform."""

from pathlib import Path

import numpy as np
import torch

from ..audio.mel import TTS_22K
from ..hardware import pick_device
from ..linguistics import tokenizer
from .vocoder import griffin_lim, load_vocoder_checkpoint

# Phonetic fallbacks for High Valyrian symbols that did not appear in a donor checkpoint's
# training manifest, so inference never feeds untrained random embedding rows to Matcha-TTS.
_UNSEEN_HV_FALLBACKS: dict[str, tuple[str, ...]] = {
    "e̯": ("e",),
    "o̯": ("o",),
    "r̥": ("r",),
    "ʎ": ("l", "j"),
    "ɲ": ("n", "j"),
    "ɟ": ("d", "j"),
    "d͡ʒ": ("d", "ʒ"),
    "ɣ": ("g",),
    "q": ("k",),
    "a": ("ɒ",),
    "e": ("ɛ",),
}


def resolve_hv_symbols(symbols: list[str], seen_symbols: set[str] | None) -> list[str]:
    """Replace any High Valyrian symbol absent from `seen_symbols` with trained donor gestures."""
    if seen_symbols is None:
        # Legacy checkpoints without `seen_symbols`: still guard against untrained glides e̯/o̯.
        out: list[str] = []
        for s in symbols:
            if s in ("e̯", "o̯"):
                out.extend(_UNSEEN_HV_FALLBACKS[s])
            else:
                out.append(s)
        return out

    out = []
    for sym in symbols:
        if sym in seen_symbols:
            out.append(sym)
            continue
        # Expand one fallback step; keep pieces that were seen (or drop to second-level fallback).
        for piece in _UNSEEN_HV_FALLBACKS.get(sym, (sym,)):
            if piece in seen_symbols:
                out.append(piece)
            elif piece in _UNSEEN_HV_FALLBACKS:
                for sub in _UNSEEN_HV_FALLBACKS[piece]:
                    if sub in seen_symbols:
                        out.append(sub)
            else:
                out.append(piece)
    return out


def _resolve_speaker(speakers: list[str] | dict[str, int], speaker: str | None) -> int | None:
    if isinstance(speakers, dict):
        if not speakers:
            if speaker is not None:
                raise ValueError(f"checkpoint has no speakers, cannot select {speaker!r}")
            return None
        if speaker is None:
            return min(speakers.values())
        if speaker not in speakers:
            avail = ", ".join(name for name, _ in sorted(speakers.items(), key=lambda kv: kv[1]))
            raise ValueError(f"unknown speaker {speaker!r}; available: {avail}")
        return speakers[speaker]
    names = list(speakers)
    if not names:
        if speaker is not None:
            raise ValueError(f"checkpoint has no speakers, cannot select {speaker!r}")
        return None
    if speaker is None:
        return 0
    if speaker not in names:
        raise ValueError(f"unknown speaker {speaker!r}; available: {', '.join(names)}")
    return names.index(speaker)


def synthesize_text(
    text: str,
    *,
    tts_checkpoint: Path,
    vocoder_checkpoint: Path | None = None,
    language: str = "high_valyrian",
    speaker: str | None = None,
    device: str = "auto",
    n_steps: int = 20,
    length_scale: float = 1.15,
    temperature: float = 0.667,
    seed: int = 0,
) -> tuple[np.ndarray, int]:
    """Synthesize `text` into `(waveform_1d_float32, sample_rate)`.

    Uses a trained HiFi-GAN vocoder (Category A or MIT Universal V1 Category B) when
    `vocoder_checkpoint` is supplied, and falls back to Griffin-Lim otherwise.
    """
    from .train import TTSTrainConfig, build_model

    dev = pick_device(device)
    state = torch.load(Path(tts_checkpoint), map_location=dev, weights_only=True)
    cfg = TTSTrainConfig.model_validate(state["config"])
    symbols = list(state["symbols"])
    speakers = state["speakers"]
    seen_raw = state.get("seen_symbols")
    seen_symbols = set(seen_raw) if seen_raw is not None else None

    model = build_model(cfg, vocab=len(symbols), n_speakers=max(1, len(speakers))).to(dev)
    model.load_state_dict(state["model"])
    model.eval()

    if language == "high_valyrian":
        hv_syms = resolve_hv_symbols(tokenizer.text_to_symbols(text, prosody=True), seen_symbols)
        ids = tokenizer.encode_shared(hv_syms)
    else:
        from ..linguistics.donors import phonemize_donor

        ids = tokenizer.encode_shared(phonemize_donor(language, text))
    if not ids:
        raise ValueError("input text produced no phoneme symbols")
    if max(ids) >= len(symbols):
        raise ValueError(
            f"phoneme id {max(ids)} exceeds checkpoint vocabulary size ({len(symbols)}); "
            "use a checkpoint trained on the shared phoneme vocabulary"
        )

    speaker_idx = _resolve_speaker(speakers, speaker)
    speaker_ids = (
        None if speaker_idx is None else torch.tensor([speaker_idx], dtype=torch.long, device=dev)
    )
    tokens = torch.tensor([ids], dtype=torch.long, device=dev)
    token_lengths = torch.tensor([len(ids)], dtype=torch.long, device=dev)
    gen = torch.Generator(device=dev).manual_seed(seed)

    with torch.no_grad():
        mels, mel_lengths = model.synthesize(
            tokens,
            token_lengths,
            speaker_ids=speaker_ids,
            n_steps=n_steps,
            length_scale=length_scale,
            temperature=temperature,
            generator=gen,
        )
        mels = mels[:, : int(mel_lengths[0])]

        if vocoder_checkpoint is not None:
            vocoder, _, _ = load_vocoder_checkpoint(Path(vocoder_checkpoint), dev)
            wav = vocoder(mels)
        else:
            wav = griffin_lim(mels, TTS_22K)

    return wav[0].detach().cpu().numpy().astype(np.float32), TTS_22K.sample_rate
