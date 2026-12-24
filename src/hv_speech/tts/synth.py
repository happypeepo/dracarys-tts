"""End-to-end text-to-speech synthesis: text -> phonemes -> Matcha-TTS mel -> waveform."""

from pathlib import Path

import numpy as np
import torch

from ..audio.mel import TTS_22K
from ..hardware import pick_device
from ..linguistics import tokenizer
from .train_vocoder import VocoderTrainConfig, build_generator
from .vocoder import griffin_lim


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
    length_scale: float = 1.0,
    temperature: float = 0.667,
    seed: int = 0,
) -> tuple[np.ndarray, int]:
    """Synthesize `text` into `(waveform_1d_float32, sample_rate)`.

    Uses a trained HiFi-GAN vocoder when `vocoder_checkpoint` is supplied, and falls back to
    Griffin-Lim otherwise so acoustic checkpoints can be auditioned before vocoder training.
    """
    from .train import TTSTrainConfig, build_model

    dev = pick_device(device)
    state = torch.load(Path(tts_checkpoint), map_location=dev, weights_only=True)
    cfg = TTSTrainConfig.model_validate(state["config"])
    symbols = list(state["symbols"])
    speakers = state["speakers"]

    model = build_model(cfg, vocab=len(symbols), n_speakers=max(1, len(speakers))).to(dev)
    model.load_state_dict(state["model"])
    model.eval()

    if language == "high_valyrian":
        ids = tokenizer.encode(tokenizer.text_to_symbols(text, prosody=True))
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
            voc_state = torch.load(Path(vocoder_checkpoint), map_location=dev, weights_only=True)
            voc_cfg = VocoderTrainConfig.model_validate(voc_state["config"])
            vocoder = build_generator(voc_cfg.model).to(dev)
            vocoder.load_state_dict(voc_state["generator"])
            vocoder.eval()
            wav = vocoder(mels)
        else:
            wav = griffin_lim(mels, TTS_22K)

    return wav[0].detach().cpu().numpy().astype(np.float32), TTS_22K.sample_rate
