"""Objective voice-quality benchmarks for Matcha-TTS and HiFi-GAN.

Measures four concrete signals without any copyrighted evaluation audio:
1. Vocoder reconstruction fidelity on held-out real human clips (mel L1 & spectral convergence).
2. Acoustic model accuracy on held-out real human clips (validation losses & aligned mel L1).
3. High Valyrian minimal-pair duration ratios (all 6 long vs. short vowels + geminate consonants).
4. Audio health and harmonicity/spectral-flatness comparison against real human validation clips.
"""

import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import Tensor

from ..audio.inspect import inspect_audio
from ..audio.mel import TTS_22K, log_mel
from ..data.loader import SpeechLoader
from ..data.manifest import load as load_manifest
from ..hardware import pick_device
from ..linguistics import tokenizer
from ..tts.model import MatchaTTS
from ..tts.synth import _resolve_speaker, resolve_hv_symbols
from ..tts.train import TTSTrainConfig, _encode_shared, build_model, evaluate
from ..tts.train_vocoder import _sample_batch
from ..tts.vocoder import load_vocoder_checkpoint, mel_l1_loss

VOWEL_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("a", "geva", "gevā"),
    ("e", "geve", "gevē"),
    ("i", "gevi", "gevī"),
    ("o", "gevo", "gevō"),
    ("u", "gevu", "gevū"),
    ("y", "gevy", "gevȳ"),
)

GEMINATE_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("s", "isa", "issa"),
    ("l", "ala", "alla"),
    ("t", "ata", "atta"),
    ("n", "ana", "anna"),
)

SHOWCASE_SENTENCES: tuple[tuple[str, str], ...] = (
    ("valar_morghulis", "Valar morghūlis, valar dohaerys."),
    ("zaldrizes", "Zaldrīzes buzdari iksos daor."),
    ("drakarys", "Drakarys! Sōvēs!"),
    ("qringaomagon", "Qringaomagon, aōha dovaogēdys."),
    ("lykiri", "Lykirī, ñuha zaldrīzes."),
    ("avy_jorraelan", "Avy jorrāelan, issa."),
)


def _acoustic_quality_stats(wav: np.ndarray, sample_rate: int = TTS_22K.sample_rate) -> dict:
    """Spectral flatness and voiced pitch-periodicity (autocorrelation peak in 75-350 Hz)."""
    if len(wav) < 1024:
        return {"spectral_flatness": None, "voiced_periodicity": None}
    win = np.hanning(1024)
    hop = 256
    n_frames = max(1, (len(wav) - 1024) // hop + 1)
    flatness_vals: list[float] = []
    periodicity_vals: list[float] = []
    min_lag = int(sample_rate / 350)
    max_lag = min(512, int(sample_rate / 75))

    for i in range(n_frames):
        frame = wav[i * hop : i * hop + 1024]
        if len(frame) < 1024:
            break
        energy = float(np.mean(frame**2))
        if energy < 1e-5:
            continue
        mag = np.abs(np.fft.rfft(frame * win)) + 1e-8
        geo = float(np.exp(np.mean(np.log(mag))))
        arith = float(np.mean(mag))
        flatness_vals.append(geo / arith)

        centered = frame - frame.mean()
        denom = float(np.dot(centered, centered))
        if denom > 1e-8:
            ac = np.correlate(centered, centered, mode="full")[len(centered) - 1 :]
            peak = float(np.max(ac[min_lag:max_lag]) / denom)
            periodicity_vals.append(peak)

    return {
        "spectral_flatness": round(float(np.mean(flatness_vals)), 4) if flatness_vals else None,
        "voiced_periodicity": round(float(np.mean(periodicity_vals)), 4)
        if periodicity_vals
        else None,
    }


def _spectral_convergence(real_wav: Tensor, fake_wav: Tensor) -> float:
    win = torch.hann_window(TTS_22K.win_length, device=real_wav.device)
    real_mag = torch.stft(
        real_wav.float(),
        TTS_22K.n_fft,
        TTS_22K.hop_length,
        TTS_22K.win_length,
        window=win,
        return_complex=True,
    ).abs()
    fake_mag = torch.stft(
        fake_wav.float(),
        TTS_22K.n_fft,
        TTS_22K.hop_length,
        TTS_22K.win_length,
        window=win,
        return_complex=True,
    ).abs()
    return float(
        torch.linalg.norm(real_mag - fake_mag) / torch.linalg.norm(real_mag).clamp(min=1e-6)
    )


@torch.no_grad()
def _predicted_token_durations(
    model: MatchaTTS,
    text: str,
    speaker_ids: Tensor | None,
    device: torch.device,
    seen_symbols: set[str] | None = None,
) -> tuple[list[str], list[float]]:
    syms = resolve_hv_symbols(tokenizer.text_to_symbols(text, prosody=True), seen_symbols)
    ids = tokenizer.encode_shared(syms)
    tokens = torch.tensor([ids], dtype=torch.long, device=device)
    lengths = torch.tensor([len(ids)], dtype=torch.long, device=device)
    spk = model._speaker_embedding(speaker_ids)
    _, log_dur = model.encoder(tokens, lengths, spk_emb=spk)
    durs = torch.expm1(log_dur[0].float().clamp(max=6.0)).clamp(min=0.5).cpu().tolist()
    return syms, durs


@torch.no_grad()
def benchmark_tts(
    tts_checkpoint: Path,
    vocoder_checkpoint: Path,
    manifest_path: Path,
    *,
    speaker: str | None = None,
    device: str = "auto",
    out_dir: Path | None = None,
    n_steps: int = 20,
    length_scale: float = 1.15,
    temperature: float = 0.667,
    eval_batches: int = 8,
) -> dict:
    """Run full objective TTS + vocoder benchmark and optionally export showcase WAVs."""
    dev = pick_device(device)
    tts_state = torch.load(Path(tts_checkpoint), map_location=dev, weights_only=True)
    tts_cfg = TTSTrainConfig.model_validate(tts_state["config"])
    speakers = tts_state["speakers"]
    seen_raw = tts_state.get("seen_symbols")
    seen_symbols = set(seen_raw) if seen_raw is not None else None
    tts_model = build_model(
        tts_cfg, vocab=len(tts_state["symbols"]), n_speakers=max(1, len(speakers))
    ).to(dev)
    tts_model.load_state_dict(tts_state["model"])
    tts_model.eval()

    vocoder, voc_step, voc_category = load_vocoder_checkpoint(Path(vocoder_checkpoint), dev)
    segment_size = 8192

    manifest_path = Path(manifest_path)
    all_rows = load_manifest(manifest_path)
    val_rows = [r for r in all_rows if r.split == "validation"] or all_rows
    val_split = "validation" if any(r.split == "validation" for r in all_rows) else "train"

    # 1. Vocoder reconstruction fidelity on held-out real human recordings.
    voc_mel_l1s: list[float] = []
    voc_scs: list[float] = []
    real_flatness: list[float] = []
    real_periodicity: list[float] = []
    for i in range(eval_batches):
        real_wav, mels = _sample_batch(
            val_rows, manifest_path.parent, segment_size, 4, tts_cfg.seed, i, is_eval=True
        )
        real_wav_d = real_wav.to(dev)
        fake_wav = vocoder(mels.to(dev))
        voc_mel_l1s.append(mel_l1_loss(real_wav_d, fake_wav, TTS_22K).item())
        voc_scs.append(_spectral_convergence(real_wav_d, fake_wav))
        q = _acoustic_quality_stats(real_wav[0].numpy())
        if q["spectral_flatness"] is not None:
            real_flatness.append(q["spectral_flatness"])
        if q["voiced_periodicity"] is not None:
            real_periodicity.append(q["voiced_periodicity"])

    # 2. Matcha-TTS acoustic validation metrics.
    val_loader = SpeechLoader(
        manifest_path,
        TTS_22K,
        min(8, len(val_rows)),
        split=val_split,
        shuffle=False,
        encode=_encode_shared,
    )
    tts_val = evaluate(tts_model, val_loader, speakers, dev, seed=tts_cfg.seed)

    # 3. High Valyrian minimal-pair duration ratios (long/short vowels & geminates).
    spk_idx = _resolve_speaker(speakers, speaker)
    spk_tensor = None if spk_idx is None else torch.tensor([spk_idx], dtype=torch.long, device=dev)
    vowel_ratios: dict[str, float] = {}
    for sym, short_w, long_w in VOWEL_PAIRS:
        s_syms, s_durs = _predicted_token_durations(tts_model, short_w, spk_tensor, dev)
        l_syms, l_durs = _predicted_token_durations(tts_model, long_w, spk_tensor, dev)
        s_i = len(s_syms) - 1 - s_syms[::-1].index(sym)
        l_i = len(l_syms) - 1 - l_syms[::-1].index(sym)
        long_dur = l_durs[l_i] + (l_durs[l_i + 1] if l_i + 1 < len(l_durs) else 0.0)
        vowel_ratios[f"{sym}/{sym}ː"] = round(long_dur / max(s_durs[s_i], 1e-3), 3)

    geminate_ratios: dict[str, float] = {}
    for sym, short_w, long_w in GEMINATE_PAIRS:
        s_syms, s_durs = _predicted_token_durations(tts_model, short_w, spk_tensor, dev)
        l_syms, l_durs = _predicted_token_durations(tts_model, long_w, spk_tensor, dev)
        s_i = s_syms.index(sym)
        l_i = l_syms.index(sym)
        long_dur = l_durs[l_i] + (l_durs[l_i + 1] if l_i + 1 < len(l_durs) else 0.0)
        geminate_ratios[f"{sym}/{sym}ː"] = round(long_dur / max(s_durs[s_i], 1e-3), 3)

    # 4. Synthesize High Valyrian showcase clips and check audio health + harmonicity.
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
    showcase: list[dict] = []
    synth_flatness: list[float] = []
    synth_periodicity: list[float] = []
    for idx, (slug, sentence) in enumerate(SHOWCASE_SENTENCES):
        hv_syms = resolve_hv_symbols(
            tokenizer.text_to_symbols(sentence, prosody=True), seen_symbols
        )
        ids = tokenizer.encode_shared(hv_syms)
        tokens = torch.tensor([ids], dtype=torch.long, device=dev)
        lengths = torch.tensor([len(ids)], dtype=torch.long, device=dev)
        gen = torch.Generator(device=dev).manual_seed(idx)
        mels, mel_lengths = tts_model.synthesize(
            tokens,
            lengths,
            speaker_ids=spk_tensor,
            n_steps=n_steps,
            length_scale=length_scale,
            temperature=temperature,
            generator=gen,
        )
        mels = mels[:, : int(mel_lengths[0])]
        wav = vocoder(mels)[0].float().cpu().numpy()
        # Compare vocoder round-trip mel L1 on the synthesized spectrogram itself.
        mel_rt = float(
            torch.nn.functional.l1_loss(
                log_mel(torch.from_numpy(wav), TTS_22K).T, mels[0].float().cpu()
            )
        )
        q = _acoustic_quality_stats(wav)
        if q["spectral_flatness"] is not None:
            synth_flatness.append(q["spectral_flatness"])
        if q["voiced_periodicity"] is not None:
            synth_periodicity.append(q["voiced_periodicity"])

        entry: dict = {
            "name": slug,
            "text": sentence,
            "duration_s": round(len(wav) / TTS_22K.sample_rate, 2),
            "vocoder_roundtrip_mel_l1": round(mel_rt, 4),
            **q,
        }
        if out_dir is not None:
            wav_path = out_dir / f"{slug}.wav"
            sf.write(wav_path, wav, TTS_22K.sample_rate, subtype="PCM_16")
            info = inspect_audio(wav_path)
            entry["wav"] = str(wav_path)
            entry["speech_dbfs"] = info["metrics"].get("speech_dbfs")
            entry["clipped_ratio"] = info["metrics"].get("clipped_ratio")
            entry["flags"] = info["flags"]
        showcase.append(entry)

    report = {
        "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else str(dev),
        "tts_step": tts_state.get("step"),
        "vocoder_step": voc_step,
        "vocoder_category": voc_category,
        "speaker": speaker
        or (min(speakers, key=speakers.get) if isinstance(speakers, dict) else None),
        "sampling": {"n_steps": n_steps, "length_scale": length_scale, "temperature": temperature},
        "vocoder_val": {
            "mel_l1": round(float(np.mean(voc_mel_l1s)), 4),
            "spectral_convergence": round(float(np.mean(voc_scs)), 4),
        },
        "tts_val": {k: round(float(v), 4) for k, v in tts_val.items()},
        "hv_duration_contrast": {
            "vowels": vowel_ratios,
            "mean_vowel_ratio": round(float(np.mean(list(vowel_ratios.values()))), 3),
            "geminates": geminate_ratios,
            "mean_geminate_ratio": round(float(np.mean(list(geminate_ratios.values()))), 3),
        },
        "acoustic_comparison": {
            "real_human_spectral_flatness": round(float(np.mean(real_flatness)), 4)
            if real_flatness
            else None,
            "synth_hv_spectral_flatness": round(float(np.mean(synth_flatness)), 4)
            if synth_flatness
            else None,
            "real_human_voiced_periodicity": round(float(np.mean(real_periodicity)), 4)
            if real_periodicity
            else None,
            "synth_hv_voiced_periodicity": round(float(np.mean(synth_periodicity)), 4)
            if synth_periodicity
            else None,
        },
        "showcase": showcase,
    }
    if out_dir is not None:
        (out_dir / "benchmark.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return report
