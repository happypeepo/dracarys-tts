import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from conftest import tone

from hv_speech.audio.inspect import inspect_audio
from hv_speech.audio.mel import TTS_22K, log_mel
from hv_speech.data.manifest import Utterance, save
from hv_speech.linguistics.text import normalize
from hv_speech.linguistics.tokenizer import SYMBOLS, text_to_symbols
from hv_speech.tts import synth
from hv_speech.tts.train_vocoder import VocoderTrainConfig, train_vocoder
from hv_speech.tts.vocoder import (
    HiFiGANGenerator,
    MultiPeriodDiscriminator,
    MultiScaleDiscriminator,
    discriminator_loss,
    feature_matching_loss,
    generator_adv_loss,
    griffin_lim,
    mel_l1_loss,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_22k_manifest(tmp_path: Path, durations: tuple[float, ...] = (0.5, 0.25)) -> Path:
    rows = []
    for i, seconds in enumerate(durations):
        path = tmp_path / "audio" / f"{i}.wav"
        path.parent.mkdir(exist_ok=True)
        sf.write(
            path,
            tone(seconds=seconds, rate=TTS_22K.sample_rate, hz=220 + 40 * i, seed=i),
            TTS_22K.sample_rate,
        )
        info = inspect_audio(path)
        text = "Valar morghūlis" if i % 2 == 0 else "Valar dohaerys"
        rows.append(
            Utterance(
                utterance_id=f"utt-{i}",
                audio_path=f"audio/{i}.wav",
                raw_text=text,
                normalized_text=normalize(text),
                phonemes="".join(text_to_symbols(text)),
                speaker_id="spk-0",
                language="high_valyrian",
                sample_rate=info["sample_rate"],
                duration=info["duration"],
                source="original-recordings",
                license="CC0-1.0",
                consent_status="not_required",
                split="train",
                synthetic=False,
                checksum=info["checksum"],
            )
        )
    manifest_path = tmp_path / "manifest.jsonl"
    save(rows, manifest_path)
    return manifest_path


def _vocoder_config(manifest_path: Path, **overrides) -> VocoderTrainConfig:
    data = {
        "seed": 3,
        "eval_every": 1,
        "manifest": str(manifest_path),
        "segment_size": 2048,
        "model": {"n_mels": 80, "channels": 16, "disc_channels": 4},
        "optim": {"steps": 2, "batch_size": 2, "learning_rate": 2e-4},
    } | overrides
    return VocoderTrainConfig.model_validate(data)


@pytest.mark.parametrize("frames", [1, 8, 33])
def test_hifigan_generator_exact_length_and_range(frames):
    torch.manual_seed(0)
    gen = HiFiGANGenerator(n_mels=80, channels=32)
    mels = torch.randn(2, frames, 80)
    wav = gen(mels)
    assert wav.shape == (2, frames * TTS_22K.hop_length)
    assert wav.dtype == torch.float32
    assert torch.isfinite(wav).all()
    assert wav.min().item() >= -1.0 and wav.max().item() <= 1.0


def test_hifigan_generator_rejects_bad_upsample_product():
    with pytest.raises(ValueError, match="hop_length"):
        HiFiGANGenerator(upsample_rates=(8, 8, 2), upsample_kernels=(16, 16, 4))


def test_discriminators_losses_and_backward():
    torch.manual_seed(0)
    gen = HiFiGANGenerator(n_mels=80, channels=16)
    mpd = MultiPeriodDiscriminator(base_channels=4)
    msd = MultiScaleDiscriminator(n_scales=3, base_channels=4)

    real_wav = torch.randn(2, 2048) * 0.2
    mels = log_mel(real_wav, TTS_22K).transpose(1, 2)
    fake_wav = gen(mels)
    assert fake_wav.shape == real_wav.shape

    mpd_r, _ = mpd(real_wav)
    mpd_f, _ = mpd(fake_wav.detach())
    msd_r, _ = msd(real_wav)
    msd_f, _ = msd(fake_wav.detach())
    assert len(mpd_r) == 5 and len(msd_r) == 3

    loss_d = discriminator_loss(mpd_r, mpd_f) + discriminator_loss(msd_r, msd_f)
    loss_d.backward()
    assert torch.isfinite(loss_d)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in mpd.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in msd.parameters())

    gen.zero_grad()
    _, mpd_fr = mpd(real_wav)
    mpd_f2, mpd_ff = mpd(fake_wav)
    _, msd_fr = msd(real_wav)
    msd_f2, msd_ff = msd(fake_wav)

    loss_adv = generator_adv_loss(mpd_f2) + generator_adv_loss(msd_f2)
    loss_fm = feature_matching_loss(mpd_fr, mpd_ff) + feature_matching_loss(msd_fr, msd_ff)
    loss_mel = mel_l1_loss(real_wav, fake_wav, TTS_22K)
    loss_g = loss_adv + 2.0 * loss_fm + 45.0 * loss_mel
    loss_g.backward()
    assert torch.isfinite(loss_g)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in gen.parameters())


def test_griffin_lim_on_real_log_mel():
    wav_in = torch.from_numpy(tone(seconds=0.5, rate=TTS_22K.sample_rate, hz=440.0))
    mel_2d = log_mel(wav_in, TTS_22K).T  # (frames, 80)

    out_2d = griffin_lim(mel_2d, TTS_22K, n_iter=16)
    assert out_2d.shape == (1, mel_2d.shape[0] * TTS_22K.hop_length)
    assert out_2d.dtype == torch.float32
    assert torch.isfinite(out_2d).all()
    assert out_2d.min().item() >= -1.0 and out_2d.max().item() <= 1.0

    mel_3d = torch.stack([mel_2d, mel_2d])
    out_3d = griffin_lim(mel_3d, TTS_22K, n_iter=8)
    assert out_3d.shape == (2, mel_2d.shape[0] * TTS_22K.hop_length)
    assert torch.isfinite(out_3d).all()


def test_train_vocoder_save_and_resume_identical(tmp_path):
    # Include one clip shorter than segment_size (0.05s = 1102 samples < 2048) to test padding.
    manifest_path = _make_22k_manifest(tmp_path, durations=(0.5, 0.05))
    cfg = _vocoder_config(manifest_path)

    res_whole = train_vocoder(cfg, tmp_path / "whole", device="cpu")
    assert "eval_mel_l1" in res_whole and np.isfinite(res_whole["eval_mel_l1"])

    train_vocoder(cfg, tmp_path / "parts", device="cpu", stop_at=1)
    # Simulate a crash that wrote a stale line plus a truncated final line after step 1.
    with (tmp_path / "parts" / "metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"step": 2, "loss_g": 999.0}) + '\n{"step": 3, "lo')
    res_parts = train_vocoder(cfg, tmp_path / "parts", device="cpu", resume=True)
    assert res_parts["eval_mel_l1"] == pytest.approx(res_whole["eval_mel_l1"])

    ckpts = [
        torch.load(tmp_path / name / "last.pt", weights_only=True) for name in ("whole", "parts")
    ]
    for name, tensor in ckpts[0]["generator"].items():
        assert torch.equal(tensor, ckpts[1]["generator"][name]), name

    run_info = json.loads((tmp_path / "parts" / "run.json").read_text("utf-8"))
    assert run_info["category"] == "A"
    assert [s["first_step"] for s in run_info["sessions"]] == [1, 2]

    logs = [
        [json.loads(line) for line in (tmp_path / name / "metrics.jsonl").read_text().splitlines()]
        for name in ("whole", "parts")
    ]
    assert [(r["step"], r["loss_g"]) for r in logs[0]] == [
        (r["step"], r["loss_g"]) for r in logs[1]
    ]


def test_vocoder_22k_config_loads():
    cfg = VocoderTrainConfig.from_toml(REPO_ROOT / "configs" / "tts" / "vocoder_22k.toml")
    assert cfg.manifest == "/content/data/processed/css10-hungarian/manifest.jsonl"
    assert cfg.segment_size == 8192
    assert cfg.model.channels == 128
    assert cfg.optim.steps == 100_000
    assert cfg.optim.batch_size == 16
    assert cfg.optim.learning_rate == pytest.approx(2e-4)


def test_synthesize_text_with_griffin_lim_and_vocoder(tmp_path, monkeypatch):
    class _DummyTTS(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(1))

        def synthesize(
            self,
            tokens,
            token_lengths,
            *,
            speaker_ids,
            n_steps,
            length_scale,
            temperature,
            generator,
        ):
            frames = int(token_lengths[0]) * 2
            mels = torch.full((1, frames, 80), -4.0, device=tokens.device) * self.scale
            return mels, torch.tensor([frames], device=tokens.device)

    class _DummyCfg:
        @classmethod
        def model_validate(cls, data):
            return data

    dummy_train = types.ModuleType("hv_speech.tts.train")
    dummy_train.TTSTrainConfig = _DummyCfg
    dummy_train.build_model = lambda cfg, vocab, n_speakers: _DummyTTS()
    monkeypatch.setitem(sys.modules, "hv_speech.tts.train", dummy_train)

    tts_ckpt = tmp_path / "tts.pt"
    torch.save(
        {
            "config": {"dummy": True},
            "symbols": list(SYMBOLS),
            "speakers": ["spk-a", "spk-b"],
            "model": _DummyTTS().state_dict(),
        },
        tts_ckpt,
    )

    wav_gl, sr = synth.synthesize_text(
        "Valar morghūlis", tts_checkpoint=tts_ckpt, device="cpu", n_steps=2
    )
    assert sr == TTS_22K.sample_rate
    assert wav_gl.ndim == 1 and wav_gl.dtype == np.float32 and np.isfinite(wav_gl).all()

    manifest_path = _make_22k_manifest(tmp_path)
    train_vocoder(
        _vocoder_config(manifest_path, optim={"steps": 1, "batch_size": 2, "learning_rate": 2e-4}),
        tmp_path / "voc",
        device="cpu",
    )
    wav_hifi, sr2 = synth.synthesize_text(
        "Valar morghūlis",
        tts_checkpoint=tts_ckpt,
        vocoder_checkpoint=tmp_path / "voc" / "last.pt",
        speaker="spk-b",
        device="cpu",
    )
    assert sr2 == TTS_22K.sample_rate
    assert wav_hifi.shape == wav_gl.shape
    assert np.isfinite(wav_hifi).all()

    with pytest.raises(ValueError, match="unknown speaker"):
        synth.synthesize_text(
            "Valar morghūlis", tts_checkpoint=tts_ckpt, speaker="missing", device="cpu"
        )


def test_colab_tts_notebook_is_valid_and_thin():
    nb_path = REPO_ROOT / "notebooks" / "colab" / "train_tts.ipynb"
    nb = json.loads(nb_path.read_text("utf-8"))
    assert nb["nbformat"] == 4
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for expected in (
        "hv-speech.tgz",
        "scripts/colab_setup.sh",
        "hv dataset fetch",
        "hv dataset prepare",
        "hv dataset validate",
        "hv train tts --config configs/tts/overfit.toml",
        "hv train tts --config configs/tts/hungarian.toml",
        "hv train vocoder --config configs/tts/vocoder_22k.toml",
        "hv synth",
        "IPython.display",
    ):
        assert expected in code, f"missing {expected!r} in train_tts.ipynb"
    assert "class " not in code and "def " not in code
