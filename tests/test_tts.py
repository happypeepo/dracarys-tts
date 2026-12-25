import json
from itertools import combinations
from pathlib import Path

import pytest
import soundfile as sf
import torch
from conftest import tone

from hv_speech.audio.inspect import inspect_audio
from hv_speech.audio.mel import TTS_22K
from hv_speech.data.manifest import Utterance, save
from hv_speech.linguistics import tokenizer
from hv_speech.linguistics.text import normalize
from hv_speech.tts.decoder import CFMDecoder
from hv_speech.tts.encoder import TextEncoder, length_regulate
from hv_speech.tts.mas import monotonic_alignment_search
from hv_speech.tts.model import MatchaTTS
from hv_speech.tts.train import TTSTrainConfig, train_tts

ROOT = Path(__file__).resolve().parents[1]


def _brute_force_mas(log_prob: torch.Tensor) -> tuple[float, list[int]]:
    """Exhaustively enumerate every monotonic surjective alignment of `(L, T)`."""
    n_tok, n_mel = log_prob.shape
    best_score = -float("inf")
    best_dur: list[int] = []
    # Choosing (L - 1) advance frames among {1, ..., T - 1} uniquely defines a monotonic path.
    for advances in combinations(range(1, n_mel), n_tok - 1):
        starts = (0, *advances)
        ends = (*advances, n_mel)
        dur = [e - s for s, e in zip(starts, ends, strict=True)]
        score = sum(
            float(log_prob[tok, frame])
            for tok, (s, e) in enumerate(zip(starts, ends, strict=True))
            for frame in range(s, e)
        )
        if score > best_score:
            best_score = score
            best_dur = dur
    return best_score, best_dur


def test_mas_matches_brute_force():
    gen = torch.Generator().manual_seed(7)
    # Include typical (3, 6), single-token (1, 4), and tight (3, 3) in one padded batch.
    lp = torch.randn(3, 4, 7, generator=gen)
    text_lengths = torch.tensor([3, 1, 3])
    mel_lengths = torch.tensor([6, 4, 3])

    durations = monotonic_alignment_search(lp, text_lengths, mel_lengths)
    assert durations.dtype == torch.long
    assert durations.shape == (3, 4)

    for b, (n_tok, n_mel) in enumerate(
        zip(text_lengths.tolist(), mel_lengths.tolist(), strict=True)
    ):
        expected_score, expected_dur = _brute_force_mas(lp[b, :n_tok, :n_mel])
        got_dur = durations[b, :n_tok].tolist()
        assert got_dur == expected_dur
        assert sum(got_dur) == n_mel
        assert (durations[b, n_tok:] == 0).all()

        # Verify path score matches brute force exactly.
        frame = 0
        got_score = 0.0
        for tok, d in enumerate(got_dur):
            got_score += float(lp[b, tok, frame : frame + d].sum())
            frame += d
        assert got_score == pytest.approx(expected_score, abs=1e-5)

    with pytest.raises(ValueError, match="cannot align"):
        monotonic_alignment_search(lp[:1], torch.tensor([4]), torch.tensor([3]))
    with pytest.raises(ValueError, match="cannot align"):
        monotonic_alignment_search(lp[:1], torch.tensor([0]), torch.tensor([3]))


@pytest.mark.parametrize("tok_len", [3, 4, 7])
@pytest.mark.parametrize("mel_len", [5, 6, 7, 8, 13, 17])
def test_padding_does_not_change_encoder_or_decoder(tok_len, mel_len):
    torch.manual_seed(0)
    encoder = TextEncoder(vocab=20, n_mels=16, hidden=32, layers=2, heads=2, speaker_dim=8,
                          dropout=0.0).eval()  # fmt: skip
    decoder = CFMDecoder(n_mels=16, channels=16, speaker_dim=8, dropout=0.0).eval()

    short_tok = torch.randint(1, 20, (tok_len,))
    long_tok = torch.randint(1, 20, (12,))
    batched_tok = torch.nn.utils.rnn.pad_sequence([short_tok, long_tok], batch_first=True)
    spk = torch.randn(2, 8)

    mu_pair, dur_pair = encoder(batched_tok, torch.tensor([tok_len, 12]), spk_emb=spk)
    mu_solo, dur_solo = encoder(short_tok[None], torch.tensor([tok_len]), spk_emb=spk[:1])
    torch.testing.assert_close(mu_pair[0, :tok_len], mu_solo[0], atol=1e-4, rtol=0)
    torch.testing.assert_close(dur_pair[0, :tok_len], dur_solo[0], atol=1e-4, rtol=0)
    assert (mu_pair[0, tok_len:] == 0).all()
    assert (dur_pair[0, tok_len:] == 0).all()

    short_x, long_x = torch.randn(mel_len, 16), torch.randn(25, 16)
    short_mu, long_mu = torch.randn(mel_len, 16), torch.randn(25, 16)
    bx = torch.nn.utils.rnn.pad_sequence([short_x, long_x], batch_first=True)
    bmu = torch.nn.utils.rnn.pad_sequence([short_mu, long_mu], batch_first=True)
    t = torch.tensor([0.37, 0.81])

    v_pair = decoder(bx, t, bmu, torch.tensor([mel_len, 25]), spk_emb=spk)
    v_solo = decoder(short_x[None], t[:1], short_mu[None], torch.tensor([mel_len]), spk_emb=spk[:1])
    torch.testing.assert_close(v_pair[0, :mel_len], v_solo[0], atol=1e-4, rtol=0)
    assert (v_pair[0, mel_len:] == 0).all()


@pytest.mark.parametrize("n_speakers", [1, 4])
def test_matcha_forward_backward_and_synthesize(n_speakers):
    torch.manual_seed(42)
    model = MatchaTTS(
        vocab=len(tokenizer.SHARED_SYMBOLS),
        n_mels=16,
        hidden=32,
        encoder_layers=2,
        encoder_heads=2,
        decoder_channels=16,
        n_speakers=n_speakers,
        speaker_dim=12,
        dropout=0.1,
    )
    mean = torch.linspace(-5.0, -2.0, 16)
    std = torch.linspace(0.5, 1.5, 16)
    model.set_mel_stats(mean, std)
    assert torch.equal(model.state_dict()["mel_mean"], mean)
    assert torch.equal(model.state_dict()["mel_std"], std)

    tokens = torch.tensor([[5, 6, 7, 8, 9, 0], [5, 10, 11, 12, 13, 14]])
    tok_lens = torch.tensor([5, 6])
    mels = torch.randn(2, 24, 16)
    mels[0, 19:] = 0.0
    mel_lens = torch.tensor([19, 24])
    speaker_ids = torch.tensor([0, 2]) if n_speakers > 1 else None

    out = model(tokens, tok_lens, mels, mel_lens, speaker_ids=speaker_ids)
    assert set(out.keys()) == {"loss", "prior_loss", "duration_loss", "flow_loss", "durations"}
    for key in ("loss", "prior_loss", "duration_loss", "flow_loss"):
        assert torch.isfinite(out[key]), key
    assert out["durations"].dtype == torch.long
    assert out["durations"].sum(dim=1).tolist() == mel_lens.tolist()

    out["loss"].backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite gradient for {name}"

    model.eval()
    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)
    synth_a, lens_a = model.synthesize(
        tokens, tok_lens, speaker_ids=speaker_ids, n_steps=4, length_scale=1.0, generator=g1
    )
    synth_b, lens_b = model.synthesize(
        tokens, tok_lens, speaker_ids=speaker_ids, n_steps=4, length_scale=1.0, generator=g2
    )
    assert synth_a.dtype == torch.float32
    assert synth_a.shape == (2, int(lens_a.max()), 16)
    assert torch.isfinite(synth_a).all()
    assert torch.equal(synth_a, synth_b) and torch.equal(lens_a, lens_b)
    for b, length in enumerate(lens_a.tolist()):
        assert length >= tok_lens[b].item()
        if length < synth_a.shape[1]:
            assert (synth_a[b, length:] == 0).all()

    # Check length_regulate directly as well.
    expanded, reg_lens = length_regulate(torch.ones(2, 3, 4), torch.tensor([[2, 1, 0], [1, 3, 2]]))
    assert expanded.shape == (2, 6, 4)
    assert reg_lens.tolist() == [3, 6]
    assert (expanded[0, 3:] == 0).all()


def _write_tts_manifest(tmp_path: Path) -> Path:
    """Create 4 train + 2 val 22.05 kHz WAV clips across 2 speakers with valid shared phonemes."""
    specs = [
        (0.55, "Issa.", "train", "spk-a"),
        (0.65, "Daor.", "train", "spk-b"),
        (0.75, "Valar morghūlis.", "train", "spk-a"),
        (0.80, "Sōvēs!", "train", "spk-b"),
        (0.60, "Valar dohaeris.", "validation", "spk-a"),
        (0.70, "Drakarys.", "validation", "spk-b"),
    ]
    audio_dir = tmp_path / "wav"
    audio_dir.mkdir(exist_ok=True)
    rows = []
    for i, (seconds, text, split, spk) in enumerate(specs):
        path = audio_dir / f"clip_{i:02d}.wav"
        wave = tone(seconds=seconds, rate=TTS_22K.sample_rate, hz=180 + 25 * i, seed=i)
        sf.write(path, wave, TTS_22K.sample_rate, subtype="FLOAT")
        info = inspect_audio(path)
        rows.append(
            Utterance(
                utterance_id=f"tts-{i:02d}",
                audio_path=f"wav/clip_{i:02d}.wav",
                raw_text=text,
                normalized_text=normalize(text),
                phonemes="".join(tokenizer.text_to_symbols(text)),
                speaker_id=spk,
                language="high_valyrian",
                sample_rate=info["sample_rate"],
                duration=info["duration"],
                source="original-recordings",
                license="CC0-1.0",
                consent_status="not_required",
                split=split,
                synthetic=False,
                checksum=info["checksum"],
            )
        )
    manifest = tmp_path / "manifest.jsonl"
    save(rows, manifest)
    return manifest


def test_tts_train_and_resume_is_identical_on_cpu(tmp_path):
    manifest = _write_tts_manifest(tmp_path)
    cfg = TTSTrainConfig.model_validate(
        {
            "seed": 3,
            "eval_every": 2,
            "manifest": str(manifest),
            "val_split": "validation",
            "model": {
                "n_mels": TTS_22K.n_mels,
                "hidden": 32,
                "encoder_layers": 1,
                "encoder_heads": 2,
                "decoder_channels": 16,
                "speaker_dim": 8,
                "dropout": 0.1,
            },
            "optim": {
                "steps": 4,
                "batch_size": 2,
                "accumulate": 2,
                "learning_rate": 1e-3,
                "warmup_steps": 2,
            },
        }
    )

    train_tts(cfg, tmp_path / "whole", device="cpu")
    train_tts(cfg, tmp_path / "parts", device="cpu", stop_at=2)
    # Simulate a crash that logged past the checkpoint and cut the final line mid-JSON.
    with (tmp_path / "parts" / "metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"step": 3, "loss": 0.0}) + '\n{"step": 4, "lo')
    train_tts(cfg, tmp_path / "parts", device="cpu", resume=True)

    whole_ckpt = torch.load(tmp_path / "whole" / "last.pt", weights_only=True)
    parts_ckpt = torch.load(tmp_path / "parts" / "last.pt", weights_only=True)

    assert set(whole_ckpt.keys()) == {
        "step",
        "epoch",
        "config",
        "symbols",
        "seen_symbols",
        "speakers",
        "model",
        "optimizer",
        "scaler",
    }
    assert whole_ckpt["step"] == parts_ckpt["step"] == 4
    assert whole_ckpt["epoch"] == parts_ckpt["epoch"]
    assert whole_ckpt["symbols"] == list(tokenizer.SHARED_SYMBOLS)
    assert whole_ckpt["speakers"] == {"spk-a": 0, "spk-b": 1}

    for name, value in whole_ckpt["model"].items():
        assert torch.equal(value, parts_ckpt["model"][name]), name

    whole_rows = [
        json.loads(line) for line in (tmp_path / "whole" / "metrics.jsonl").read_text().splitlines()
    ]
    parts_rows = [
        json.loads(line) for line in (tmp_path / "parts" / "metrics.jsonl").read_text().splitlines()
    ]
    assert len(whole_rows) == len(parts_rows) == 4
    for a, b in zip(whole_rows, parts_rows, strict=True):
        for key in ("step", "epoch", "loss", "prior_loss", "duration_loss", "flow_loss", "lr"):
            assert a[key] == b[key], key
        if "val_loss" in a:
            assert a["val_loss"] == b["val_loss"]

    run_info = json.loads((tmp_path / "parts" / "run.json").read_text())
    assert run_info["category"] == "A"
    assert run_info["speakers"] == {"spk-a": 0, "spk-b": 1}
    assert [s["first_step"] for s in run_info["sessions"]] == [1, 3]


def test_tts_configs_are_valid():
    for name in ("overfit.toml", "hungarian.toml", "multidonor.toml"):
        cfg = TTSTrainConfig.from_toml(ROOT / "configs" / "tts" / name)
        assert cfg.model.n_mels == TTS_22K.n_mels
        assert cfg.optim.steps > 0
