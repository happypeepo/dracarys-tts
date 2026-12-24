import hashlib
import json

import pytest

from hv_speech.cli import main
from hv_speech.data.fetch import corpora, fetch


def test_text_commands(capsys):
    assert main(["normalize", "  VALAR   Morghu\u0304lis "]) == 0
    assert capsys.readouterr().out == "valar morghūlis\n"
    assert main(["phonemize", "Mhysa daor"]) == 0
    captured = capsys.readouterr()
    assert captured.out == "ˈmy.sa dao̯r\n"
    assert "uncertain" in captured.err
    assert main(["phonemize", "--json", "issa"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["phonemes"] == ["ˈ", "i", "s", "ː", "a"]
    assert main(["tokenize", "issa"]) == 0
    assert len(json.loads(capsys.readouterr().out)["ids"]) == 5


def test_bad_input_is_a_clean_error(capsys, tmp_path):
    assert main(["phonemize", "xyz"]) == 2
    assert "U+0078" in capsys.readouterr().err
    assert main(["audio", "inspect", str(tmp_path / "none.wav")]) == 2
    assert main(["dataset", "stats", str(tmp_path / "none.jsonl")]) == 2


def test_dataset_and_audio_commands(capsys, make_manifest):
    path = make_manifest(("Valar morghūlis.", {}))
    assert main(["dataset", "validate", str(path)]) == 0
    assert main(["dataset", "stats", str(path)]) == 0
    assert main(["audio", "inspect", str(path.parent / "audio/0.flac")]) == 0
    capsys.readouterr()
    unknown = make_manifest(("issa", {"source": "langinvention-wiki"}))
    assert main(["dataset", "validate", str(unknown)]) == 1
    assert "[source]" in capsys.readouterr().out
    bad = make_manifest(("issa", {"consent_status": "pending"}))
    assert main(["dataset", "validate", str(bad)]) == 1
    assert "[consent]" in capsys.readouterr().out


def test_fetch_resumes_verifies_and_never_downloads_unasked(tmp_path, capsys):
    payload = b"x" * 5000
    (tmp_path / "corpus.tar").write_bytes(payload)
    entry = {"url": (tmp_path / "corpus.tar").as_uri(), "bytes": len(payload)}
    out = tmp_path / "raw"
    out.mkdir()
    (out / "corpus.tar.part").write_bytes(payload[:2000])
    good = entry | {"md5": hashlib.md5(payload).hexdigest()}
    assert fetch(good, out).read_bytes() == payload
    (out / "corpus.tar").unlink()
    with pytest.raises(ValueError, match="md5"):
        fetch(entry | {"md5": "0" * 32}, out)
    with pytest.raises(ValueError, match="bytes"):
        fetch(entry | {"bytes": 4999}, out)
    assert not (out / "corpus.tar").exists()

    assert main(["dataset", "fetch", "ljspeech", "--dir", str(tmp_path / "no")]) == 0
    assert "nothing downloaded" in capsys.readouterr().out
    assert not (tmp_path / "no").exists()


def test_corpus_registry_is_complete():
    from pathlib import Path

    for name, c in corpora(Path("datasets/reference_corpora.toml")).items():
        assert {"url", "page", "license", "bytes", "use"} <= set(c), name


def test_tts_vocoder_and_synth_cli_end_to_end(tmp_path):
    import soundfile as sf
    from conftest import tone

    from hv_speech.audio.inspect import inspect_audio
    from hv_speech.data.manifest import Utterance, save
    from hv_speech.linguistics.donors import donor_phonemes

    wav_dir = tmp_path / "wav"
    wav_dir.mkdir()
    rows = []
    for i, (text, split) in enumerate([("Szia, világ!", "train"), ("Jó napot.", "validation")]):
        p = wav_dir / f"{i}.wav"
        sf.write(p, tone(seconds=0.8, rate=22_050, hz=220 + 20 * i, seed=i), 22_050)
        info = inspect_audio(p)
        rows.append(
            Utterance(
                utterance_id=f"hu-{i}",
                audio_path=f"wav/{i}.wav",
                raw_text=text,
                normalized_text=text.lower(),
                phonemes=donor_phonemes("hungarian", text),
                speaker_id="hu_spk0",
                language="hungarian",
                sample_rate=22_050,
                duration=info["duration"],
                source="css10-hungarian",
                license="CC0-1.0",
                consent_status="not_required",
                split=split,
                synthetic=False,
                checksum=info["checksum"],
            )
        )
    manifest = tmp_path / "manifest.jsonl"
    save(rows, manifest)

    tts_cfg = tmp_path / "tts.toml"
    tts_cfg.write_text(
        f'seed = 0\neval_every = 1\nmanifest = "{manifest}"\nval_split = "validation"\n'
        "[model]\nn_mels = 80\nhidden = 32\nencoder_layers = 1\nencoder_heads = 2\n"
        "decoder_channels = 16\nspeaker_dim = 16\ndropout = 0.0\nsigma_min = 1e-4\n"
        "[optim]\nsteps = 1\nbatch_size = 1\naccumulate = 1\nlearning_rate = 1e-3\n"
        "warmup_steps = 1\nweight_decay = 0.0\nclip_norm = 5.0\n"
    )
    voc_cfg = tmp_path / "voc.toml"
    voc_cfg.write_text(
        f'seed = 0\neval_every = 1\nmanifest = "{manifest}"\nsegment_size = 4096\n'
        "mel_loss_weight = 45.0\nfm_loss_weight = 2.0\n"
        "[model]\nn_mels = 80\nchannels = 16\n"
        "[optim]\nsteps = 1\nbatch_size = 1\nlearning_rate = 2e-4\n"
    )

    tts_out, voc_out = tmp_path / "tts_run", tmp_path / "voc_run"
    assert (
        main(["train", "tts", "--config", str(tts_cfg), "--out", str(tts_out), "--device", "cpu"])
        == 0
    )
    assert (
        main(
            ["train", "vocoder", "--config", str(voc_cfg), "--out", str(voc_out), "--device", "cpu"]
        )
        == 0
    )
    assert (tts_out / "latest_sample.wav").is_file()
    assert (voc_out / "latest_sample.wav").is_file()

    # Dashboard scanner picks up both TTS (loss) and vocoder (loss_mel) runs + rolling samples.
    import importlib.util

    spec = importlib.util.spec_from_file_location("dashboard", "scripts/dashboard.py")
    assert spec is not None and spec.loader is not None
    dash = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dash)
    scanned = {r["name"]: r for r in dash.scan_runs(tmp_path)}
    assert scanned["tts_run"]["last_loss"] is not None
    assert scanned["voc_run"]["last_loss"] is not None
    assert any(s["name"] == "latest_sample.wav" for s in scanned["tts_run"]["samples"])
    assert any(s["name"] == "latest_sample.wav" for s in scanned["voc_run"]["samples"])

    hv_wav = tmp_path / "hv.wav"
    assert (
        main(
            [
                "synth",
                "Valar morghūlis.",
                "--tts",
                str(tts_out / "last.pt"),
                "--vocoder",
                str(voc_out / "last.pt"),
                "--out",
                str(hv_wav),
                "--device",
                "cpu",
                "--steps",
                "2",
            ]
        )
        == 0
    )
    assert sf.info(hv_wav).samplerate == 22_050

    hu_wav = tmp_path / "hu.wav"
    assert (
        main(
            [
                "synth",
                "Szia, világ!",
                "--language",
                "hungarian",
                "--tts",
                str(tts_out / "last.pt"),
                "--out",
                str(hu_wav),
                "--device",
                "cpu",
                "--steps",
                "2",
            ]
        )
        == 0
    )
    assert sf.info(hu_wav).samplerate == 22_050

    bench_dir = tmp_path / "bench"
    assert (
        main(
            [
                "eval",
                "tts",
                "--tts",
                str(tts_out / "last.pt"),
                "--vocoder",
                str(voc_out / "last.pt"),
                "--manifest",
                str(manifest),
                "--out-dir",
                str(bench_dir),
                "--device",
                "cpu",
                "--steps",
                "2",
            ]
        )
        == 0
    )
    bench = json.loads((bench_dir / "benchmark.json").read_text("utf-8"))
    assert bench["vocoder_val"]["mel_l1"] > 0
    assert len(bench["hv_duration_contrast"]["vowels"]) == 6
    assert (bench_dir / "valar_morghulis.wav").is_file()
