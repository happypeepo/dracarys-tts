"""The `hv` command."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def _show(value) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2))


def _normalize(args) -> int:
    from .linguistics.text import normalize

    print(normalize(args.text))
    return 0


def _phonemize(args) -> int:
    from .linguistics.g2p import phonemize, phonology, to_ipa

    items = phonemize(args.text)
    words = [w for w in items if not isinstance(w, str)]
    if args.json:
        fields = ("text", "ipa", "phonemes", "stress", "stress_source", "notes")
        _show([{f: getattr(w, f) for f in fields} for w in words])
        return 0
    print(to_ipa(items))
    for word in dict.fromkeys(words):
        for note in word.notes:
            rule = phonology()["rules"][note]
            print(f"note: {word.text}: {rule['statement']} [{note}, {rule['status']}]",
                  file=sys.stderr)  # fmt: skip
    return 0


def _tokenize(args) -> int:
    from .linguistics import tokenizer

    tokens = tokenizer.text_to_symbols(args.text, prosody=not args.no_prosody)
    _show({"symbols": tokens, "ids": tokenizer.encode(tokens)})
    return 0


def _doctor(args) -> int:
    from .hardware import report

    info = report()
    _show(info)
    return any(d["forward_backward"] != "ok" for d in info.get("devices", {}).values())


def _audio_inspect(args) -> int:
    from .audio.inspect import inspect_audio

    _show(inspect_audio(args.file))
    return 0


def _dataset_validate(args) -> int:
    from .data.manifest import validate

    rows, issues = validate(
        args.manifest,
        check_audio=not args.no_audio,
        speaker_disjoint=args.speaker_disjoint,
        sources=json.loads(args.sources.read_text("utf-8")),
    )
    for issue in issues:
        print(issue)
    errors = sum(i.level == "error" for i in issues)
    print(f"{len(rows)} valid rows, {errors} errors, {len(issues) - errors} warnings")
    return errors > 0


def _dataset_stats(args) -> int:
    from .data.manifest import load
    from .data.stats import stats

    _show(stats(load(args.manifest)))
    return 0


def _dataset_fetch(args) -> int:
    from .data.fetch import corpora, fetch

    known = corpora(args.registry)
    if args.name not in known:
        for name, c in known.items():
            print(f"{name:<24}{c['bytes'] / 1e6:>6.0f} MB  {c['license']:<24}{c['use']}")
        if args.name:
            raise ValueError(f"no corpus named {args.name!r}")
        return 0
    corpus = known[args.name]
    print(f"{args.name}: {corpus['bytes'] / 1e6:.0f} MB from {corpus['url']}\n"
          f"licence: {corpus['license']} ({corpus['page']})")  # fmt: skip
    if not args.yes:
        print("nothing downloaded: add --yes to start")
        return 0
    path = fetch(corpus, args.dir, max_shards=args.max_shards)
    if path.is_dir():
        print(f"saved shards in {path}")
    else:
        print(f"saved {path}\nunpack with: tar -xf '{path}' -C '{args.dir}'")
    return 0


def _dataset_prepare(args) -> int:
    from .data.fetch import corpora
    from .data.prepare import prepare_manifest, read_parquet_records, read_table_records
    from .linguistics.donors import donor_phonemes
    from .linguistics.donors.latin import has_macrons

    known = corpora(args.registry)
    if args.name not in known:
        raise ValueError(f"no corpus named {args.name!r}")
    corpus = known[args.name]
    language = corpus.get("language")
    source = corpus.get("source")
    if not language or not source:
        raise ValueError(f"{args.name!r} has no donor language/source metadata in {args.registry}")

    raw_dir = args.raw / source if (args.raw / source).is_dir() else args.raw
    if any(raw_dir.rglob("*.parquet")):
        records = read_parquet_records(
            raw_dir,
            text_col=args.text_col,
            speaker_col=args.speaker_col,
            default_speaker=f"{source}_spk0",
            max_rows=args.max_rows,
        )
    else:
        records = read_table_records(
            raw_dir,
            text_col=args.text_col,
            speaker_col=args.speaker_col,
            default_speaker=f"{source}_spk0",
            max_rows=args.max_rows,
        )

    def phonemize_fn(text: str) -> str:
        if language == "latin" and not has_macrons(text):
            raise ValueError("unmacronized Latin text")
        return donor_phonemes(language, text)

    manifest_path, summary = prepare_manifest(
        records,
        args.out,
        language=language,
        source=source,
        license=corpus["license"],
        phonemize_fn=phonemize_fn,
    )
    _show(summary | {"manifest": str(manifest_path)})
    return 0


def _dataset_merge(args) -> int:
    from .data.prepare import merge_manifests

    out = merge_manifests(
        args.manifests,
        args.out,
        max_hours_per_source=args.max_hours_per_source,
        seed=args.seed,
    )
    print(f"wrote {out}")
    return 0


def _train_asr(args) -> int:
    from .asr.train import TrainConfig, largest_batch, train

    config = TrainConfig.from_toml(args.config)
    if args.probe_batch_size:
        size, full = largest_batch(config)
        print(f"largest batch that fits: {'' if full else 'at least '}{size}")
        return 0
    if args.out is None:
        raise ValueError("--out is required")
    result = train(config, args.out, device=args.device, resume=args.resume, stop_at=args.stop_at)
    _show(result)
    return 0


def _train_tts(args) -> int:
    from .tts.train import TTSTrainConfig, train_tts

    config = TTSTrainConfig.from_toml(args.config)
    result = train_tts(
        config, args.out, device=args.device, resume=args.resume, stop_at=args.stop_at
    )
    _show(result)
    return 0


def _train_vocoder(args) -> int:
    from .tts.train_vocoder import VocoderTrainConfig, train_vocoder

    config = VocoderTrainConfig.from_toml(args.config)
    result = train_vocoder(
        config, args.out, device=args.device, resume=args.resume, stop_at=args.stop_at
    )
    _show(result)
    return 0


def _synth(args) -> int:
    import soundfile as sf

    if args.piper is not None:
        from .tts.piper_ipa import synthesize_piper_ipa

        wav, rate = synthesize_piper_ipa(
            args.text,
            args.piper,
            length_scale=args.length_scale,
        )
    else:
        if args.tts is None:
            raise ValueError("pass either --tts (Matcha-TTS) or --piper (Piper ONNX voice)")
        from .tts.synth import synthesize_text

        wav, rate = synthesize_text(
            args.text,
            tts_checkpoint=args.tts,
            vocoder_checkpoint=args.vocoder,
            language=args.language,
            speaker=args.speaker,
            device=args.device,
            n_steps=args.steps,
            length_scale=args.length_scale,
            temperature=args.temperature,
            seed=args.seed,
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.out, wav, rate, subtype="PCM_16")
    print(f"wrote {args.out} ({len(wav) / rate:.2f} s at {rate} Hz)")
    return 0


def _eval_tts(args) -> int:
    from .evaluation.tts_bench import benchmark_tts

    report = benchmark_tts(
        args.tts,
        args.vocoder,
        args.manifest,
        speaker=args.speaker,
        device=args.device,
        out_dir=args.out_dir,
        n_steps=args.steps,
        temperature=args.temperature,
    )
    _show(report)
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hv", description="High Valyrian speech research tools")
    top = parser.add_subparsers(required=True, metavar="COMMAND")

    def add(parent, name: str, run, help: str) -> argparse.ArgumentParser:
        p = parent.add_parser(name, help=help, description=help)
        p.set_defaults(run=run)
        return p

    add(top, "doctor", _doctor, "Check this machine by running a small model on each device")
    add(top, "normalize", _normalize, "Print canonical spelling").add_argument("text")
    p = add(top, "phonemize", _phonemize, "Print IPA; notes on uncertain rules go to stderr")
    p.add_argument("text")
    p.add_argument("--json", action="store_true", help="one record per word")
    p = add(top, "tokenize", _tokenize, "Print phoneme symbols and vocabulary ids")
    p.add_argument("text")
    p.add_argument("--no-prosody", action="store_true", help="drop stress and punctuation")

    audio = top.add_parser("audio", help="Audio tools").add_subparsers(required=True)
    p = add(audio, "inspect", _audio_inspect, "Print metadata, quality metrics and flags")
    p.add_argument("file", type=Path)

    data = top.add_parser("dataset", help="Dataset tools").add_subparsers(required=True)
    p = add(data, "validate", _dataset_validate, "Check a manifest; exit 1 on any error")
    p.add_argument("manifest", type=Path)
    p.add_argument("--sources", type=Path, default=Path("datasets/sources.json"))
    p.add_argument("--no-audio", action="store_true", help="skip checks that read audio files")
    p.add_argument("--speaker-disjoint", action="store_true",
                   help="treat a speaker in two splits as an error")  # fmt: skip
    p = add(data, "stats", _dataset_stats, "Print durations and phoneme coverage")
    p.add_argument("manifest", type=Path)
    p = add(data, "fetch", _dataset_fetch, "List reference corpora, or download one")
    p.add_argument("name", nargs="?")
    p.add_argument("--yes", action="store_true", help="actually download")
    p.add_argument("--dir", type=Path, default=Path("datasets/raw"))
    p.add_argument("--max-shards", type=int, help="limit Hugging Face Parquet shards downloaded")
    p.add_argument("--registry", type=Path, default=Path("datasets/reference_corpora.toml"))
    p = add(data, "prepare", _dataset_prepare, "Convert a fetched donor corpus to 22.05 kHz WAVs")
    p.add_argument("name", help="corpus name in datasets/reference_corpora.toml")
    p.add_argument("--raw", type=Path, required=True, help="directory with fetched raw files")
    p.add_argument("--out", type=Path, required=True, help="output directory for wav/ and manifest")
    p.add_argument("--max-rows", type=int, help="cap rows for a quick test")
    p.add_argument("--text-col", help="override auto-detected text column in Parquet")
    p.add_argument("--speaker-col", help="speaker column in Parquet, if present")
    p.add_argument("--registry", type=Path, default=Path("datasets/reference_corpora.toml"))
    p = add(data, "merge", _dataset_merge, "Merge multiple prepared manifests into one")
    p.add_argument("manifests", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-hours-per-source", type=float)
    p.add_argument("--seed", type=int, default=0)

    training = top.add_parser("train", help="Training").add_subparsers(required=True)
    p = add(training, "asr", _train_asr, "Train the CTC model (synthetic data only, for now)")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, help="run directory; put it on Drive when on Colab")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    p.add_argument("--resume", action="store_true", help="continue from OUT/last.pt")
    p.add_argument("--stop-at", type=int, metavar="STEP", help="end this session early")
    p.add_argument("--probe-batch-size", action="store_true",
                   help="measure the largest batch that fits (CUDA only)")  # fmt: skip
    p = add(training, "tts", _train_tts, "Train Matcha-TTS from scratch on a 22.05 kHz manifest")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    p.add_argument("--resume", action="store_true", help="continue from OUT/last.pt")
    p.add_argument("--stop-at", type=int, metavar="STEP", help="end this session early")
    p = add(training, "vocoder", _train_vocoder, "Train HiFi-GAN vocoder from scratch")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    p.add_argument("--resume", action="store_true", help="continue from OUT/last.pt")
    p.add_argument("--stop-at", type=int, metavar="STEP", help="end this session early")

    p = add(top, "synth", _synth, "Synthesize speech from Matcha-TTS or a Piper ONNX voice")
    p.add_argument("text")
    p.add_argument("--tts", type=Path, help="Matcha-TTS last.pt checkpoint")
    p.add_argument("--vocoder", type=Path, help="HiFi-GAN checkpoint (omit for Griffin-Lim)")
    p.add_argument("--piper", type=Path, help="Category B Piper .onnx voice (uses HV IPA directly)")
    p.add_argument("--language", default="high_valyrian")
    p.add_argument("--speaker", help="speaker id from checkpoint")
    p.add_argument("--out", type=Path, required=True, help="output WAV file")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    p.add_argument("--steps", type=int, default=20, help="ODE sampling steps")
    p.add_argument("--length-scale", type=float, default=1.15)
    p.add_argument("--temperature", type=float, default=0.667)
    p.add_argument("--seed", type=int, default=0)

    ev = top.add_parser("eval", help="Evaluation benchmarks").add_subparsers(required=True)
    p = add(ev, "tts", _eval_tts, "Benchmark Matcha-TTS + HiFi-GAN voice quality and HV contrasts")
    p.add_argument("--tts", type=Path, required=True)
    p.add_argument("--vocoder", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--speaker", help="speaker id for High Valyrian synthesis")
    p.add_argument("--out-dir", type=Path, help="save benchmark.json and showcase WAVs here")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--temperature", type=float, default=0.667)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return int(args.run(args))
    except ModuleNotFoundError as e:
        if e.name != "torch":
            raise
        print("error: this command needs PyTorch: uv sync --extra train", file=sys.stderr)
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as e:
        print(f"error: {e}", file=sys.stderr)
    return 2
