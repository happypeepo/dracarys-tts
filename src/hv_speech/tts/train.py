"""Resumable Matcha-TTS training on real speech manifests.

Mirrors `asr/train.py` for Colab resilience: atomic `last.pt` checkpoints, bf16/fp16 loss scaling,
per-step deterministic seeding, crash-safe `metrics.jsonl` truncation on resume, and `run.json`
provenance with `"category": "A"` (models trained from scratch).
"""

import json
import math
import os
import platform
import subprocess
import time
import tomllib
from pathlib import Path

import soundfile as sf
import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import Tensor

from ..audio.mel import TTS_22K
from ..data.loader import SpeechBatch, SpeechLoader
from ..data.manifest import Utterance
from ..hardware import pick_device
from ..linguistics import tokenizer
from ..linguistics.tokenizer import SHARED_SYMBOLS
from .model import MatchaTTS
from .vocoder import griffin_lim


class _Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TTSModelConfig(_Config):
    n_mels: int = Field(TTS_22K.n_mels, gt=0)
    hidden: int = Field(192, gt=0)
    encoder_layers: int = Field(6, gt=0)
    encoder_heads: int = Field(2, gt=0)
    decoder_channels: int = Field(128, gt=0)
    speaker_dim: int = Field(64, gt=0)
    dropout: float = Field(0.1, ge=0, lt=1)
    sigma_min: float = Field(1e-4, gt=0)


class TTSOptimConfig(_Config):
    steps: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    accumulate: int = Field(1, gt=0)
    learning_rate: float = Field(gt=0)
    warmup_steps: int = Field(ge=0)
    weight_decay: float = Field(0.01, ge=0)
    clip_norm: float = Field(5.0, gt=0)


class TTSTrainConfig(_Config):
    seed: int
    eval_every: int = Field(gt=0)
    manifest: str
    val_split: str | None = "validation"
    max_train_utterances: int | None = Field(None, gt=0)
    model: TTSModelConfig
    optim: TTSOptimConfig

    @classmethod
    def from_toml(cls, path: str | Path) -> "TTSTrainConfig":
        return cls.model_validate(tomllib.loads(Path(path).read_text("utf-8")))


def _encode_shared(u: Utterance) -> list[int]:
    if u.phonemes is None:
        raise ValueError(f"{u.utterance_id}: TTS training requires phonemes")
    return tokenizer.encode_shared(tokenizer.split_shared(u.phonemes))


def _learning_rate(step: int, optim: TTSOptimConfig) -> float:
    """Linear warm-up, then cosine decay to zero."""
    if step < optim.warmup_steps:
        return optim.learning_rate * (step + 1) / optim.warmup_steps
    progress = (step - optim.warmup_steps) / max(1, optim.steps - optim.warmup_steps)
    return optim.learning_rate * 0.5 * (1 + math.cos(math.pi * progress))


def build_model(
    config: TTSTrainConfig, vocab: int = len(SHARED_SYMBOLS), n_speakers: int = 1
) -> MatchaTTS:
    return MatchaTTS(vocab=vocab, n_speakers=n_speakers, **config.model.model_dump())


def _speaker_ids(
    batch: SpeechBatch, speakers: dict[str, int], device: torch.device, *, strict: bool
) -> Tensor | None:
    if len(speakers) <= 1:
        return None
    ids = []
    for u in batch.utterances:
        if u.speaker_id not in speakers:
            if strict:
                raise ValueError(f"{u.utterance_id}: unknown speaker_id {u.speaker_id!r}")
            ids.append(0)
        else:
            ids.append(speakers[u.speaker_id])
    return torch.tensor(ids, dtype=torch.long, device=device)


def _check_alignable(batch: SpeechBatch) -> None:
    assert batch.token_lengths is not None
    for u, mel_len, tok_len in zip(
        batch.utterances, batch.mel_lengths.tolist(), batch.token_lengths.tolist(), strict=True
    ):
        if mel_len < tok_len:
            raise ValueError(
                f"{u.utterance_id}: {mel_len} mel frames cannot align {tok_len} phoneme tokens"
            )


def _compute_mel_stats(loader: SpeechLoader) -> tuple[Tensor, Tensor]:
    """Compute per-bin mean and std over all valid frames of `loader` in float64."""
    n_mels = loader.mel_config.n_mels
    sum_x = torch.zeros(n_mels, dtype=torch.float64)
    sum_x2 = torch.zeros(n_mels, dtype=torch.float64)
    count = 0
    for batch in loader.iter_batches(epoch=0):
        for mel, length in zip(batch.mels, batch.mel_lengths.tolist(), strict=True):
            valid = mel[:length].to(torch.float64)
            sum_x += valid.sum(dim=0)
            sum_x2 += valid.pow(2).sum(dim=0)
            count += length
    if count == 0:
        raise ValueError("cannot compute mel statistics from zero frames")
    mean = sum_x / count
    var = (sum_x2 / count - mean.pow(2)).clamp(min=1e-10)
    return mean.float(), var.sqrt().float()


@torch.no_grad()
def evaluate(
    model: MatchaTTS,
    loader: SpeechLoader,
    speakers: dict[str, int],
    device: torch.device,
    seed: int,
) -> dict[str, float]:
    """Evaluate total, prior, duration, and flow losses on the validation split."""
    model.eval()
    torch.manual_seed(seed)
    totals = {
        "val_loss": 0.0,
        "val_prior_loss": 0.0,
        "val_duration_loss": 0.0,
        "val_flow_loss": 0.0,
    }
    n_batches = 0
    for batch in loader.iter_batches(epoch=0):
        _check_alignable(batch)
        assert batch.tokens is not None and batch.token_lengths is not None
        spk = _speaker_ids(batch, speakers, device, strict=False)
        out = model(
            batch.tokens.to(device),
            batch.token_lengths.to(device),
            batch.mels.to(device),
            batch.mel_lengths.to(device),
            speaker_ids=spk,
        )
        totals["val_loss"] += out["loss"].item()
        totals["val_prior_loss"] += out["prior_loss"].item()
        totals["val_duration_loss"] += out["duration_loss"].item()
        totals["val_flow_loss"] += out["flow_loss"].item()
        n_batches += 1
    model.train()
    return {k: v / max(1, n_batches) for k, v in totals.items()}


def _git_state() -> str:
    here = Path(__file__).parent
    run = ["git", "-C", str(here), "describe", "--always", "--dirty", "--abbrev=12"]
    result = subprocess.run(run, capture_output=True, text=True, check=False)
    return result.stdout.strip() or "no commit"


def _save(path: Path, state: dict) -> None:
    """Write beside the target, then rename, so a killed run never leaves half a file."""
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


@torch.no_grad()
def _export_sample(
    model: MatchaTTS,
    loader: SpeechLoader,
    speakers: dict[str, int],
    device: torch.device,
    seed: int,
    out: Path,
) -> None:
    """Write one rolling Griffin-Lim preview WAV so the live dashboard can play progress."""
    was_training = model.training
    model.eval()
    batch = loader.collate([0])
    assert batch.tokens is not None and batch.token_lengths is not None
    spk = _speaker_ids(batch, speakers, device, strict=False)
    gen = torch.Generator(device=device).manual_seed(seed)
    mels, mel_lengths = model.synthesize(
        batch.tokens.to(device),
        batch.token_lengths.to(device),
        speaker_ids=spk,
        n_steps=20,
        temperature=0.667,
        generator=gen,
    )
    wav = griffin_lim(mels[:, : int(mel_lengths[0])], TTS_22K, n_iter=16)[0].cpu().numpy()
    tmp = out / "latest_sample.tmp.wav"
    sf.write(tmp, wav, TTS_22K.sample_rate, subtype="PCM_16")
    os.replace(tmp, out / "latest_sample.wav")
    if was_training:
        model.train()


def train_tts(
    config: TTSTrainConfig,
    out: Path,
    *,
    device: str = "auto",
    resume: bool = False,
    stop_at: int | None = None,
) -> dict:
    """Train Matcha-TTS and return the last evaluation (or last logged row if no val split)."""
    if config.model.n_mels != TTS_22K.n_mels:
        raise ValueError(
            f"config.model.n_mels={config.model.n_mels} does not match TTS_22K ({TTS_22K.n_mels})"
        )
    dev = pick_device(device)
    checkpoint, log = out / "last.pt", out / "metrics.jsonl"
    if checkpoint.exists() and not resume:
        raise FileExistsError(f"{checkpoint} exists: pass --resume, or choose another --out")
    if resume and not checkpoint.exists():
        raise FileNotFoundError(f"nothing to resume at {checkpoint}")
    out.mkdir(parents=True, exist_ok=True)

    train_loader = SpeechLoader(
        config.manifest,
        TTS_22K,
        config.optim.batch_size,
        split="train",
        seed=config.seed,
        shuffle=True,
        max_rows=config.max_train_utterances,
        encode=_encode_shared,
    )
    val_loader: SpeechLoader | None = None
    if config.val_split:
        val_loader = SpeechLoader(
            config.manifest,
            TTS_22K,
            config.optim.batch_size,
            split=config.val_split,
            shuffle=False,
            encode=_encode_shared,
        )
    speakers = {sid: i for i, sid in enumerate(sorted({u.speaker_id for u in train_loader.rows}))}
    seen_symbols = sorted(
        {sym for u in train_loader.rows if u.phonemes for sym in tokenizer.split_shared(u.phonemes)}
    )

    torch.manual_seed(config.seed)
    model = build_model(config, vocab=len(SHARED_SYMBOLS), n_speakers=len(speakers)).to(dev)
    optimizer = torch.optim.AdamW(
        model.parameters(), config.optim.learning_rate, weight_decay=config.optim.weight_decay
    )
    # Older cards such as the T4 lack native bf16; fp16 needs loss scaling to avoid underflow.
    bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    dtype = torch.bfloat16 if bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda" and not bf16)

    start = 0
    if resume:
        state = torch.load(checkpoint, map_location=dev, weights_only=True)
        if (
            state["symbols"] != list(SHARED_SYMBOLS)
            or state["config"] != config.model_dump()
            or state["speakers"] != speakers
        ):
            raise ValueError("the checkpoint was made with a different config, vocab, or speakers")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if state["scaler"]:
            scaler.load_state_dict(state["scaler"])
        start = state["step"]
        rows = log.read_text("utf-8").splitlines() if log.exists() else []
        kept = []
        for row in rows:
            try:
                if json.loads(row)["step"] <= start:
                    kept.append(row)
            except json.JSONDecodeError:
                if row is not rows[-1]:
                    raise
        log.write_text("".join(r + "\n" for r in kept), encoding="utf-8")
        run = json.loads((out / "run.json").read_text("utf-8"))
    else:
        stats_loader = SpeechLoader(
            config.manifest,
            TTS_22K,
            config.optim.batch_size,
            split="train",
            shuffle=False,
            max_rows=config.max_train_utterances,
        )
        mean, std = _compute_mel_stats(stats_loader)
        model.set_mel_stats(mean, std)
        log.write_text("", encoding="utf-8")
        run = {
            "category": "A",
            "config": config.model_dump(),
            "speakers": speakers,
            "parameters": sum(p.numel() for p in model.parameters()),
            "sessions": [],
        }

    end = config.optim.steps if stop_at is None else min(config.optim.steps, stop_at)
    if end <= start:
        raise ValueError(f"nothing to train: already at step {start}, asked to stop at {end}")
    session = {
        "first_step": start + 1,
        "device": str(dev),
        "device_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else dev.type,
        "precision": str(dtype) if dev.type == "cuda" else "torch.float32",
        "torch": torch.__version__,
        "python": platform.python_version(),
        "code": _git_state(),
    }
    run["sessions"].append(session)
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")

    # Map every global micro-batch index deterministically to `(epoch, batch_in_epoch)` so a
    # resumed run sees the exact same clips in the exact same order as an uninterrupted run.
    batches_per_epoch = len(train_loader)
    cached_epoch = -1
    cached_plan: list[list[int]] = []

    result: dict = {}
    began = time.perf_counter()
    model.train()
    with log.open("a", encoding="utf-8") as metrics:
        for step in range(start, end):
            torch.manual_seed(config.seed * 1_000_003 + step)
            rate = _learning_rate(step, config.optim)
            for group in optimizer.param_groups:
                group["lr"] = rate

            total = prior_total = dur_total = flow_total = 0.0
            epoch = 0
            for micro in range(config.optim.accumulate):
                global_idx = step * config.optim.accumulate + micro
                epoch = global_idx // batches_per_epoch
                if epoch != cached_epoch:
                    cached_plan = train_loader.plan(epoch)
                    cached_epoch = epoch
                batch = train_loader.collate(cached_plan[global_idx % batches_per_epoch])
                _check_alignable(batch)
                assert batch.tokens is not None and batch.token_lengths is not None
                spk = _speaker_ids(batch, speakers, dev, strict=True)

                with torch.autocast(dev.type, dtype=dtype, enabled=dev.type == "cuda"):
                    losses = model(
                        batch.tokens.to(dev),
                        batch.token_lengths.to(dev),
                        batch.mels.to(dev),
                        batch.mel_lengths.to(dev),
                        speaker_ids=spk,
                    )
                    loss = losses["loss"] / config.optim.accumulate
                scaler.scale(loss).backward()
                total += loss.item()
                prior_total += losses["prior_loss"].item() / config.optim.accumulate
                dur_total += losses["duration_loss"].item() / config.optim.accumulate
                flow_total += losses["flow_loss"].item() / config.optim.accumulate

            if not math.isfinite(total):
                raise FloatingPointError(f"loss is {total} at step {step + 1}")
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.optim.clip_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            done = step + 1
            row: dict = {
                "step": done,
                "epoch": epoch,
                "loss": total,
                "prior_loss": prior_total,
                "duration_loss": dur_total,
                "flow_loss": flow_total,
                "lr": rate,
                "grad_norm": norm.item(),
            }
            if done % config.eval_every == 0 or done == end:
                if val_loader is not None:
                    result = evaluate(model, val_loader, speakers, dev, seed=config.seed)
                    row |= result
                else:
                    result = dict(row)
                row["session_seconds"] = round(time.perf_counter() - began, 2)
                _export_sample(model, val_loader or train_loader, speakers, dev, config.seed, out)
                _save(
                    checkpoint,
                    {
                        "step": done,
                        "epoch": epoch,
                        "config": config.model_dump(),
                        "symbols": list(SHARED_SYMBOLS),
                        "seen_symbols": seen_symbols,
                        "speakers": speakers,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict(),
                    },
                )
                val_str = f"  val {result['val_loss']:.3f}" if "val_loss" in result else ""
                print(
                    f"step {done:>6}  ep {epoch:>3}  loss {total:.3f} "
                    f"(prior {prior_total:.3f} dur {dur_total:.3f} flow {flow_total:.3f})"
                    f"{val_str}",
                    flush=True,
                )
            metrics.write(json.dumps(row) + "\n")
            metrics.flush()
    return result
