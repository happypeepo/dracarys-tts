"""Resumable HiFi-GAN vocoder training on 22.05 kHz speech manifests.

Each step samples fixed-length waveform crops `(batch, segment_size)`, computes ground-truth
log-mel spectrograms with `TTS_22K`, updates the multi-period and multi-scale discriminators,
and then updates the generator with adversarial + feature-matching + mel L1 losses.
"""

import json
import math
import os
import platform
import subprocess
import time
import tomllib
from functools import lru_cache
from itertools import chain
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import Tensor

from ..audio.mel import TTS_22K, log_mel
from ..data.manifest import Utterance
from ..data.manifest import load as load_manifest
from ..hardware import pick_device
from .vocoder import (
    HiFiGANGenerator,
    MultiPeriodDiscriminator,
    MultiScaleDiscriminator,
    discriminator_loss,
    feature_matching_loss,
    generator_adv_loss,
    mel_l1_loss,
)


class _Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class VocoderModelConfig(_Config):
    n_mels: int = Field(80, gt=0)
    channels: int = Field(128, gt=0)
    upsample_rates: tuple[int, ...] = (8, 8, 2, 2)
    upsample_kernels: tuple[int, ...] = (16, 16, 4, 4)
    resblock_kernels: tuple[int, ...] = (3, 7, 11)
    disc_channels: int = Field(32, gt=0)

    @model_validator(mode="after")
    def _valid_upsampling(self) -> "VocoderModelConfig":
        if len(self.upsample_rates) != len(self.upsample_kernels):
            raise ValueError("upsample_rates and upsample_kernels must have the same length")
        if math.prod(self.upsample_rates) != TTS_22K.hop_length:
            raise ValueError(
                f"prod(upsample_rates) must equal TTS_22K.hop_length ({TTS_22K.hop_length})"
            )
        if self.channels % (2 ** len(self.upsample_rates)) != 0:
            raise ValueError(
                f"channels ({self.channels}) must be divisible by 2**{len(self.upsample_rates)}"
            )
        return self


class VocoderOptimConfig(_Config):
    steps: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    learning_rate: float = Field(2e-4, gt=0)
    betas: tuple[float, float] = (0.8, 0.99)
    lr_decay: float = Field(0.99998, gt=0, le=1.0)
    weight_decay: float = Field(0.0, ge=0)


class VocoderTrainConfig(_Config):
    seed: int = 0
    eval_every: int = Field(gt=0)
    manifest: str
    segment_size: int = Field(8192, gt=0)
    mel_loss_weight: float = Field(45.0, gt=0)
    fm_loss_weight: float = Field(2.0, ge=0)
    model: VocoderModelConfig = VocoderModelConfig()
    optim: VocoderOptimConfig

    @model_validator(mode="after")
    def _valid_segment_size(self) -> "VocoderTrainConfig":
        min_samples = TTS_22K.n_fft - TTS_22K.hop_length
        if self.segment_size % TTS_22K.hop_length != 0:
            raise ValueError(
                f"segment_size ({self.segment_size}) must be divisible by "
                f"TTS_22K.hop_length ({TTS_22K.hop_length})"
            )
        if self.segment_size <= min_samples:
            raise ValueError(f"segment_size must exceed {min_samples} samples for STFT padding")
        return self

    @classmethod
    def from_toml(cls, path: str | Path) -> "VocoderTrainConfig":
        return cls.model_validate(tomllib.loads(Path(path).read_text("utf-8")))


def build_generator(config: VocoderModelConfig) -> HiFiGANGenerator:
    return HiFiGANGenerator(
        n_mels=config.n_mels,
        channels=config.channels,
        upsample_rates=config.upsample_rates,
        upsample_kernels=config.upsample_kernels,
        resblock_kernels=config.resblock_kernels,
    )


def vocoder_lr(step: int, optim: VocoderOptimConfig) -> float:
    """Pure step-indexed exponential decay so resumed runs see identical learning rates."""
    return optim.learning_rate * (optim.lr_decay**step)


@lru_cache(maxsize=4096)
def _read_mono_cached(path_str: str, mtime_ns: int, utterance_id: str) -> np.ndarray:
    del mtime_ns  # cache key invalidation only
    path = Path(path_str)
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != TTS_22K.sample_rate:
        raise ValueError(f"{utterance_id}: audio is {rate} Hz, expected {TTS_22K.sample_rate} Hz")
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError(f"{utterance_id}: audio is empty or contains non-finite samples")
    return samples.mean(axis=1)


def _read_mono(path: Path, utterance_id: str) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"{utterance_id}: audio file not found: {path}")
    return _read_mono_cached(str(path), path.stat().st_mtime_ns, utterance_id)


def _sample_batch(
    rows: list[Utterance],
    root: Path,
    segment_size: int,
    batch_size: int,
    seed: int,
    step: int,
    *,
    is_eval: bool = False,
) -> tuple[Tensor, Tensor]:
    """Deterministic `(real_wav, mels)` crop batch for `(seed, is_eval, step)`."""
    rng = np.random.default_rng([seed, int(is_eval), step])
    indices = rng.integers(0, len(rows), size=batch_size)
    clips: list[np.ndarray] = []
    for idx in indices:
        row = rows[int(idx)]
        wav = _read_mono(root / row.audio_path, row.utterance_id)
        if len(wav) >= segment_size:
            start = int(rng.integers(0, len(wav) - segment_size + 1))
            crop = wav[start : start + segment_size]
        else:
            # Pad short clips with silence on the right so every item matches segment_size.
            crop = np.pad(wav, (0, segment_size - len(wav)))
        clips.append(crop)
    real_wav = torch.from_numpy(np.stack(clips)).float()  # (batch, segment_size)
    mels = log_mel(real_wav, TTS_22K).transpose(1, 2)  # (batch, segment_size // 256, n_mels)
    return real_wav, mels


@torch.no_grad()
def evaluate_vocoder(
    generator: HiFiGANGenerator,
    rows: list[Utterance],
    root: Path,
    config: VocoderTrainConfig,
    device: torch.device,
    batches: int = 4,
) -> dict[str, float]:
    generator.eval()
    losses = []
    for i in range(batches):
        real_wav, mels = _sample_batch(
            rows, root, config.segment_size, config.optim.batch_size, config.seed, i, is_eval=True
        )
        fake_wav = generator(mels.to(device))
        losses.append(mel_l1_loss(real_wav.to(device), fake_wav, TTS_22K).item())
    generator.train()
    return {"eval_mel_l1": sum(losses) / len(losses)}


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
def _export_vocoder_sample(
    generator: HiFiGANGenerator,
    rows: list[Utterance],
    root: Path,
    config: VocoderTrainConfig,
    device: torch.device,
    out: Path,
) -> None:
    """Write one rolling reconstructed eval WAV so the live dashboard can audition HiFi-GAN."""
    was_training = generator.training
    generator.eval()
    _, mels = _sample_batch(rows, root, config.segment_size, 1, config.seed, 0, is_eval=True)
    wav = generator(mels.to(device))[0].float().cpu().numpy()
    tmp = out / "latest_sample.tmp.wav"
    sf.write(tmp, wav, TTS_22K.sample_rate, subtype="PCM_16")
    os.replace(tmp, out / "latest_sample.wav")
    if was_training:
        generator.train()


def train_vocoder(
    config: VocoderTrainConfig,
    out: Path,
    *,
    device: str = "auto",
    resume: bool = False,
    stop_at: int | None = None,
) -> dict:
    """Train HiFi-GAN and return the last evaluation. `stop_at` ends a session early cleanly."""
    dev = pick_device(device)
    manifest_path = Path(config.manifest)
    all_rows = load_manifest(manifest_path)
    train_rows = [r for r in all_rows if r.split == "train"]
    if not train_rows:
        raise ValueError(f"no train utterances in {manifest_path}")
    for row in all_rows:
        if row.sample_rate != TTS_22K.sample_rate:
            raise ValueError(
                f"{row.utterance_id}: manifest sample_rate is {row.sample_rate} Hz, "
                f"expected {TTS_22K.sample_rate} Hz"
            )
    eval_rows = [r for r in all_rows if r.split == "validation"] or train_rows
    root = manifest_path.parent

    out = Path(out)
    checkpoint, log = out / "last.pt", out / "metrics.jsonl"
    if checkpoint.exists() and not resume:
        raise FileExistsError(f"{checkpoint} exists: pass --resume, or choose another --out")
    if resume and not checkpoint.exists():
        raise FileNotFoundError(f"nothing to resume at {checkpoint}")
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(config.seed)
    generator = build_generator(config.model).to(dev)
    mpd = MultiPeriodDiscriminator(base_channels=config.model.disc_channels).to(dev)
    msd = MultiScaleDiscriminator(base_channels=config.model.disc_channels).to(dev)

    opt_g = torch.optim.AdamW(
        generator.parameters(),
        lr=config.optim.learning_rate,
        betas=config.optim.betas,
        weight_decay=config.optim.weight_decay,
    )
    opt_d = torch.optim.AdamW(
        chain(mpd.parameters(), msd.parameters()),
        lr=config.optim.learning_rate,
        betas=config.optim.betas,
        weight_decay=config.optim.weight_decay,
    )

    start = 0
    if resume:
        state = torch.load(checkpoint, map_location=dev, weights_only=True)
        if state["config"] != config.model_dump():
            raise ValueError("the checkpoint was made with a different config")
        generator.load_state_dict(state["generator"])
        mpd.load_state_dict(state["mpd"])
        msd.load_state_dict(state["msd"])
        opt_g.load_state_dict(state["opt_g"])
        opt_d.load_state_dict(state["opt_d"])
        start = state["step"]
        rows_txt = log.read_text("utf-8").splitlines() if log.exists() else []
        kept = []
        for row_txt in rows_txt:
            try:
                if json.loads(row_txt)["step"] <= start:
                    kept.append(row_txt)
            except json.JSONDecodeError:
                if row_txt is not rows_txt[-1]:  # only a killed final write is expected
                    raise
        log.write_text("".join(r + "\n" for r in kept), encoding="utf-8")
        run = json.loads((out / "run.json").read_text("utf-8"))
    else:
        log.write_text("", encoding="utf-8")
        run = {
            "category": "A",
            "config": config.model_dump(),
            "manifest": str(manifest_path),
            "parameters": {
                "generator": sum(p.numel() for p in generator.parameters()),
                "mpd": sum(p.numel() for p in mpd.parameters()),
                "msd": sum(p.numel() for p in msd.parameters()),
            },
            "sessions": [],
        }

    end = config.optim.steps if stop_at is None else min(config.optim.steps, stop_at)
    if end <= start:
        raise ValueError(f"nothing to train: already at step {start}, asked to stop at {end}")

    # Keep vocoder training in float32 (or native bf16 on CUDA) — fp16 GANs are prone to collapse.
    bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    session = {
        "first_step": start + 1,
        "device": str(dev),
        "device_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else dev.type,
        "precision": "torch.bfloat16" if bf16 else "torch.float32",
        "torch": torch.__version__,
        "python": platform.python_version(),
        "code": _git_state(),
    }
    run["sessions"].append(session)
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")

    result: dict[str, float] = {}
    began = time.perf_counter()
    with log.open("a", encoding="utf-8") as metrics:
        for step in range(start, end):
            torch.manual_seed(config.seed * 1_000_003 + step)
            rate = vocoder_lr(step, config.optim)
            for opt in (opt_g, opt_d):
                for group in opt.param_groups:
                    group["lr"] = rate

            real_wav, mels = _sample_batch(
                train_rows, root, config.segment_size, config.optim.batch_size, config.seed, step
            )
            real_wav = real_wav.to(dev)
            mels = mels.to(dev)

            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
                fake_wav = generator(mels)

            # 1. Discriminator step (MPD + MSD) against detached generator output.
            opt_d.zero_grad(set_to_none=True)
            fake_det = fake_wav.detach()
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
                mpd_r, _ = mpd(real_wav)
                mpd_f, _ = mpd(fake_det)
                msd_r, _ = msd(real_wav)
                msd_f, _ = msd(fake_det)
            loss_d = discriminator_loss(
                [s.float() for s in mpd_r], [s.float() for s in mpd_f]
            ) + discriminator_loss([s.float() for s in msd_r], [s.float() for s in msd_f])
            loss_d.backward()
            opt_d.step()

            # 2. Generator step: adversarial + feature matching + log-mel L1.
            opt_g.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
                _, mpd_fr = mpd(real_wav)
                mpd_f, mpd_ff = mpd(fake_wav)
                _, msd_fr = msd(real_wav)
                msd_f, msd_ff = msd(fake_wav)
            loss_adv = generator_adv_loss([s.float() for s in mpd_f]) + generator_adv_loss(
                [s.float() for s in msd_f]
            )
            loss_fm = feature_matching_loss(
                [[f.float() for f in fs] for fs in mpd_fr],
                [[f.float() for f in fs] for fs in mpd_ff],
            ) + feature_matching_loss(
                [[f.float() for f in fs] for fs in msd_fr],
                [[f.float() for f in fs] for fs in msd_ff],
            )
            loss_mel = mel_l1_loss(real_wav, fake_wav.float(), TTS_22K)
            loss_g = loss_adv + config.fm_loss_weight * loss_fm + config.mel_loss_weight * loss_mel
            loss_g.backward()
            opt_g.step()

            if not (math.isfinite(loss_d.item()) and math.isfinite(loss_g.item())):
                raise FloatingPointError(
                    f"non-finite loss at step {step + 1}: d={loss_d.item()}, g={loss_g.item()}"
                )

            done = step + 1
            row: dict = {
                "step": done,
                "loss_d": loss_d.item(),
                "loss_g": loss_g.item(),
                "loss_mel": loss_mel.item(),
                "loss_fm": loss_fm.item(),
                "loss_adv": loss_adv.item(),
                "lr": rate,
            }
            if done % config.eval_every == 0 or done == end:
                result = evaluate_vocoder(generator, eval_rows, root, config, dev)
                row |= result | {"session_seconds": round(time.perf_counter() - began, 2)}
                _export_vocoder_sample(generator, eval_rows, root, config, dev, out)
                _save(
                    checkpoint,
                    {
                        "step": done,
                        "config": config.model_dump(),
                        "generator": generator.state_dict(),
                        "mpd": mpd.state_dict(),
                        "msd": msd.state_dict(),
                        "opt_g": opt_g.state_dict(),
                        "opt_d": opt_d.state_dict(),
                    },
                )
                print(
                    f"step {done:>6}  loss_g {loss_g.item():.3f}  loss_d {loss_d.item():.3f}  "
                    f"eval_mel_l1 {result['eval_mel_l1']:.3f}",
                    flush=True,
                )
            metrics.write(json.dumps(row) + "\n")
            metrics.flush()

    return result
