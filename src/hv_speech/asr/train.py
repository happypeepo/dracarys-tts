"""Resumable CTC training.

Only a synthetic task exists so far: made-up "phonemes" that are fixed random mel patterns plus
noise. It proves that the model, loss, optimizer, checkpoints and decoding work together. It says
nothing about speech, and its error rate must never be reported as a speech result.
"""

import json
import math
import os
import platform
import subprocess
import time
import tomllib
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import Tensor

from ..evaluation.metrics import error_rate
from ..hardware import pick_device
from ..linguistics.tokenizer import SYMBOLS
from .model import CTCModel, ctc_loss, greedy_decode

MIN_FRAMES, MAX_FRAMES = 8, 14  # length of one synthetic symbol


class _Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelConfig(_Config):
    n_mels: int = Field(gt=0)
    channels: int = Field(gt=0)
    hidden: int = Field(gt=0)
    layers: int = Field(gt=0)
    dropout: float = Field(0.0, ge=0, lt=1)


class SyntheticData(_Config):
    kind: Literal["synthetic"]
    min_symbols: int = Field(gt=0)
    max_symbols: int = Field(gt=0)
    noise: float = Field(ge=0)


class OptimConfig(_Config):
    steps: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    accumulate: int = Field(1, gt=0)
    learning_rate: float = Field(gt=0)
    warmup_steps: int = Field(ge=0)
    weight_decay: float = Field(0.01, ge=0)
    clip_norm: float = Field(5.0, gt=0)


class TrainConfig(_Config):
    seed: int
    eval_every: int = Field(gt=0)
    model: ModelConfig
    data: SyntheticData
    optim: OptimConfig

    @classmethod
    def from_toml(cls, path: str | Path) -> "TrainConfig":
        return cls.model_validate(tomllib.loads(Path(path).read_text("utf-8")))


def synthetic_batch(
    config: TrainConfig, split: Literal["train", "eval"], step: int, micro: int = 0
) -> tuple[Tensor, Tensor, list[list[int]]]:
    """A batch that depends only on its arguments, so a resumed run sees the same data."""
    first = 5  # skip padding, unknown, space, stress and length
    templates = np.random.default_rng([config.seed, 2]).standard_normal(
        (len(SYMBOLS), config.model.n_mels)
    )
    rng = np.random.default_rng([config.seed, split == "eval", step, micro])
    mels, targets = [], []
    for _ in range(config.optim.batch_size):
        size = rng.integers(config.data.min_symbols, config.data.max_symbols + 1)
        # Steps of 1..V-1 around the ring of ids: two equal neighbours never occur.
        count = len(SYMBOLS) - first
        target = first + np.cumsum(rng.integers(1, count, size)) % count
        frames = templates[np.repeat(target, rng.integers(MIN_FRAMES, MAX_FRAMES + 1, size))]
        mels.append(
            torch.from_numpy(frames + config.data.noise * rng.standard_normal(frames.shape))
        )
        targets.append(target.tolist())
    lengths = torch.tensor([len(m) for m in mels])
    return torch.nn.utils.rnn.pad_sequence(mels, batch_first=True).float(), lengths, targets


def learning_rate(step: int, optim: OptimConfig) -> float:
    """Linear warm-up, then a cosine down to zero."""
    if step < optim.warmup_steps:
        return optim.learning_rate * (step + 1) / optim.warmup_steps
    progress = (step - optim.warmup_steps) / max(1, optim.steps - optim.warmup_steps)
    return optim.learning_rate * 0.5 * (1 + math.cos(math.pi * progress))


def build_model(config: TrainConfig) -> CTCModel:
    return CTCModel(vocab=len(SYMBOLS), **config.model.model_dump())


@torch.no_grad()
def evaluate(model: CTCModel, config: TrainConfig, device: torch.device, batches: int = 4) -> dict:
    model.eval()
    refs, hyps, losses = [], [], []
    for i in range(batches):
        mels, lengths, targets = synthetic_batch(config, "eval", i)
        log_probs, out_lengths = model(mels.to(device), lengths)
        losses.append(ctc_loss(log_probs, out_lengths, targets).item())
        refs += targets
        hyps += greedy_decode(log_probs, out_lengths)
    model.train()
    return {"eval_loss": sum(losses) / batches, "synthetic_per": error_rate(refs, hyps)}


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


def train(
    config: TrainConfig, out: Path, *, device: str = "auto", resume: bool = False,
    stop_at: int | None = None,
) -> dict:  # fmt: skip
    """Train and return the last evaluation. `stop_at` ends a session early but cleanly."""
    dev = pick_device(device)
    checkpoint, log = out / "last.pt", out / "metrics.jsonl"
    if checkpoint.exists() and not resume:
        raise FileExistsError(f"{checkpoint} exists: pass --resume, or choose another --out")
    if resume and not checkpoint.exists():
        raise FileNotFoundError(f"nothing to resume at {checkpoint}")
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(config.seed)
    model = build_model(config).to(dev)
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
        if state["symbols"] != list(SYMBOLS) or state["config"] != config.model_dump():
            raise ValueError("the checkpoint was made with a different config or vocabulary")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        # Empty when the last session needed no scaling (bf16, CPU). Colab may switch cards.
        if state["scaler"]:
            scaler.load_state_dict(state["scaler"])
        start = state["step"]
        # Drop log lines written after the checkpoint: those steps are about to run again.
        # A kill can also cut the final line short; that step is about to run again too.
        rows = log.read_text("utf-8").splitlines() if log.exists() else []
        kept = []
        for row in rows:
            try:
                if json.loads(row)["step"] <= start:
                    kept.append(row)
            except json.JSONDecodeError:
                if row is not rows[-1]:  # only a killed final write is expected
                    raise
        log.write_text("".join(r + "\n" for r in kept), encoding="utf-8")
        run = json.loads((out / "run.json").read_text("utf-8"))
    else:
        log.write_text("", encoding="utf-8")
        run = {
            "config": config.model_dump(),
            "data": "SYNTHETIC random patterns, not speech",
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
    result: dict = {}
    began = time.perf_counter()
    with log.open("a", encoding="utf-8") as metrics:
        for step in range(start, end):
            # Seeding every step makes dropout depend on the step alone, so resuming is exact.
            torch.manual_seed(config.seed * 1_000_003 + step)
            rate = learning_rate(step, config.optim)
            for group in optimizer.param_groups:
                group["lr"] = rate
            total = 0.0
            for micro in range(config.optim.accumulate):
                mels, lengths, targets = synthetic_batch(config, "train", step, micro)
                with torch.autocast(dev.type, dtype=dtype, enabled=dev.type == "cuda"):
                    log_probs, out_lengths = model(mels.to(dev), lengths)
                loss = ctc_loss(log_probs, out_lengths, targets) / config.optim.accumulate
                scaler.scale(loss).backward()
                total += loss.item()
            if not math.isfinite(total):
                raise FloatingPointError(f"loss is {total} at step {step + 1}")
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.optim.clip_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            done = step + 1
            row = {"step": done, "loss": total, "lr": rate, "grad_norm": norm.item()}
            if done % config.eval_every == 0 or done == end:
                result = evaluate(model, config, dev)
                row |= result | {"session_seconds": round(time.perf_counter() - began, 2)}
                _save(checkpoint, {
                    "step": done, "config": config.model_dump(), "symbols": list(SYMBOLS),
                    "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                })  # fmt: skip
                print(f"step {done:>5}  loss {total:.3f}  synthetic PER "
                      f"{result['synthetic_per']:.1%}", flush=True)  # fmt: skip
            metrics.write(json.dumps(row) + "\n")
            metrics.flush()
    return result


def largest_batch(config: TrainConfig, limit: int = 1024) -> tuple[int, bool]:
    """Double the batch until CUDA runs out of memory. Returns the size, and whether it ran out.

    Every item is as long as the config allows. Use about 80% of the result for real training,
    because fragmentation and evaluation need room too. Runs in float32, so it errs low.
    """
    dev = pick_device("cuda")
    model = build_model(config).to(dev)
    optimizer = torch.optim.AdamW(model.parameters())
    best, size, full = 0, 1, False
    while size <= limit:
        trial = config.model_copy(update={
            "optim": config.optim.model_copy(update={"batch_size": size}),
            "data": config.data.model_copy(update={"min_symbols": config.data.max_symbols}),
        })  # fmt: skip
        try:
            _, _, targets = synthetic_batch(trial, "train", 0)
            frames = config.data.max_symbols * MAX_FRAMES
            mels = torch.randn(size, frames, config.model.n_mels, device=dev)
            ctc_loss(*model(mels, torch.full((size,), frames)), targets).backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        except torch.OutOfMemoryError:
            full = True
            break
        best, size = size, size * 2
    torch.cuda.empty_cache()
    return best, full
