# Compute budget

**Measured** means we ran it. **Calculated** is arithmetic from known sizes. **Published** comes from
the cited paper. Anything about a GPU here is *not* measured: no CUDA run has happened yet.

## Measured on the MacBook Air M4 (24 GB), 2026-12-25

One full training step (forward, loss, backward, update) of the 9.28M-parameter BiLSTM-CTC model:
4 layers, 320 units, 16 clips of 12 s, float32, torch 2.16, random inputs.

| Device | Median step | Speed |
|---|---|---|
| CPU | 0.90 s | 212x real time |
| MPS (Apple GPU) | 3.71 s | 52x real time |

The CPU is about four times faster for this model, so `--device auto` picks CUDA or else the CPU.
Each median covers only five steps on a laptop without a fan, so long runs may be slower. Convolutions
and attention suit GPUs better than LSTMs do, so measure again for the Conformer.

## What that implies (calculated)

| Job | Arithmetic | Time on the M4 CPU |
|---|---|---|
| Mini LibriSpeech, one epoch | ~5 h of audio / 212 | ~1.5 min |
| Mini LibriSpeech, 60 epochs | 60 x 85 s | ~1.5 h |
| All from-scratch STT runs up to 3 h of data | 4.75 h x 100 epochs x 3 seeds / 212 | ~7 h |

Loading, padding and evaluation are extra. "About 5 h" is inferred from the name *train-clean-5*.

**So the first real STT experiment does not need Colab.**

## Memory and storage (calculated)

Training with AdamW needs 16 bytes per parameter (weight, gradient, two moments) before activations.
Activations usually dominate and must be measured: `hv train asr --probe-batch-size` does that on CUDA.

| Model | Parameters | Fixed training memory | Checkpoint with optimizer |
|---|---|---|---|
| BiLSTM-CTC, 320 x 4 | 9.28M | 0.15 GB | 111 MB |
| BiLSTM-CTC, 512 x 4 | 23.5M | 0.38 GB | 282 MB |
| Matcha-TTS, without vocoder | 18.2M | 0.29 GB | 218 MB |
| VITS, without discriminators | 36.3M | 0.58 GB | 436 MB |
| XLS-R-300m, all layers trained | 317M | 5.1 GB | 3.8 GB |
| Open Cuddle-4B LoRA, codec on CPU | 46.6M of 5.27B | ~9.9 GB | adapter only |

| Audio | Per hour | 10 hours |
|---|---|---|
| 48 kHz 24-bit masters | 518 MB | 5.2 GB |
| 24 kHz 16-bit, for TTS | 173 MB | 1.7 GB |
| 16 kHz 16-bit, for STT | 115 MB | 1.2 GB |

These are WAV sizes; FLAC is smaller. The laptop had about 90 GB free on the day.

## TTS is the expensive part (published)

| Work | Budget |
|---|---|
| [VITS](https://arxiv.org/abs/2106.06103) | 800k steps on four V100s, 64 clips per GPU |
| [Matcha-TTS](https://arxiv.org/abs/2309.03199) | 500k updates on two RTX 3090s, batch size 32 |
| [HiFi-GAN](https://arxiv.org/abs/2010.05646) V1 | 2.5M steps |
| [Pine et al. 2022](https://aclanthology.org/2022.acl-long.507.pdf), FastSpeech 2 | 200k steps, batch size 16, one V100 16 GB. Over 1,500 GPU hours for the whole study |

A full VITS schedule does not fit in a Colab session, or in many of them. Plan on a smaller model, a
shorter schedule, and checkpoints that survive interruption.

## Colab

- Sessions last at most about 12 hours; 24 needs Pro+. Idle runtimes stop sooner, and Google does not
  publish when. No plan guarantees a particular GPU ([FAQ](https://research.google.com/colaboratory/faq.html)).
- Possible GPUs include T4 (16 GB), L4 (24 GB), A100 and H100. The T4 lacks native bf16, so the trainer
  uses fp16 with loss scaling there. **That path is untested.**
- We found no published burn rate per GPU. `colab usage` shows yours.
- Evaluate and checkpoint every 10 to 15 minutes, so a disconnect costs little.
- For more effective batch size, raise `accumulate` rather than `batch_size`.

## Likely bottlenecks

1. Data, by far. See the [data audit](../datasets/data-audit.md).
2. TTS GPU hours.
3. Reading many small files from Google Drive. Copy the dataset to the runtime's disk first.
