# Project status

Read this first in a new session, and update it last. Last updated 2026-12-25.

## Works, with tests

- Normalizer, phonemizer and tokenizer (49-symbol High Valyrian `SYMBOLS`, plus append-only 77-symbol `SHARED_SYMBOLS` preserving IDs 0..48 for multi-donor TTS)
- Rule-based donor phonemizers (`src/hv_speech/linguistics/donors/`): Hungarian, Italian, vocalized Classical Arabic, Icelandic, and Classical Latin mapped into `SHARED_SYMBOLS`
- Manifest schema (High Valyrian, English, and all 5 donor languages), validator, statistics, preparation (`prepare.py`), Hugging Face Parquet shard fetcher (`fetch.py`), and multi-donor merger
- Audio metadata and quality checks; log-mel for STT (`ASR_16K`) and TTS (`TTS_22K`) settings
- Real-speech data loader (`src/hv_speech/data/loader.py`): manifest reading, log-mel extraction, length-bucketed batching, padding and deterministic seeding
- From-scratch Matcha-style acoustic model (`src/hv_speech/tts/`: MAS, Transformer encoder, duration predictor, OT-CFM 1D U-Net decoder, resumable trainer) and from-scratch HiFi-GAN vocoder + Griffin-Lim fallback + `hv synth` — **tested on generated WAVs only; not yet trained on real speech**
- BiLSTM-CTC model and resumable trainer, **on synthetic patterns only**
- Error rates, with and without diacritics
- `hv` command (`dataset fetch/prepare/merge/validate/stats`, `train asr/tts/vocoder`, `synth`) supporting both HF Parquet and TSV/CSV/pipe donor corpora, plus full Stages 1–4 Colab notebook (`notebooks/colab/train_tts.ipynb`), true 10-clip overfit gate (`configs/tts/overfit.toml`), and rolling `latest_sample.wav` previews during TTS/vocoder training
- Live progress webpage (`dashboard/index.html`, `scripts/dashboard.py`) for local pipeline and Colab Drive runs
- Git remote `origin` configured (`https://github.com/happypeepo/dracarys-tts.git`; no commits or push yet)

## Not done

- **No real speech has been trained on, synthesized from a trained voice, or recognized yet.** All TTS/vocoder/data code is unit-tested on generated WAVs on CPU; no donor corpus has been downloaded yet.
- Colab Pro GPU runs (`notebooks/colab/train_tts.ipynb`), CUDA paths (bf16 vs T4 fp16 scaling), and `pyarrow` Parquet reads on real shards are untested.
- Initial Git commit/push and CI on GitHub have not run yet (awaiting licence decision and maintainer approval).
- ASR trainer is not yet wired to `SpeechLoader` for real English/High Valyrian speech.
- Near-duplicate audio detection and beam search.
- Phonemizer output has not been compared with human recordings.

## Decisions waiting on the maintainer

1. Which open [licence](decisions/0003-licensing.md) goes on our own code, data and weights, before publishing
2. The smaller STT [experiment plan](decisions/0004-experiment-plan.md)
3. Whether to contact David J. Peterson, and what to ask ([audit](datasets/data-audit.md#how-to-get-data))

## Next step: Colab Pro GPU execution (Stages 1–4)

All Stages 1–4 code is built and verified locally with zero dataset downloads on the Mac. Next steps on Colab Pro GPU (pending maintainer approval to commit/push or upload `hv-speech.tgz` and download corpora on Colab):

1. **Stage 1–2 Gate (Colab Pro GPU):** Fetch and prepare `css10-hungarian` (~2.47 GB, CC0) onto `/content/data/` and run the 10-clip overfit check (`configs/tts/overfit.toml`).
2. **Stage 3 (Colab Pro GPU):** Train Matcha-TTS (`configs/tts/hungarian.toml`) and HiFi-GAN (`configs/tts/vocoder_22k.toml`) from random weights; stream checkpoints and sample WAVs to Drive.
3. **Stage 4 (Colab Pro GPU):** Fetch and merge the remaining donors (Italian ~0.7 GB, Classical Arabic ~6.4 GB, Icelandic ~1.2–2.7 GB/voice, Latin subset) and train the multi-speaker `SHARED_SYMBOLS` voice (`configs/tts/multidonor.toml`) → synthesize full High Valyrian via `hv synth`.

## Settled facts, so nobody repeats the research

- Zero minutes of openly licensed High Valyrian speech exist. The wiki's 24.8 minutes are off limits.
- No public neural High Valyrian speech model was found. Closed ones existed in 2019 and 2022.
- The project is personal, non-commercial research (maintainer, 2026-12-25). Any open licence is acceptable, any
  from-scratch TTS design will do, and the full-duplex study is parked.
- Five open corpora (Latin, Hungarian, Classical Arabic, Italian, Icelandic) together contain every native High
  Valyrian sound ([donors](datasets/data-audit.md#donor-languages-for-a-tts-built-from-scratch)). None is downloaded.
- MMS, MMS-TTS and F5-TTS weights are non-commercial, which is fine for comparisons. XLS-R-300m is Apache-2.0.
- Open Cuddle-4B has 5.27B parameters, is Apache-2.0, and cannot speak a given text.
- For the BiLSTM, the M4's CPU is about four times faster than its GPU.
