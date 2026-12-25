# Project status

Read this first in a new session, and update it last. Last updated 2026-12-25.

## Works, with tests

- Normalizer, phonemizer and tokenizer (49-symbol High Valyrian `SYMBOLS`, plus append-only 77-symbol `SHARED_SYMBOLS` preserving IDs 0..48 for multi-donor TTS)
- Rule-based donor phonemizers (`src/hv_speech/linguistics/donors/`): Hungarian, Italian, vocalized Classical Arabic, Icelandic, and Classical Latin mapped into `SHARED_SYMBOLS`
- Manifest schema (High Valyrian, English, and all 5 donor languages), validator, statistics, preparation (`prepare.py`), Hugging Face Parquet shard fetcher (`fetch.py`), and multi-donor merger
- Audio metadata and quality checks; log-mel for STT (`ASR_16K`) and TTS (`TTS_22K`) settings
- Real-speech data loader (`src/hv_speech/data/loader.py`): manifest reading, log-mel extraction, length-bucketed batching, padding and deterministic seeding
- From-scratch Matcha-style acoustic model (`src/hv_speech/tts/`: MAS, Transformer encoder, duration predictor, OT-CFM 1D U-Net decoder with 2-layer Transformer bottleneck `mid_attn`, resumable trainer) and from-scratch HiFi-GAN vocoder + Griffin-Lim fallback + `hv synth` + objective voice-quality benchmark (`hv eval tts`) — **trained & verified end-to-end on real multi-donor speech on Colab Pro GPUs**
- BiLSTM-CTC model and resumable trainer, **on synthetic patterns only**
- Error rates, with and without diacritics
- `hv` command (`dataset fetch/prepare/merge/validate/stats`, `train asr/tts/vocoder`, `synth`, `eval tts`) supporting both HF Parquet (including float-array audio like ClArTTS 40.1 kHz) and TSV/CSV/pipe donor corpora, plus full Stages 1–4 Colab notebook (`notebooks/colab/train_tts.ipynb`), true 10-clip overfit gate (`configs/tts/overfit.toml`), and rolling `latest_sample.wav` previews during TTS/vocoder training
- Live progress webpage (`dashboard/index.html`, `scripts/dashboard.py`) running on `http://127.0.0.1:8787`
- Complete overnight experiment report (`docs/reports/2026-12-25-overnight-tts-report.md`) and 9-chapter ELI13 engineering guide (`docs/story/how-we-built-high-valyrian-tts.md`)
- Git remote `origin` (`https://github.com/happypeepo/dracarys-tts.git`, branch `main`) synced

## Measured Colab Pro TTS Results (Category A — From Scratch, Zero High Valyrian Audio)

- **Stage 1–2 Gate (NVIDIA L4, `bf16`):** 4,512 valid CSS10 Hungarian clips (`10.00 h`, `0` errors); 10-clip overfit converged in `96 s` (`loss 2.033 → 1.551`, `dur 0.032`, `flow 0.449`).
- **Stage 3 Baseline (NVIDIA L4, `bf16`):** Single-donor Hungarian Matcha-TTS 128 ch (`10k` steps, `val_loss 2.044`, `val_flow 0.389`) + early HiFi-GAN 128 ch (`3k` steps, `eval_mel_l1 0.682`, robotic).
- **Stage 4 v2 Pure Category A Baseline (Tesla T4, `20k` TTS + `24k` scratch 192-ch HiFi-GAN, `15.8 h` HU + AR):** `val_loss 1.9982`, `val_flow 0.3510`, `vocoder_val.mel_l1 0.4639` (`SC 0.7232`). Auditioning revealed robotic/muffled legibility caused by (a) untrained diphthongs `e̯`/`o̯` & missing short `a`/`e` in Hungarian, (b) under-trained 24k-step scratch vocoder, and (c) absolute positional encoding.
- **Option C Phase 1 — Category B Studio Piper IPA (`hv synth --piper`, MacBook Air M4 CPU):** Direct High Valyrian IPA driving CC0 studio VITS ONNX voices (`it_IT-paola-medium`, `fi_FI-harri-medium`); `-22.9 to -27.1 dBFS`, `voiced_periodicity 0.60–0.72`, `0` flags (`runs/eval_piper_{it,fi}/`).
- **Option C Phase 2 — Upgraded From-Scratch Matcha-TTS v3 (Category A, RoPE + `seen_symbols` + 3 donors `HU + AR + CML-TTS Italian`, `40k` steps solo on Tesla T4) + MIT `HiFi-GAN V1 Universal` (`g_02500000`, Category B vocoder):**
  - **Matcha-TTS v3 (`40,000` steps):** **`val_loss 1.7247`**, **`val_prior 1.0340`**, **`val_duration 0.3972`**, **`val_flow 0.2936`**.
  - **MIT HiFi-GAN V1 Universal (loaded into our `HiFiGANGenerator(channels=512)`):** held-out `vocoder_val.mel_l1 0.2503` (`SC 0.3179`, down from `0.464 / 0.723`), HV roundtrip `mel_l1 0.206–0.244`.
  - **Zero-data HV phonology & naturalness (`hv eval tts`, all 4 speakers, 24 WAVs, `0` flags):** Italian speaker `1595` passed **6/6 vowel length pairs** (`1.52×` mean), **4/4 geminates** (`3.08×` mean, `n/nː = 3.03×`), and `voiced_periodicity = 0.615` (above held-out real human `0.581`); Hungarian `css10-hungarian_spk0` hit `2.73×` vowels and fixed `n/nː` to `3.91×`. Saved in gitignored `runs/eval_v3_*/`.
  - **Colab Pro VMs shut down:** `0` active sessions (`164.52 CU` remaining, `0.00 CU/hr`).

## Not done

- Two rare High Valyrian phonemes (`ʎ` from Italian MDC, `r̥` from Talrómur 1 Icelandic) were not included in the automated 2-donor Colab run (`css10-hungarian` + `clartts`), and `vox-classica-latin` uses `part_0..2/` + `metadata.csv` rather than `data/*.parquet`.
- Vocoder still has mild high-frequency softness/hiss (`vocoder_val.mel_l1 0.464`) relative to a 100k-step studio vocoder trained on A100/L4.
- ASR trainer is not yet wired to `SpeechLoader` for real English/High Valyrian speech.
- Near-duplicate audio detection and beam search.
- Phonemizer output and synthesized High Valyrian audio have not yet been evaluated against human High Valyrian recordings (0 minutes of legal HV audio exist).

## Decisions waiting on the maintainer

1. Which open [licence](decisions/0003-licensing.md) goes on our own code, data and weights, before publishing
2. The smaller STT [experiment plan](decisions/0004-experiment-plan.md)
3. Whether to contact David J. Peterson, and what to ask ([audit](datasets/data-audit.md#how-to-get-data))

## Next step: Improving Voice Naturalness & Closing Remaining Phoneme Gaps

1. **Add Italian MDC (`ʎ`, `nn`) & Talrómur 1 Icelandic (`r̥`)** to `/content/data/raw/` and run `hv dataset prepare` + `hv dataset merge` to cover the last two native High Valyrian sounds and fix `n/nː` gemination.
2. **Train a longer HiFi-GAN pass (`60k–100k` steps on L4/A100 `bf16`)** to push `vocoder_val.mel_l1` below `0.38` and reduce high-frequency hiss.
3. **Optional human HV fine-tune & listening test:** Record ~10–15 min of real High Valyrian (half locked as an honest test set, half for low-LR fine-tuning), or wire `SpeechLoader` into `hv train asr` for Mini LibriSpeech STT.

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
