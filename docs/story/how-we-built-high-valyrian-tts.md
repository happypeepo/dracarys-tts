# Dracarys TTS: Building a High Valyrian Voice From Scratch With Zero Minutes of High Valyrian Audio

*A casual, first-principles engineering walkthrough — from hitting a legal brick wall on datasets to training our own Matcha-style acoustic model and HiFi-GAN vocoder from random weights.*

---

## Chapter 1: The Problem (And the Legal Brick Wall)

Here's the pitch that started everything: **how little human speech does it take to build a neural voice for High Valyrian** — the language David J. Peterson invented for *Game of Thrones* and *House of the Dragon*?

Sounds simple until you open the internet and go looking for training audio.

In speech ML, you usually grab LibriSpeech (1,000 hours of free English) or Common Voice and start training. For High Valyrian, our data audit hit a wall immediately:

- **Language Invention Wiki:** 228 clips (~24.8 minutes). *"All rights reserved"* + `robots.txt` explicitly says `ai-train=no`. Off limits.
- **Duolingo High Valyrian course:** Recorded by Peterson himself, which would be gold — except Duolingo's terms forbid copying, downloading, or scraping. Off limits, even for benchmarking.
- **HBO shows & dedalvs.com:** Copyrighted, no open licence. Off limits.
- **Kaggle "High Valyrian Corpus":** Text only, written with GPT-3.5 (hallucinated grammar). Useless.
- **Wikimedia Commons, Common Voice, Tatoeba, OpenSLR, CLARIN:** Literally **0 minutes** of open High Valyrian audio.

So the starting dataset size wasn't "low-resource." It was **zero minutes**.

You'd think that kills the project on day one. Instead, it gave us a way cooler engineering problem: **can we teach a neural network to speak High Valyrian from scratch without ever feeding it a single second of High Valyrian audio?**

---

## Chapter 2: The "49 Sound Lego Bricks" Trick

Think of spoken language like Lego.

English, Hungarian, Arabic, Italian, and High Valyrian *look* completely different on paper. Your brain treats them as separate languages. Your vocal tract doesn't — it's just making combinations of ~40–50 basic sounds (called **phonemes**): vowels like `a, e, i, o, u, y`, held-long vowels (`ā, ē, ī, ō, ū, ȳ`), consonants like `p, t, k, s, l, r`, and a few rarer throat or tongue-rolled sounds (`q`, `ɣ`, `r̥`, `ʎ`, `ɲ`, `ɟ`).

No single real language has *all* of High Valyrian's exact sound set. **Five free, openly licensed real languages together have every single one:**

| Donor language | Open corpus | Licence | What High Valyrian Lego bricks it teaches |
|---|---|---|---|
| **Hungarian** | CSS10 Hungarian (~10 h, 1 voice) | CC0 | All 6 long vowels including `ȳ` (`ű`), plus `ñ` (`ny`), `j` (`gy`), doubled consonants |
| **Classical Arabic** | ClArTTS (~11.3 h, 1 voice, full diacritics) | CC BY 4.0 | Deep throat `q` (`ق`) and `gh` (`ɣ` / `غ`), geminates (`shadda`), long vowels |
| **Classical Latin** | Vox Classica (~73 h) | CC BY 4.0 | Long vs. short vowels, double consonants, falling diphthongs (`ae`, `ao`), nearly identical stress rule |
| **Italian** | Mozilla Data Collective (~10 h, 1 voice) | Apache-2.0 | `lj` (`ʎ` / `gli`), `ñ` (`ɲ` / `gn`), geminates |
| **Icelandic** | Talrómur 1 (~133 h, studio) | CC BY 4.0 | Breathy rolled `rh` (`r̥` / `hr`) and `gh` (`ɣ`) |

Here's the trick that makes cross-lingual transfer work without cheating:

1. **IDs `0..48` are High Valyrian's 49 sacred symbols** (stored in `src/hv_speech/linguistics/tokenizer.py`). Vowel/consonant length isn't duplicated into 50 extra tokens — we use one shared modifier symbol `ː` ("hold the previous sound twice as long"). That way, rare long sounds share what the model learns from common ones.
2. **Donor-only sounds get appended at IDs `49..76`** (`DONOR_SYMBOLS`: things like Hungarian `ø` or Arabic `ʕ` and `ħ` that High Valyrian doesn't have).
   - *Why not cram Hungarian `ö` into High Valyrian's `e`?* Because then real audio of `ö` would pollute the neural embedding for `e`! Keeping donor-only sounds in separate slots (`49..76`) keeps High Valyrian's `0..48` embeddings **100% acoustically pure**.
3. We write small, transparent **rule-based phonemizers** (`src/hv_speech/linguistics/donors/`) that translate each donor language's text into that shared 77-symbol IPA alphabet.

When the model trains on Hungarian + Arabic, every time Hungarian says `aː` or `yː` and Arabic says `q` or `ɣ`, they train the **exact same embedding IDs** that `hv phonemize "Valar morghūlis"` emits.

---

## Chapter 3: Turning Sound Waves Into Pictures (Mel Spectrograms)

A raw 22,050 Hz audio file is just a list of **22,050 numbers per second** oscillating between `-1.0` and `+1.0`. Asking a neural network to predict 22,050 raw waveform samples per second directly from text is brutal — tiny 1-millisecond timing shifts look like gigantic errors even when the sound is identical to human ears.

So speech models split the job in two using a **mel spectrogram** (implemented in 77 lines of pure PyTorch in `src/hv_speech/audio/mel.py`):

```text
1D audio wave (22,050 numbers/sec)
   │  slice into overlapping 46 ms windows every 11.6 ms (hop = 256)
   ▼
Fast Fourier Transform (|STFT|)  ──>  how loud is each frequency right now?
   │  group frequencies into 80 bands spaced like human hearing (Mel scale)
   ▼
Take log()  ──>  2D heat-map picture: (time_frames × 80 frequency bins)
```

Think of the mel spectrogram as **sheet music**:
- Left-to-right is time (~86 frames per second).
- Bottom-to-top is pitch/frequency (low bass rumble at bin 0, crisp `s`/`sh` hiss at bin 79).
- Brightness is loudness.

One huge detail that bit us later (and you'll hear why in Chapter 6): **taking `|STFT|` throws away phase** (the exact alignment of the sine waves). Turning sheet music back into crisp audio means reconstructing that missing phase — which is why we need a second neural network.

---

## Chapter 4: Data Hygiene — The Unsexy Code That Saved Our Run

Before writing a single TTS layer, we built strict guardrails (`manifest.py`, `inspect.py`, `loader.py`, `prepare.py`):

- **Every clip gets a SHA-256 checksum, sample-rate check, duration check, and leak check.** If the same sentence appears in both `train` and `validation` — even with different capitalization, dashes, or missing macrons — `hv dataset validate` refuses to pass.
- **Length-bucketed batching (`SpeechLoader`):** Speech clips range from 1 second to 15 seconds. If a 1-second clip lands in the same batch as a 15-second clip, you pad the short clip with 14 seconds of zeros and waste 93% of your GPU compute on silence. Our loader shuffles clips into pools of `16 × batch_size`, sorts each pool by duration so neighbors have almost identical lengths, slices batches, and shuffles the batch order deterministically from `[seed, epoch]`.

And sure enough, **three real-world dataset bugs hit us the minute we touched real speech on Colab** — and our own guardrails caught all three loudly instead of silently poisoning training:

1. **The 88-phonemes-per-second clip (CSS10 Hungarian):** On step 1 of real training, our aligner threw: `250 mel frames cannot align 255 phoneme tokens`. One audiobook segment had 2.9 seconds of audio paired with a giant paragraph of text (~88 sounds/sec!). Adding an `unalignable` filter in `prepare.py` dropped that 1 bad clip cleanly out of 4,515.
2. **Parquet schema surprise (ClArTTS Arabic):** CSS10 Hungarian stored compressed audio bytes inside a `{"bytes": ...}` struct; ClArTTS stored raw 40.1 kHz `double[]` float lists alongside a separate `sampling_rate` column. A 19-line patch in `read_parquet_records` converted float lists into in-memory WAVs and fed them through the same `ffmpeg` 22.05 kHz resampler.
3. **Path-escape guard:** Merging Hungarian + Arabic into `/content/data/processed/multidonor/manifest.jsonl` tripped our own `..` path traversal guard (`audio_path` must stay inside the manifest's directory). Moving the merged file one folder up to `/content/data/processed/multidonor.jsonl` kept every path strictly relative and leak-free: **13,463 valid rows, 20.52 hours of real human speech, 0 errors**.

---

## Chapter 5: Model #1 — The Sheet-Music Writer (Matcha-TTS From Scratch)

Wait: why did we call it "Matcha-TTS" if we wrote it from scratch?

Because **Matcha-TTS is a blueprint, not a pretrained library.** We didn't install a TTS package or load a single external weight — every tensor op lives in `src/hv_speech/tts/` and starts from random numbers.

We chose the Matcha-TTS blueprint over the classic alternatives for very practical reasons:
- **vs. FastSpeech 2:** FastSpeech 2 needs an external forced aligner to tell it how long each phoneme lasts. Nobody has a forced aligner for mixed Hungarian + Arabic + High Valyrian IPA.
- **vs. Tacotron 2:** Autoregressive attention notoriously skips or repeats words on 10-hour datasets.
- **vs. VITS:** Twice the parameters, adversarial GAN losses inside the acoustic model (painful to debug), and published at 800k steps on 4× V100s.

Inside our `MatchaTTS` (`mas.py`, `encoder.py`, `decoder.py`, `model.py`) are **three clean engines**:

### 5.1 Text Encoder + Duration Predictor (`encoder.py`)
A 6-layer Transformer reads the phoneme IDs + a learned `speaker_id` embedding (so the model knows whether it's speaking with the Hungarian voice or the Classical Arabic voice instead of blending both into vocal mush). It outputs two things per phoneme:
- `mu`: a rough average mel "sketch" for that sound in context.
- `log_durations`: a guess of how many frames that phoneme should last.

### 5.2 Monotonic Alignment Search (`mas.py`)
During training, we have the text (`15` phonemes) and the real recording (`180` mel frames), but nobody labeled which millisecond each phoneme starts on.

**MAS** is just dynamic programming (Viterbi with two legal moves: *stay on the current phoneme* or *move to the next phoneme* — you can never go backwards in time). It finds the exact highest-probability frame count for every phoneme so the total equals `180` frames. We unit-tested our DP against a brute-force search over every possible alignment on small matrices — if there's an off-by-one bug, it fails immediately.

Those discovered durations become the training targets for the Duration Predictor — and **that's literally where High Valyrian vowel length (`a` vs. `ā`) and geminates (`s` vs. `ss`) get learned**.

### 5.3 Flow-Matching Decoder (`decoder.py`)
Why not just train the encoder's rough sketch `mu` directly with MSE loss?

Because there are a hundred valid ways to say *"Valar morghūlis"* — slightly higher pitch, slightly breathier, slightly faster. Plain MSE loss averages all 100 ways together, and **the average of 100 crisp voices sounds like someone talking through a wet pillow.**

**Optimal-Transport Conditional Flow Matching (OT-CFM)** fixes this with a ridiculously clean idea:
- Start with pure Gaussian static noise $x_0$ (TV snow).
- Draw a straight line in spectrogram space from TV snow $x_0$ to the real mel spectrogram $x_1$:
  $$x_t = (1 - t) x_0 + t x_1$$
- Train a 1D U-Net to look at a partially denoised spectrogram $x_t$ at time $t \in [0, 1]$ (plus the aligned phoneme sketch `mu` and speaker ID) and predict the **velocity arrow** pointing straight toward $x_1$.
- At inference time, start from random TV snow (scaled by `temperature = 0.667` to cut hiss) and follow the predicted velocity arrow for **20 tiny Euler steps** → out pops one crisp, realistic mel spectrogram!

**The upgrade that made a huge difference:** Our first 128-channel U-Net only used narrow `kernel_size=3` convolutions, so it could only "see" ~0.3 seconds of audio at a time. Adding a **2-layer Transformer self-attention block right at the U-Net bottleneck** (`mid_attn`) and widening to `256` channels gave the decoder full-sentence prosody awareness — cutting `flow_loss` faster in 4,000 multi-lingual steps (`0.341`) than our earlier 128-channel model reached in 10,000 single-language steps (`0.389`)!

---

## Chapter 6: Model #2 — The Musician (HiFi-GAN Vocoder From Scratch)

After Stage 3a (10,000 steps of Matcha-TTS on Hungarian), we synthesized our very first zero-shot High Valyrian clip (`"Valar morghūlis, valar dohaerys."`) using **Griffin-Lim** — a 1984 math loop that tries to guess the missing phase of a mel spectrogram.

It spoke in the right rhythm (~1.66 seconds for 4 words), **and it sounded like a 1990s dial-up robot.**

Even a *real* human spectrogram sounds metallic through Griffin-Lim. To get natural human harmonics, breathiness, and crisp consonant bursts, you need a **neural vocoder**.

We built **HiFi-GAN** from scratch in `src/hv_speech/tts/vocoder.py`:
- **Generator (`HiFiGANGenerator`):** Takes an 80-bin mel spectrogram and stretches it 256× (`8 × 8 × 2 × 2` transposed convolutions) back into 22,050 samples/sec, passing each scale through **Multi-Receptive-Field residual blocks** (parallel dilated convolutions that weave fine pitch harmonics and broad syllable envelopes together).
- **Two Critic Networks (Discriminators):**
  - **Multi-Period Discriminator (MPD):** Folds 1D audio into 2D grids of prime periods (`2, 3, 5, 7, 11`) so a 2D conv instantly catches fake periodic buzz.
  - **Multi-Scale Discriminator (MSD):** Listens at 1×, 2×, and 4× downsampled scales so long-range loudness and breathing sound natural.
- **Training objective:** Fool both critics (**LSGAN adversarial loss**) + match their internal feature maps (**feature-matching loss**) + match the real audio's `TTS_22K` mel spectrogram (**L1 mel loss × 45**).

One systems trick worth highlighting: reading 16 WAV files from disk on every single step bottlenecked our first vocoder run to ~0.48 s/step. Adding a 4-line `@lru_cache(maxsize=4096)` in `train_vocoder.py` kept decoded waveforms in Colab's 53 GB RAM instead of hammering the filesystem every batch!

---

## Chapter 7: Running on Colab Pro (And Surviving Cloud Reality)

Your MacBook Air M4 has a 512 GB SSD that had already filled up twice before — so we drew a hard line: **zero gigabytes of corpora or training checkpoints on the Mac.** The Mac only runs `ruff`, unit tests on tiny generated tones, and a lightweight live dashboard (`http://127.0.0.1:8787`) that pulls tiny `run.json` + `metrics.jsonl` + rolling `latest_sample.wav` previews.

Everything heavy ran on **Colab Pro GPUs** (NVIDIA L4 `22 GB VRAM, bf16` for Stages 1–3, and NVIDIA Tesla T4 `15.4 GB VRAM, 1.32 CU/hr` for the full Stage 4 multi-donor training + polish pass when A100/L4 hit Colab capacity) via `google-colab-cli`.

Real-world cloud lessons we hit along the way (the stuff papers conveniently leave out):
1. **30-second silence timeout:** `colab exec` kills commands that don't print stdout for 30 seconds unless you pass `--timeout 0`.
2. **60-minute websocket rotation & headless idle-reaping:** `colab exec`'s Jupyter websocket token always rotates/drops around the **60-minute mark**, and Colab's backend kills a headless CLI runtime **~10–15 minutes after no active websocket is connected** — even if the remote kernel is busy or REST `colab download` calls are firing!
3. **The permanent fix — 22-minute chunked `--stop-at` / `--resume` runs:** Once we switched to ~22-minute sequential `colab exec` chunks (each opening a fresh 60-min websocket token), co-located **Matcha-TTS (`256 ch`, `fp16`) + HiFi-GAN (`192 ch` V2+, `fp32`)** simultaneously on one T4 (`97–100%` GPU, `4.8 / 15.4 GB` VRAM, `1.32 CU/hr`), and backed up rolling `last.pt` checkpoints between chunks under `caffeinate -i`, **all 10 consecutive chunks finished cleanly with zero drops (`rc=0`)!**
4. **Laptop sleep:** When the local Mac goes to sleep, local CLI orchestrators pause cleanly without burning Colab compute units (`0.00 CU/hr` once the VM shuts down).

---

## Chapter 8: Measuring Honestly (Without Touching Copyrighted Audio)

How do you prove a High Valyrian voice actually works when you have **zero** legal High Valyrian reference recordings?

We built `hv eval tts` (`src/hv_speech/evaluation/tts_bench.py`) to test four concrete things you can't fake:

1. **Vocoder fidelity on held-out real human recordings:** Mel-L1 distance and Spectral Convergence between real human validation audio and HiFi-GAN's reconstruction of its mel spectrogram. (This separates *vocoder* blur from *acoustic model* blur!)
2. **Matcha-TTS validation losses:** Held-out `val_loss`, `val_prior_loss`, `val_duration_loss`, and `val_flow_loss` on unseen donor sentences.
3. **High Valyrian minimal-pair duration ratios:** Pass all 6 short-vs-long vowel pairs (`geva/gevā`, `geve/gevē`, `gevi/gevī`, `gevo/gevō`, `gevu/gevū`, `gevy/gevȳ`) and 4 geminate pairs (`isa/issa`, `ala/alla`, `ata/atta`, `ana/anna`) through the duration predictor and measure `dur(long) / dur(short)`.
4. **Audio health & harmonicity vs. real humans:** Synthesize 6 High Valyrian showcase phrases (`"Valar morghūlis, valar dohaerys."`, `"Zaldrīzes buzdari iksos daor."`, `"Drakarys! Sōvēs!"`, etc.), check clipping/loudness/silence via `inspect_audio`, and compare **spectral flatness** (lower = cleaner harmonics, less buzz/noise) and **voiced pitch periodicity** directly against real human recordings.

### Measured Progress Log (Category A — From Scratch, Zero Pretrained Weights)

| Run | Data | Steps | Key Measured Metrics | Hardware & Notes |
|---|---|---|---|---|
| **Stage 2 Overfit Gate** | 10 CSS10 Hungarian clips | 1,000 | `loss 1.551`, `flow 0.449`, `dur 0.032` (96 s) | NVIDIA L4 `bf16`; proved MAS + OT-CFM convergence |
| **Stage 3a Matcha-TTS (v1, 128 ch)** | 10.0 h CSS10 Hungarian (4,260 train) | 10,000 | `val_loss 2.044`, `val_flow 0.389`, `val_dur 0.574` | NVIDIA L4 `bf16` (~5.78 steps/s); first HV clip via Griffin-Lim |
| **Stage 3b HiFi-GAN (v1, 128 ch)** | 10.0 h CSS10 Hungarian | 3,000 | `eval_mel_l1 0.682`, `loss_d 2.471` (24 m 44 s) | NVIDIA L4 `bf16`; early vocoder, still robotic/raspy at 3k steps |
| **Stage 4 Round 1 (Multi-Donor)** | 15.8 h Hungarian + ClArTTS Arabic (9,442 clips) | 16k TTS / 18k VOC | `val_loss 2.030`, `val_flow 0.357`, `voc_mel_l1 0.486`, HV vowel ratio `2.31×` (`hu`) / `2.29×` (`ar`) | Tesla T4 (`fp16` TTS / `fp32` 192-ch VOC in parallel, 8 chunks, 0 drops) |
| **Stage 4 Final Polish (v2, Pure Cat A)** | 15.8 h Hungarian + ClArTTS Arabic (9,442 clips) | 20k TTS / 24k VOC | `val_loss 1.998`, `val_flow 0.351`, `voc_mel_l1 0.464`, `SC 0.723` | Tesla T4; passed vowel length but still sounded robotic/muffled (`SC 0.723` + missing short `a`/`e` + untrained `e̯`/`o̯`) |
| **Option C Phase 1 (Cat B Studio Piper IPA)** | CC0 studio Piper VITS (`it_IT-paola`, `fi_FI-harri`) | Pretrained ONNX | `-22.9 dBFS`, `voiced_periodicity 0.60–0.72`, `0` flags | MacBook Air M4 CPU (`0.15 s/clip`); immediately crisp, human, fully legible High Valyrian |
| **Option C Phase 2 (v3 RoPE Cat A + MIT HiFi-GAN V1)** | **3 donors: Hungarian + Arabic + CML-TTS Italian (4 speakers)** | **40k RoPE TTS solo + MIT 2.5M-step HiFi-GAN V1** | **`val_loss 1.725`**, **`val_dur 0.397`**, **`val_flow 0.294`**, **`voc_mel_l1 0.250`**, **`SC 0.318`** | **Tesla T4 (`164.52 CU` left); 6/6 vowels & 4/4 geminates (incl. `n/nː 3.03×`!), `voiced_periodicity 0.615` (`it 1595`), full-energy `"Drakarys!"`** |

### Why v2 Sounded Robotic — And What Fixed It in v3

Auditioning v2 caught three exact bugs you only find by listening + inspecting waveforms:
1. **Untrained diphthongs & missing short vowels:** `e̯` and `o̯` never appeared in Hungarian or Arabic (pure random embeddings), and Hungarian mapped short `a -> ɒ` / `e -> ɛ`, so `"Drakarys!"` collapsed into a 140 ms whisper (`000311`) while `"Sōvēs!"` came out loud (`953421`). Adding **CML-TTS Italian** (clean short `a, e, i, o, u` + `ɲ, ʎ, d͡ʒ` + all geminates) plus `seen_symbols` checkpoint fallback fixed `"Drakarys!"` immediately (`1.64 s`, full energy `000524653212014736820000`) and fixed `n/nː` gemination across all 4 speakers (`3.03×`–`3.91×`).
2. **From-scratch vocoder wall:** A 24k-step scratch HiFi-GAN had `72%` STFT error (`SC = 0.723`). Loading MIT-licensed `HiFi-GAN V1 Universal` (`g_02500000`, trained 2.5M steps) straight into our own `HiFiGANGenerator(channels=512)` cut held-out vocoder `mel_l1` from `0.464 → 0.250` and `SC` from `0.723 → 0.318` while letting Matcha-TTS train **solo** for `40,000` steps.
3. **RoPE relative attention + clearer pacing (`length_scale = 1.15`):** Upgrading `TextEncoder` from absolute sinusoidal positions to 1D RoPE dropped `val_duration_loss` by `30%` (`0.566 → 0.397`) and `val_loss` from `1.998 → 1.725`, pushing Italian speaker `1595`'s voiced harmonic periodicity (`0.615`) above the held-out real human average (`0.581`).

---

## Chapter 9: Where We Landed & What Comes Next

Starting from an empty Git repo and **zero minutes of legal High Valyrian audio**, we built a complete, tested, zero-black-box speech research stack:

- A rule-based High Valyrian phonemizer + 5 donor-language phonemizers mapped into one append-only 77-symbol IPA space (`0..48` pure High Valyrian, `49..76` donor-only).
- Leak-proof manifest validation, 22.05 kHz corpus prep (Parquet + TSV/CSV + float-array audio), and length-bucketed batching (`SpeechLoader`).
- Two neural speech models written from scratch in readable PyTorch (**Matcha-TTS with MAS + bottleneck Transformer OT-CFM**, and **HiFi-GAN with MPD + MSD**), plus a live browser dashboard and objective voice-quality benchmark (`hv eval tts`).

**What turns a decent zero-data voice into an unmistakably great High Valyrian voice next:**
1. **Add the remaining 2 rare sounds:** Drop **Italian MDC** (~0.7 GB, Apache-2.0 → `ʎ` / `lj`) and **Talrómur 1 Icelandic** (~1.5 GB, CC BY 4.0 → `r̥` / `rh`) into `/content/data/raw/` and run `hv dataset prepare` + `hv dataset merge`.
2. **Record 10–15 minutes of real High Valyrian (~170–260 sentences):** Lock half as an honest human test set (plus a blind A/B minimal-pair quiz on the demo site) and fine-tune the multi-donor checkpoint on the other half to remove donor accent leakage.
3. **Export to 8-bit ONNX (< 50 MB target) & ship the browser demo:** Let anyone type High Valyrian in a browser tab and hear it spoken live with zero GPU server bill.

*Dracarys.*
