# System design

Solid boxes and "built" mean working, tested code. Dashed boxes are designs. Status:
[STATUS.md](../STATUS.md).

## Overview

```mermaid
flowchart TB
    subgraph built [Built]
        T[Text] --> N[Normalizer] --> G[Phonemizer] --> V[49-symbol vocabulary]
        A[Audio] --> Q[Quality checks]
        A --> M[Log-mel]
        G --> MF[Manifest and validator]
        Q --> MF
        MF --> ST[Statistics and coverage]
        V --> C[BiLSTM-CTC on synthetic data]
    end
    MF -.-> L[Speech data loader]
    M -.-> L
    L -.-> STT[STT: from scratch and transfer]
    L -.-> TTS[TTS: from scratch and transfer]
    STT -.-> E[Shared evaluation]
    TTS -.-> E
    E -.-> X[ONNX or MLX export] -.-> D[Browser demo]
    classDef plan stroke-dasharray: 5 5
    class L,STT,TTS,E,X,D plan
```

One phonemizer and one vocabulary serve every model. That makes phoneme error rates comparable, and a
fix to a rule reaches everything at once.

## Interfaces

| From | To | Contract |
|---|---|---|
| Normalizer | Phonemizer | Lowercase NFC text, or an error naming the bad character |
| Phonemizer | Everything | `Word` with syllables, stress, where the stress came from, and notes on uncertain rules |
| Tokenizer | Models | Ids 0 to 48. Id 0 is both padding and the CTC blank. Append only |
| Manifest | Training | One JSON object per line; paths relative to the manifest |
| `log_mel` | Models | `(batch, 80, samples // hop)` |
| Trainer | Evaluation | `run.json`, `metrics.jsonl`, `last.pt` |

Another language would need its own `phonology.toml`, lexicon and syllable rules. The manifest, audio,
training and metric code does not depend on the language. We will generalize the phonemizer when Dothraki
work starts and shows what really differs, not before.

## Data flow

```mermaid
flowchart LR
    R[48 kHz originals<br/>never modified] --> P[Derived copies<br/>16 kHz STT, 24 kHz TTS]
    R --> K[Checksums and consent]
    P --> F[manifest.jsonl]
    K --> F
    F --> W{hv dataset validate}
    W -->|errors| Z[Fix]
    W -->|clean| Y[Training]
    classDef plan stroke-dasharray: 5 5
    class R,P plan
```

Splits are fixed before recording, by sentence and by speaker. Choosing them afterwards invites leaks.

## Speech to text

Built and tested on synthetic data:

```mermaid
flowchart LR
    M["Log-mel<br/>100 frames/s"] --> C["2 convolutions<br/>stride 2"]
    C --> L["BiLSTM layers<br/>25 frames/s"]
    L --> O["Linear<br/>49 symbols"] --> S[CTC]
```

Planned next: the same loss with a Conformer encoder, and the transfer baseline (XLS-R-300m with a new
49-symbol output layer). Streaming waits until the offline systems work.

Targets are phonemes without stress or punctuation. Because High Valyrian spelling is regular,
converting phonemes back to text is mostly a reverse lookup.

## Text to speech

```mermaid
flowchart LR
    P[Phonemes and stress] -.-> E[Text encoder] -.-> A[Alignment and durations]
    A -.-> F[Flow-matching decoder] -.-> M[Log-mel] -.-> H[HiFi-GAN vocoder] -.-> W[24 kHz audio]
```

This is Matcha-TTS with a separate vocoder. VITS replaces everything after alignment with one
adversarially trained model. [Decision 0004](../decisions/0004-experiment-plan.md) covers the order. If
the vocoder is pretrained, the result is category D, not "from scratch".

`TTS_22K` matches the published HiFi-GAN settings, so a public vocoder can serve as a baseline. Moving to
24 kHz means training our own.

## Training categories

Every run states one: **A** we implemented the architecture; **B** an existing architecture from random
weights; **C** fine-tuning; **D** uses a pretrained component; **E** distillation. The current CTC model
is A.

## Evaluation

| Question | Measure | Guard against fooling ourselves |
|---|---|---|
| STT accuracy | Phoneme, character and word error rates, with and without diacritics | Unseen sentences, plus a separate unseen speaker |
| TTS intelligibility | People choose which of two similar words they heard (*geminate or single, long or short vowel*) | Listeners need training, not fluency |
| TTS naturalness | Listener ratings, with real recordings mixed in | Report the number of listeners and intervals |
| TTS pronunciation | Phoneme error rate from a recognizer | Never one trained on that TTS system's output |
| Speed | Real-time factor and time to first sound | Name the hardware |

Report three seeds where we can afford them, with bootstrap intervals over test sentences.

## Full-duplex research

**Parked:** the maintainer does not need it. Kept as a record. It would be isolated from everything above,
with its own dependencies. The gates, in order:

```mermaid
flowchart LR
    A{Codec keeps vowel<br/>length and q?} -->|yes| B{Speech head can make<br/>unseen sounds?}
    A -->|no| X[Stop and write it up]
    B -->|no| X
    B -->|yes| C[LoRA on conversations]
```

Details: [related work](../../research/literature/related-work.md#open-cuddle-4b).

## Deployment

Planned: PyTorch to ONNX, 8-bit quantization, ONNX Runtime in Rust and in the browser, and MLX if it
measures faster on Apple hardware. The size target is under 50 MB; that is a goal, not a result.

## Tradeoffs

| Choice | Gain | Cost |
|---|---|---|
| Rules, not a neural phonemizer | No training data, every decision explainable | Stress of imperatives and loanwords must be marked |
| Unknown characters are errors | No silent mispronunciation | Mixed-language text must be cleaned first |
| JSON lines, not a database | Diffable and readable anywhere | Slow beyond roughly a million rows, far more than we expect |
| Per-step seeds | A resumed run is bit-identical on CPU | A small cost per step |

## Ways this can fail

| Failure | Early sign | Response |
|---|---|---|
| No recordings | No signed releases by milestone 3 | Publish the text tools and the English data curve |
| Speakers pronounce differently | High error between speakers on the same words | Pronunciation guide and reference clips first |
| Unmarked imperatives teach wrong stress | `stress_source` is "rule" on a command | Review every imperative before recording |
| CTC stays stuck on blanks | Loss flat, error at 100% | Longer warm-up; check there are enough frames per symbol |
| Good scores, bad system | Unseen-speaker error far above seen-speaker error | Lead with the unseen-speaker number |
