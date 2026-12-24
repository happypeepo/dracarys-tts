# High Valyrian Speech

Open research into speech technology for High Valyrian, the constructed language David J. Peterson
created for *Game of Thrones* and *House of the Dragon*.

> **How little human-recorded speech does it take to build speech recognition and synthesis for a language
> with almost none?**

A constructed language makes a sharp test case: so little High Valyrian audio exists that pretrained
models are unlikely to have learned it. This is an unofficial project, not affiliated with HBO or the
language's creator.

## Status

Early. The text and data tools work. **No model here has been trained on speech yet.**

| Part | State |
|---|---|
| Text normalizer, phonemizer, tokenizer | Working. Matches the creator's stress on 19 of 19 ordinary test words |
| Dataset validator, statistics, audio checks | Working |
| CTC recognizer and resumable trainer | Working on synthetic patterns only |
| High Valyrian speech data | **None exists under an open licence**; it has to be recorded |
| Speech recognition, synthesis, browser demo | Planned: [roadmap](ROADMAP.md) |

## Quick start

You need [uv](https://docs.astral.sh/uv/) and about 1 GB of disk on a Mac. Linux needs several, because
its PyTorch build includes CUDA.

```bash
uv sync
uv run hv phonemize "Valar morghūlis, valar dohaerys."
```

```text
ˈva.lar mor.ˈɣuː.lis, ˈva.lar do.ˈhae̯.rys.
```

When an uncertain rule changes a word, the phonemizer says so:

```text
$ uv run hv phonemize "Daor"
dao̯r
note: daor: daor may be one syllable or two, da.ˈo(ː)r. [vowel.daor, uncertain]
```

## Commands

| Command | What it does |
|---|---|
| `hv doctor` | Runs a small model on each device and reports what works |
| `hv normalize TEXT` | Canonical spelling. Unknown characters are errors |
| `hv phonemize TEXT` | IPA with syllables and stress. `--json` for details |
| `hv tokenize TEXT` | Phoneme symbols and ids |
| `hv audio inspect FILE` | Metadata, noise, clipping and silence checks |
| `hv dataset validate MANIFEST` | Checks files, consent, and leaks between splits |
| `hv dataset stats MANIFEST` | Durations and phoneme coverage |
| `hv dataset fetch [NAME]` | Lists English practice corpora. Downloads only with `--yes` |
| `hv train asr` | Trains the CTC model. Resumes after interruption |

Run each with `uv run`. Try training with `make smoke`, which takes under a minute on a laptop.

## How it fits together

```mermaid
flowchart LR
    T[Text] --> P[Phonemizer] --> M[Manifest]
    A[Recordings] --> Q[Quality checks] --> M
    M -.-> S[Speech to text]
    M -.-> V[Text to speech]
    S -.-> E[Evaluation]
    V -.-> E
    classDef plan stroke-dasharray: 5 5
    class S,V,E plan
```

Dashed parts are planned. More in the [system design](docs/architecture/system-design.md).

## Documentation

- [Project status](docs/STATUS.md) and [roadmap](ROADMAP.md)
- [Phonology](docs/linguistics/phonology.md): the rules, the evidence, and the open questions
- [Data audit](docs/datasets/data-audit.md): what exists, and why we cannot use it
- [Related work](research/literature/related-work.md)
- [Learning guide](docs/training/learning-guide.md): the ideas, in the order the code needs them
- [Compute budget](docs/training/compute-budget.md) and [Colab](docs/training/colab.md)
- [Decisions](docs/decisions/)

## Hardware

Everything so far runs on a laptop CPU. It was developed on a MacBook Air M4. Synthesis and transfer
learning will need a GPU.

## Reproducibility

Dependencies are pinned in `uv.lock`. Each run records its settings, and the versions, device and code revision
of every session. Its data depends only on the seed and step. On the CPU, an interrupted run ends bit-identical to an
uninterrupted one, and a test checks that.

## Limitations

- Stress in imperatives and loanwords must be marked by hand: `sōvḗs`.
- Sources disagree on several sounds, and no output has been compared with recordings yet.
- Rights in constructed languages are legally unsettled ([audit](docs/datasets/data-audit.md)).
- No licence has been chosen, so the code is not yet open for reuse
  ([decision](docs/decisions/0003-licensing.md)).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). We are not collecting recordings yet.

## Sources

The phonology follows Peterson's
[pronunciation guide](https://dedalvs.com/work/house-of-the-dragon/misc/pronunciation_guide.pdf) and the
[Language Invention wiki](https://wiki.languageinvention.com/Appendix:High_Valyrian_pronunciation).
All sources are listed in
[`phonology.toml`](src/hv_speech/linguistics/phonology.toml).
