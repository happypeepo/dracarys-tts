# Instructions for coding agents

Read `docs/STATUS.md` first. Update it, and add a dated note to `research/journal/`, before you finish.

## Goal

Find out how little human speech it takes to build speech technology for High Valyrian. This is research:
a clear negative result is a success, and an unsupported positive one is a failure.

The maintainer is learning to build speech models from scratch. Explain the reasoning behind model code,
and do not hide the interesting parts behind a library.

## Commands

```bash
uv sync                 # environment, including tests
make check              # lint, format and tests: must pass before you say you are done
make smoke              # short CTC training on synthetic data
uv run hv --help
```

## Research integrity

- Never invent results, citations, phonology or data. Say "not verified" when it is so.
- Label numbers as measured, calculated or published. Name the hardware for every speed.
- The trainer's `synthetic_per` is a pipeline check. Never present it as speech recognition.
- State the category (A to E, in the system design) of every experiment.
- Do not write "first" about this project without repeating the search in `related-work.md`.

## Data

- Do not download, scrape or train on the Language Invention wiki, dedalvs.com, Duolingo or show audio.
- Large downloads only through `hv dataset fetch`, and only when the maintainer asks.
- Every new source gets an entry in `datasets/sources.json`.
- No synthetic audio in validation or test splits. Fix a leak; never silence the validator.
- No audio, weights, real names or consent forms in Git.

## Code

- A phonology change needs a source in `phonology.toml` and a test. Unknown input is an error.
- The phoneme vocabulary is append-only, because checkpoints store ids.
- `--device auto` means CUDA or CPU. MPS was slower for the BiLSTM; measure before changing that.
- Prefer the standard library and what is installed. No empty modules, stubs or unused options.
- Keep training code in `src/`. Notebooks only call `hv`.
- Significant choices get a record in `docs/decisions/` that answers the same six questions as the others.

## Ask the maintainer first

Pushing, publishing, uploading, contacting anyone, spending money, choosing a licence.
Commit only when asked, and never add co-author lines.

## Hardware

MacBook Air M4, 24 GB, 512 GB disk that has filled up before. Remove build output and old runs. Colab Pro
is available, but no specific GPU is guaranteed.
