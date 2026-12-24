# Roadmap

Effort is relative: S, M, L. Milestones that need people other than the maintainer are marked.

| | Milestone | Needs | Effort |
|---|---|---|---|
| M0 | Foundations | | done |
| M1 | Recognize real speech (English) | M0 | S |
| M2 | Data-size curve and transfer baseline (English) | M1, a GPU | M |
| M3 | High Valyrian pilot, 15 minutes | Licence decision, **2 or more speakers** | L |
| M4 | Main experiment, up to 3 hours | M2, M3, **4 or more speakers** | L |
| M5 | Text to speech | M1, a GPU; High Valyrian needs M4's main voice | L |
| M6 | Offline inference and browser demo | M4 or M5 | M |
| M7 | Full-duplex study | **Parked**, not needed for the research question | |
| M8 | Report | M4 | M |

M3 does not depend on M2. Start recruiting speakers now, because it is the slowest step.

## M1. Recognize real speech

1. `hv dataset fetch mini-librispeech-dev --yes`, then `mini-librispeech-train` (459 MB in total).
2. Convert the corpus to our manifest. The validator should pass with `--speaker-disjoint`.
3. Add a loader that reads a manifest, computes `ASR_16K` features and sorts clips by length.
4. Add a character vocabulary for English. The phoneme vocabulary is High Valyrian only.
5. Train the 320 x 4 model on the laptop CPU and compare it with a published result of similar size.

**Done when** character error on `dev-clean-2` is clearly below 100% and still falling with more
training, an interrupted run resumes correctly on real data, and `run.json` reproduces the result.

**Risk.** Five hours is little for training from scratch, so expect a high word error rate. The aim is a
correct pipeline, not a good recognizer.

## M2. Data-size curve and transfer baseline

XLS-R-300m with a new output layer, against the from-scratch model, on nested English subsets.
**Done when** both curves have three seeds and intervals.
**Risk.** GPU time. Measure one run before starting the grid.

## M3. High Valyrian pilot

Original sentences chosen for coverage, a pronunciation guide, release forms, and 15 minutes from at
least two speakers. **Done when** the manifest validates with no errors and `missing_native` is empty.
**Risk.** Finding speakers. Rights in the language are unresolved
([audit](docs/datasets/data-audit.md)).

## M4. Main experiment

[Decision 0004](docs/decisions/0004-experiment-plan.md). **Done when** the curve answers the research
question on an unseen speaker, whichever way it comes out.

## M5. Text to speech

A Matcha-style model and vocoder, both from random weights: first one donor language, then all five in our
phoneme symbols, then High Valyrian ([donors](docs/datasets/data-audit.md#donor-languages-for-a-tts-built-from-scratch)). **Done when** listeners can tell
long from short vowels in its output nearly as well as in real recordings.
**Risk.** GPU hours ([budget](docs/training/compute-budget.md)).

## M6 and M8

M6: under 50 MB, faster than real time in a browser, measured on named hardware. M8: every number traces to a `run.json`.

Dothraki comes after M4, as a test of how much of this carries over.
