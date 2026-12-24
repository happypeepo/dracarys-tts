# 0004. A smaller experiment matrix, and TTS order

Status: **the TTS part is settled (2026-12-25): any design, as long as we build it from scratch. The smaller
STT matrix is still a proposal for the maintainer to confirm.**

| Question | Answer |
|---|---|
| Problem | The original matrix crosses six durations with eight approaches. With three seeds that is 144 training runs, on speech that does not exist yet |
| Choice | One main comparison, with a few side experiments at a single duration |
| Why | One well-supported curve is worth more than many single runs |
| Alternatives | The full matrix (too much compute and speech). One duration only (does not answer the question) |
| Cost | 24 STT runs. About 7 h of laptop CPU for the from-scratch half; the transfer half needs a GPU and is not yet estimated |
| Limits | Says nothing beyond 3 h unless more speech is recorded |
| Evaluation | One fixed test set of at least 10 minutes: unseen sentences, with one unseen speaker reported separately |

## Main experiment

STT from scratch against XLS-R-300m, at 15 min, 30 min, 1 h and 3 h, with three seeds. Each smaller set
sits inside the larger one, so a difference comes from quantity and not from different sentences. Add 5 h
and 10 h only if the recordings exist.

## Side experiments, at 1 h

- Phoneme targets against characters.
- Human speech against human plus synthetic. The TTS system that makes the synthetic speech may train
  only on that same hour, or it leaks extra human data.

## Before any High Valyrian exists

Run the main experiment on English subsets. It checks the pipeline and gives a reference curve.

## TTS order: Matcha-TTS before VITS

The brief starts with VITS. We suggest the reverse:

- Matcha-TTS has half the parameters (18.2M against 36.3M).
- Its loss is a plain regression. VITS adds adversarial training, which is harder to debug.
- VITS was published with 800k steps on four V100s, far beyond a Colab budget.

VITS still matters as the single-stage comparison. It would come second, on a shortened schedule that we
state openly.

## What "from scratch" means here

Every weight starts random in this project, vocoder included. The model first trains on
[donor languages](../datasets/data-audit.md#donor-languages-for-a-tts-built-from-scratch) in our phoneme
symbols, then on High Valyrian. The comparison that answers the research question is High Valyrian alone
against donors plus High Valyrian, at the same number of minutes.

IMS Toucan (Apache-2.0) already accepts phonemes and was pretrained on 462 languages. It is the public
baseline to beat, not something we build on.

## Parked

The full-duplex study (Open Cuddle). The maintainer does not need it.
