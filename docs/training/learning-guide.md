# Learning guide

Seven steps in the order the project needs them. Each has an idea, the code that uses it, something
to read, and an exercise. Do the exercise before reading on: that is where the learning happens.

## 1. Sound as numbers

**Idea.** A mel spectrogram slices audio into short windows, measures the energy at each frequency, and
groups frequencies the way hearing does. A 25 ms window every 10 ms turns 16,000 numbers per second into
100 frames of 80.

**Code.** `src/hv_speech/audio/mel.py`, about 40 lines, checked against librosa.

**Read.** [Speech Processing](https://speech.zone/courses/speech-processing/), then the
[Hugging Face audio course](https://huggingface.co/learn/audio-course/chapter0/introduction).

**Exercise.** Double `win_length`. Which gets sharper, pitch or timing? Why can't you have both?

## 2. Spelling to sound

**Idea.** A regular spelling system needs rules, not a neural network. High Valyrian is regular enough
that a few rules transcribe thousands of words.

**Code.** `src/hv_speech/linguistics/g2p.py`. Evidence: [phonology](../linguistics/phonology.md).

**Exercise.** Work out the stress of *kostilus* by hand, then check with `hv phonemize kostilus --json`.

## 3. CTC: learning without alignments

**Idea.** You know *what* was said but not *when*. CTC sums the probability of every way to stretch the
target over the frames, using a "blank" symbol for "nothing new yet":

$$P(y \mid x) = \sum_{\pi \in \text{alignments}(y)} \prod_t P(\pi_t \mid x)$$

Dynamic programming computes the sum in time proportional to frames times symbols.

**Code.** `src/hv_speech/asr/model.py`. A test compares the loss with a brute-force sum over every path.

**Read.** [Sequence Modeling with CTC](https://distill.pub/2017/ctc/), the best explanation there is.
Then the [SpeechBrain tutorial](https://speechbrain.readthedocs.io/en/latest/tutorials/tasks/speech-recognition-from-scratch.html).

**Exercise.** Run `make smoke` and plot `loss` from `runs/smoke/metrics.jsonl`. It stalls near 4, then
drops. During the stall the model outputs only blanks. Why is that a tempting solution early on?

## 4. Better encoders

**Idea.** Attention relates distant frames; convolution captures local detail. A Conformer block does
both, between two half-weight feed-forward layers.

**Read.** [CMU deep learning course](https://deeplearning.cs.cmu.edu/),
[Conformer](https://arxiv.org/abs/2005.08100), then
[Deep Speech 2](https://arxiv.org/abs/1512.02595) for the design it replaced.

**Exercise.** Estimate a Conformer-S block's parameters by hand. The paper reports 10.3M in total.

## 5. Transfer learning

**Idea.** A model that has already heard many languages needs far less of yours. This is the most
important comparison in the project.

**Read.** [wav2vec 2.0](https://arxiv.org/abs/2006.11477), [XLS-R](https://arxiv.org/abs/2111.09296),
then [Liang 2025](https://arxiv.org/abs/2506.17459), which does it with 10 to 120 minutes of speech.

**Exercise.** From that paper, predict the error rate at 30 minutes for High Valyrian. Write it in the
research journal *before* you train.

## 6. Text to speech

**Idea.** One text has many valid readings, so predicting the average sounds muffled. Each family
handles that differently.

| Model | How it copes with variety | Learns timing by |
|---|---|---|
| [FastSpeech 2](https://arxiv.org/abs/2006.04558) | Predicts pitch, energy and duration explicitly | An external aligner |
| [Matcha-TTS](https://arxiv.org/abs/2309.03199) | Learns a flow from noise to speech and follows it in a few steps | Monotonic alignment search |
| [VITS](https://arxiv.org/abs/2106.06103) | A latent variable plus a normalizing flow, trained against a discriminator | Monotonic alignment search |

A vocoder such as [HiFi-GAN](https://arxiv.org/abs/2010.05646) turns spectrograms into sound. VITS has
one built in.

**Read.** [Speech Synthesis](https://speech.zone/courses/speech-synthesis/), then each paper beside its
code: [VITS](https://github.com/jaywalnut310/vits), [Matcha-TTS](https://github.com/shivammehta25/Matcha-TTS),
[HiFi-GAN](https://github.com/jik876/hifi-gan).

**Exercise.** Write monotonic alignment search yourself. It is Viterbi with two allowed moves: stay on
this symbol or go to the next. Test it against brute force, as our CTC test does.

## 7. Measuring honestly

**Idea.** With little data it is easy to fool yourself: a sentence in both splits, a familiar speaker, a
lucky seed.

**Code.** `src/hv_speech/data/manifest.py` refuses leaks; `src/hv_speech/evaluation/metrics.py` separates
macron mistakes from real ones.

**Read.** [Pine et al. 2022](https://aclanthology.org/2022.acl-long.507.pdf), on low-resource TTS and on
evaluating it with a small community.

**Exercise.** Put one training sentence in the test split and run `hv dataset validate`.
