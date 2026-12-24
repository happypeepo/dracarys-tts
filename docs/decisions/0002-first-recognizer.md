# 0002. BiLSTM-CTC as the first recognizer

Status: accepted, 2026-12-25

| Question | Answer |
|---|---|
| Problem | We need a recognizer simple enough to understand fully and to trust as a reference point |
| Choice | Two strided convolutions, a BiLSTM and CTC, written here in PyTorch |
| Why | CTC needs no alignments, a scarce resource for a new language. Every part can be tested against first principles |
| Alternatives | Conformer first (more to debug at once). Attention decoder (tends to need more data). RNN-T (built for streaming, which comes later) |
| Cost | 9.3M parameters at the size planned for speech. 212x real time on the M4 CPU |
| Limits | CTC treats frames as independent given the audio, so it learns no language model. BiLSTM needs the whole utterance, so it cannot stream |
| Evaluation | Mini LibriSpeech first, then High Valyrian against XLS-R-300m on the same data |

`--device auto` uses CUDA or else the CPU. The Apple GPU was about four times slower for this model.
See the [compute budget](../training/compute-budget.md).
