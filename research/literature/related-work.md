# Related work

Checked 2026-12-25. Rows marked † were read only as excerpts.

## Is this the first?

**No, not without qualification.** High Valyrian speech recognizers existed in 2019 and 2022, but
neither was released. We found no *public* neural High Valyrian speech-to-text or text-to-speech
checkpoint.

We searched the Hugging Face Hub (models, datasets, Spaces), GitHub repositories and code, arXiv, Zenodo
and the web. We did not search Discord, ModelScope or Civitai, and a model whose page never says
"Valyrian" would be missed. **Repeat the search before publishing any claim**, and say "to our
knowledge, the first public…".

## High Valyrian and Dothraki

**University of Hamburg, 2019.** A robot teaches five High Valyrian phrases to 55 participants, using
Amazon Polly for speech and DOCKS for recognition
([preprint](https://stefanheinrich.net/files/2019_PHRI_ICSR.pdf)). The F1 of 0.73 (precision 0.81,
recall 0.66) has no defined unit, averaging or test size, so do not compare it with a word error rate.

**HBO DracARys, 2022.** An augmented-reality app with five commands and a purpose-trained neural
recognizer ([Monogrid](https://www.monogrid.com/en/project/hbo-house-of-dragon-dracarys/)). Its
architecture, data and accuracy are unpublished.

**[dothraki-asr](https://github.com/AarnavNoble/dothraki-asr), 2026.** Broader than its "zero-shot"
README: it includes lexicon matching, audio retrieval, Whisper fine-tuning and voice cloning. The
training clips are espeak-ng output, and the committed scores are on synthetic clips. By our count,
assuming its default split, most scored clips were also training clips, so read those numbers as
in-sample. It has no licence, so its code cannot be reused.

**Text only.** Two translation or language models without documentation, and the
[HVTranslators dictionary](https://huggingface.co/datasets/HVTranslators/high-valyrian-dictionary),
whose licence we doubt ([audit](../../docs/datasets/data-audit.md)).

## Other constructed languages

| Language | Public speech work |
|---|---|
| Esperanto | [NVIDIA Conformer-CTC](https://huggingface.co/nvidia/stt_eo_conformer_ctc_large), 4.8% test WER on Common Voice 11 |
| Toki Pona | Whisper-small fine-tunes near 10 to 11% WER, self-reported |
| Klingon | An ONNX recognizer trained mostly on synthetic speech; 25 of 38 human clips exactly right |
| Lojban | A VITS demo |
| Quenya | An undocumented TTS demo |

espeak-ng has rule-based voices for Quenya, Sindarin, Klingon and others, but not for High Valyrian or
Dothraki. A High Valyrian voice for it would be a small, useful by-product of our phonemizer.

## How far does a little data go?

**Recognition.** Transfer learning wins by a wide margin.

| Study | Data | Result |
|---|---|---|
| [Liang 2025](https://arxiv.org/abs/2506.17459) | 10 to 120 min, five languages | MMS beats XLS-R under 1 h. Gains flatten after about 1 h |
| [2607.10256](https://arxiv.org/abs/2607.10256), Warlpiri | ~1.5 h | From scratch 86.9% WER; best transfer 32.6% |
| [2510.06461](https://arxiv.org/abs/2510.06461), Yan-nhangu | 10 to 156 min | Phoneme targets beat spelling from 30 min |
| [2510.04832](https://arxiv.org/abs/2510.04832), Cornish | 39 h, one speaker | 7.7% WER on similar speech, **72.6% on other speech** |

**Synthesis.** An hour may be enough.

| Study | Data | Result |
|---|---|---|
| [Pine et al. 2022](https://aclanthology.org/2022.acl-long.507.pdf) † | 15 min to 24 h of English | FastSpeech 2 on 1 h is about as natural as Tacotron 2 on 10 h |
| [2210.12223](https://arxiv.org/abs/2210.12223) | 5 min of German after multilingual training | Phoneme error rate 4.3%, against 3.6% for a model trained on 29 h |
| [LRSpeech](https://arxiv.org/abs/2008.03687) | 3.7 min of the target voice plus over 13 h of other data | Naturalness 3.65 of 5 |

## What this means for us

1. **From-scratch STT will probably lose badly at one hour.** That is a finding, not a failure, and the
   transfer baseline has to be there to show it.
2. **Use phoneme targets first**, since they do better when data is scarce.
3. **Hold out speakers and sentences**, or the numbers will look like Cornish on familiar speech.
4. **Pine et al. used nearly our duration grid.** Repeating their English curve validates our pipeline
   before any High Valyrian exists.

## The gap

We found no study of a *constructed* language that measures quality against minutes of human speech, for
recognition and synthesis together, on open data. That is the contribution to aim for. It does not
depend on being first.

## Models we could build on

Licence means the *weights*. Non-commercial weights pass that limit on to anything fine-tuned from them.

| Model | Parameters | Weights licence |
|---|---|---|
| [XLS-R-300m](https://huggingface.co/facebook/wav2vec2-xls-r-300m) | 317M | Apache-2.0 |
| [omniASR-CTC-300M](https://github.com/facebookresearch/omnilingual-asr) | 325M | Apache-2.0 |
| [Whisper small](https://huggingface.co/openai/whisper-small) | 242M | Apache-2.0 |
| [MMS-1B-all](https://huggingface.co/facebook/mms-1b-all) | 965M | **CC BY-NC 4.0** |
| [VITS-LJS](https://huggingface.co/kakao-enterprise/vits-ljs) | 36.3M | MIT |
| [Matcha LJS](https://huggingface.co/shivammehta25/Matcha-TTS-checkpoints) | 18.2M | **None stated** |
| [MMS-TTS](https://huggingface.co/facebook/mms-tts-eng) | 36.3M | **CC BY-NC 4.0** |
| [F5-TTS](https://huggingface.co/SWivid/F5-TTS) | 336M | **CC BY-NC 4.0** |

Use XLS-R-300m as the main STT baseline, and MMS as a second one now that non-commercial weights are
acceptable. Anything we release from MMS stays non-commercial.

For TTS we train from scratch, so these are baselines. The most relevant is
[IMS Toucan](https://github.com/DigitalPhonetics/IMS-Toucan) (Apache-2.0): it takes phonemes directly, its
symbol table has *q*, *ʎ*, *ɟ* and *ɣ*, and it can attempt a language it has never heard.

## Open Cuddle-4B

[Open Cuddle-4B](https://huggingface.co/clxudfast/open-cuddle-4b) and its base,
[Haru-4B](https://huggingface.co/higurashi-ai/Haru-4B), are public and Apache-2.0.

| Reported | Verified |
|---|---|
| "4B" | 5.27B parameters: a 4.21B language model, codec, speech head and projections |
| LoRA, trained audio projections, frozen codec and speech head | Yes. LoRA rank 16 |
| Separate speak/yield prediction | Yes, but the stock Haru sampler ignores it |
| Trained on 16 calls | Yes: 8.9 hours of English |
| Training scripts | Yes for Open Cuddle, no for Haru |
| Accepts our letters | Yes. ā ē ī ō ū ȳ ñ survive the tokenizer |
| Speaks a given text | **No** |
| Apple Silicon | Inference through Haru's MLX package. No training path found |

**Two obstacles.** The frozen speech head has never needed sounds such as [q], [ʎ] or [r̥], and it may be
unable to make them. The model also emits at most 7.5 text tokens a second, while one 11-word High
Valyrian sentence took 32 tokens, so fluent speech sits near its limit.

**Cheapest useful test.** Pass consented High Valyrian audio through the codec alone and check whether
long vowels, long consonants and *q* survive. It needs no training. If it fails, stop there.
