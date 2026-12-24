# Data audit

Checked 2026-12-25. Machine-readable version: [`datasets/sources.json`](../../datasets/sources.json).

**There are zero minutes of High Valyrian speech we can legally train on today.** Every human
minute this project uses will have to be recorded for it, or licensed in writing.

## What exists

| Source | High Valyrian content | Can we train on it? |
|---|---|---|
| [Language Invention wiki](https://wiki.languageinvention.com/) | 228 clips, 24.8 min, with transcripts | No. "All rights reserved", and `robots.txt` says `ai-train=no` |
| [dedalvs.com](https://dedalvs.com/work/) | Scripts, pronunciation guides, some MP3s | No. Copyright notice, no licence |
| Duolingo course | Recorded by the language's creator, per press | No. The terms forbid copying and scraping |
| [HVTranslators dictionary](https://huggingface.co/datasets/HVTranslators/high-valyrian-dictionary) | 400 words, text only | Avoid. It claims CC BY-SA, but 211 glosses match the wiki exactly |
| [Wiktionary](https://en.wiktionary.org/wiki/Category:High_Valyrian_lemmas) | 227 words with IPA, no audio | Text only, CC BY-SA 4.0 |
| Commons, Tatoeba, Common Voice | None found | Not applicable |
| Forvo | None seen in the parts of its language list we could read | Not applicable |
| Reddit | Not verified: refused access | Not applicable |
| [Kaggle "High Valyrian Corpus"](https://www.kaggle.com/datasets/viceriomarinowski/high-valyrian-corpus-from-game-of-thrones) | Text, CC0, but written with GPT-3.5 | No. It is not reliable High Valyrian |

Minutes come from file metadata. Nobody has listened to the clips, and no audio was downloaded.

Two figures from earlier research need correcting. The 3,937 sentences belong to Duolingo's
*retired* 21-unit course. The current course is the one with 43 units and 964 words, and its page
gives no sentence count.

## What "research only" changes

The maintainer confirmed on 2026-12-25 that this is a personal, non-commercial research project and that
any open licence will do. That helps less with High Valyrian audio than one would hope:

| | Before | Now |
|---|---|---|
| High Valyrian audio (wiki, Peterson's site, Duolingo, the shows) | No | **Still no.** "All rights reserved" is not a non-commercial licence |
| Non-commercial models: MMS, MMS-TTS, F5-TTS, XTTS-v2 | Avoid | Usable for comparison, alignment and scoring |
| Share-alike and GPL material: Wiktionary, espeak-ng | Avoid | Usable. Results we share must carry the same licence |
| Donor languages (below) | Not looked at | Usable |

Research exceptions in copyright law differ by country and need care. The UK allows copying for
non-commercial analysis but not passing the copy on. The EU's general exception yields to a
machine-readable opt-out, which the wiki has. In the US it is a case-by-case fair-use question. We rely on
none of them. Asking is better, and a private, non-commercial study is a much easier thing to ask for.

## Donor languages for a TTS built from scratch

A few minutes of High Valyrian are unlikely to teach a model to speak on their own. Our own model can
first learn from languages that share its sounds, starting from random weights and using our phoneme symbols, and then
adapt. No single language has every sound, but these together do:

| Corpus | Hours | Licence | Download | What it teaches |
|---|---|---|---|---|
| [Vox Classica, Latin](https://huggingface.co/datasets/Ken-Z/Latin-Audio) | ~73 | CC BY 4.0 | 15.2 GB | Vowel length, double consonants, nearly our stress rule |
| [CSS10 Hungarian](https://huggingface.co/datasets/KTH/hungarian-single-speaker-tts) | 10 | CC0 | not checked | All six long vowels including *ȳ*; *ñ*, *j* |
| [ClArTTS, Classical Arabic](https://huggingface.co/datasets/MBZUAI/ClArTTS) | 12 | CC BY 4.0 | ~6.4 GB | *q*, *gh* |
| [Italian, one voice](https://mozilladatacollective.com/datasets/cmoiuyem401j5mr07s0jx8rqr) | ~10 | Apache-2.0 | 0.7 GB | *lj*, *ñ*, double consonants |
| [Talrómur 1, Icelandic](https://repository.clarin.is/repository/xmlui/handle/20.500.12537/330) | 133 | CC BY 4.0 | 1.2 to 2.7 GB a voice | *rh*, *gh* |

Alternatives: [CSS10 Finnish](https://github.com/Kyubyong/css10) for length, and
[KazakhTTS2](https://github.com/IS2AI/Kazakh_TTS) (271 h, CC BY 4.0, 47.6 GB) for *q* and *gh*.

The sounds come from [PHOIBLE](https://phoible.org/) inventories, except Latin, which PHOIBLE lacks.
They say a sound exists in the language, not how often it occurs or how closely it matches ours. Nobody
has listened to these corpora yet. Three things to check first:

- Latin macrons were added by software, and some texts have none.
- Each language needs its own conversion to our phoneme symbols.
- Each comes with its own voices and accent, which may leak into the High Valyrian.

## Who owns the language?

This is risk information, not legal advice.

- **The claims conflict.** Peterson wrote in 2013 that HBO alone owns the copyright in the show's
  languages. Peterson's own site claims copyright in "all languages" on it.
- **No court has decided it.** In *Paramount v. Axanar* the Klingon question was raised, left open,
  and the case settled in January 2017. *Loglan Institute v. Logical Language Group* (Fed. Cir.
  1992) concerned a language's name as a trademark, not copyright.
- **Practical ranking, from lower to higher risk:** new sentences we write ourselves; single-word
  pronunciation facts with citations; copied dictionary glosses; show dialogue and course content.

So: write original sentences, cite sources for facts, and copy no glosses or dialogue.

## How to get data

**1. Record original sentences (recommended).** At roughly 3.5 seconds per sentence, one hour is
about 1,000 sentences.

- *Text.* Newly written, checked by a competent reader, and selected for phoneme coverage with
  `hv dataset stats`. Fix the test sentences before any recording starts.
- *Speakers.* One main voice for TTS. At least three others for STT, one of them held out.
- *Release form.* Training, redistribution, commercial use, publishing model weights, and
  synthesising the speaker's voice are five separate permissions. Also cover withdrawal.
- *Pronunciation.* Several sounds vary between sources (j, v, r, io). Choose one target for each
  before recording. See [phonology](../linguistics/phonology.md).
- *Privacy.* Manifests hold pseudonyms. Names and signed forms stay outside this repository.

**2. Ask for permission.** Peterson publishes a
[contact page](https://artoflanguageinvention.com/contact). Ask separately about recordings, text,
training, releasing weights and voice cloning. A yes may not bind HBO or Duolingo. This decision and
the message are the maintainer's to make; nothing has been sent.

**3. Do not clone the actors.** Apart from consent, Colab's rules prohibit creating deepfakes.

## Keeping sources apart

Every manifest row carries `source`, `license`, `consent_status` and `synthetic`. `hv dataset
validate` rejects sources whose terms do not allow training, synthetic audio in validation or test
splits, sentences shared between splits even when macrons or punctuation differ, and rows without
consent.

It does not yet detect *near*-duplicate audio, only identical files.

## English corpora for building the pipeline

`hv dataset fetch` lists them with size and licence, and downloads only with `--yes`.

| Corpus | Licence | Download |
|---|---|---|
| Mini LibriSpeech, dev and train | CC BY 4.0 | 126 + 333 MB |
| LibriSpeech dev-clean, test-clean | CC BY 4.0 | 338 + 347 MB |
| LibriSpeech train-clean-100 | CC BY 4.0 | 6.4 GB |
| LJSpeech | Public domain in the US | 2.7 GB |
