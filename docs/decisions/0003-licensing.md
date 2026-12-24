# 0003. Licensing

Status: **direction settled on 2026-12-25, exact licences still open.** This is not legal advice.

The maintainer decided that the project is personal, non-commercial research, and that any open licence is
acceptable, for what we use and for what we release. So non-commercial, share-alike and GPL inputs are now
allowed. The one remaining choice, before publishing, is which licence goes on our own code, data and weights.

Until then there is no `LICENSE` file, which means nobody else may reuse the code. That is safe for now,
but it blocks contributions.

## Code

| Option | Effect |
|---|---|
| **Apache-2.0** (suggested) | Permissive, with an explicit patent grant. Same as Whisper's small models, XLS-R and icefall |
| MIT | Shorter, no patent grant. Same as VITS, Matcha-TTS and HiFi-GAN |
| GPL-3.0 | Keeps derivatives open. Needed if we ever include code from espeak-ng, phonemizer or piper1-gpl |

Using espeak-ng as a separate program is fine. Copying GPL code in would make our code GPL. dothraki-asr has
no licence, so nothing from it can be reused.

## Data

| Option | Effect |
|---|---|
| **CC BY 4.0** (suggested) | Reuse with credit |
| CC BY-SA 4.0 | Derivatives must stay open. Needed if we include Wiktionary text |
| CC0 | Required to contribute to Common Voice, but gives up credit |

## Weights

Weights fine-tuned from MMS or F5-TTS must be released as non-commercial, which is acceptable here. Weights
we train from scratch on the [donor corpora](../datasets/data-audit.md#donor-languages-for-a-tts-built-from-scratch)
carry no such limit, only credit to the sources.

## Also undecided

- **Rights in the language.** See the [data audit](../datasets/data-audit.md#who-owns-the-language).
  Consider asking a lawyer before a public dataset release.
- **Name.** Avoid "Game of Thrones", "House of the Dragon" and "HBO" in the project name, and say
  clearly that this is an unofficial project.
