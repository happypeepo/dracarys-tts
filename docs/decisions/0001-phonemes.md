# 0001. Rule-based phonemizer with a shared length symbol

Status: accepted, 2026-12-25

| Question | Answer |
|---|---|
| Problem | Models need consistent pronunciation input, and length is contrastive for both vowels and consonants |
| Choice | Rules from cited sources. 49 symbols, in which one mark, `ː`, lengthens any sound |
| Why | There is no pronunciation corpus to train on, and the spelling is regular. One length mark lets rare long sounds share what the model learns from common ones |
| Alternatives | A neural phonemizer (no data). Separate symbols for each long sound (many would appear a handful of times in an hour of speech). espeak-ng (no High Valyrian, and GPL-3.0) |
| Cost | Negligible |
| Limits | Final stress and loanword stress must be marked by hand. A doubled consonant becomes one long symbol, so the syllable break inside it is not in the token stream |
| Evaluation | The creator's stress markings (19 of 19). Later: agreement with trained listeners on recordings, and a phoneme-versus-character comparison |

CTC gives a second reason for the length mark. It must insert a blank between repeated symbols, and
`s ː` avoids the repeat that `s s` would create.

Stress goes directly before its vowel, not before the syllable, so it stays next to the sound it affects.
