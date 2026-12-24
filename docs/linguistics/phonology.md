# Phonology and phonemizer

The rules live in
[`phonology.toml`](../../src/hv_speech/linguistics/phonology.toml), with a source and a status
(confirmed, uncertain or contested) for each. The code reads its letter table from that file. This
page explains the approach and the evidence.

## How a word is transcribed

```mermaid
flowchart LR
    A["zaldrīzes"] --> B["Letters to sounds<br/>z a l d r iː z e s"]
    B --> C["Vowel groups<br/>diphthong or hiatus"]
    C --> D["Syllables<br/>zal . driː . zes"]
    D --> E["Stress<br/>zal.ˈdriː.zes"]
```

1. **Letters to sounds.** Longest match, so *gh* and *lj* are single sounds, and *kkh* is a long *kh*.
   *n* takes the place of the next consonant: *inkot* has [ŋ].
2. **Vowel groups.** *ae* and *ao* fuse into one heavy syllable. *aō* does not, so *aōha* is `a.ˈoː.ha`.
3. **Syllables.** One consonant starts the next syllable, or two if they are a stop plus *l r s z*.
4. **Stress.** The second-last syllable, unless it is light and the one before it is heavy.

## What spelling cannot tell you

Imperatives stress the last syllable: *sōvēs* "fly!" is `soː.ˈveːs`. Borrowings keep foreign stress.
Neither shows in the spelling, so there are two ways to say so:

- an acute accent in the text: `hv phonemize "sōvḗs"`
- an entry with a source in `lexicon.toml`

A word with neither gets the default rule, and the output says `stress_source: "rule"`. **When you
prepare a dataset, mark every imperative.** The library cannot catch the ones you miss.

## Evidence

| Check | Result | What it shows |
|---|---|---|
| The creator's hand-stressed command list, 19 ordinary words | 19 of 19 match in syllable count and stress | Independent evidence that the default rule works |
| The same list, 27 imperatives | All match, because the lexicon was built from them | Only that the lexicon works |
| The wiki's IPA generator, 2,805 dictionary words | 2,803 match (2026-12-25) | We implement the same rules. *Not* independent: both follow the wiki's description |

In the two mismatches, *Kyrstenka* and *Qrimbardvilla*, the generator starts a syllable with *st* or
*dv* mid-word, which the wiki's own description rules out. We follow the description.

The list has 49 commands. The three not tested are *Daor* and *Jās*, which have one syllable, and
*Ninkiot*, which has no stress marked. No one has yet compared our output with a recording.

## Open questions for recording

| Sound | The disagreement | What we write |
|---|---|---|
| *j* | [ɟ] in the classical variety; "jam", "genre" or "yellow" in the guides | `ɟ` |
| *v* | [v]; [w]-like in clusters, according to one guide | `v` |
| *r* | Trill, with a tap in some positions | `r` |
| *ia, ie, io* | One syllable on the wiki; two in the scripts (*va-LI-ri-o*). Same stress | `i̯a`, `i̯e`, `i̯o` |
| *daor* | One syllable or two | `dao̯r` |

Each has one symbol, so the choice affects how speakers read, not the vocabulary. Speakers who
differ will teach a model a blend, so settle these before recording.

Digits are rejected. High Valyrian numerals inflect for gender and case, so "3" has no single reading.
