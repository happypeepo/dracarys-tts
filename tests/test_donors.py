import unicodedata

import pytest

from hv_speech.linguistics import tokenizer
from hv_speech.linguistics.donors import (
    SUPPORTED_DONORS,
    donor_phonemes,
    has_macrons,
    phonemize_arabic,
    phonemize_donor,
    phonemize_hungarian,
    phonemize_icelandic,
    phonemize_italian,
    phonemize_latin,
)

HV_VOCAB_SIZE = len(tokenizer.SYMBOLS)


def _assert_round_trip(language: str, text: str) -> list[str]:
    tokens = phonemize_donor(language, text)
    joined = donor_phonemes(language, text)
    assert joined == "".join(tokens)
    assert tokenizer.split_shared(joined) == tokens
    ids = tokenizer.encode_shared(tokens)
    assert tokenizer.decode_shared(ids) == tokens
    return tokens


# --- Hungarian -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        # All 6 HV long vowels (aː, eː, iː, oː, uː, yː) map directly into HV ids 0..48.
        ("ház", ["h", "a", "ː", "z"]),
        ("kék", ["k", "e", "ː", "k"]),
        ("víz", ["v", "i", "ː", "z"]),
        ("szó", ["s", "o", "ː"]),
        ("kút", ["k", "u", "ː", "t"]),
        ("tűz", ["t", "y", "ː", "z"]),
        # Palatals, digraphs, trigraphs, doubled digraphs, and fixed initial stress.
        ("magyar", ["m", "ˈ", "ɒ", "ɟ", "ɒ", "r"]),
        ("nyár", ["ɲ", "a", "ː", "r"]),
        ("hosszú", ["h", "ˈ", "o", "s", "ː", "u", "ː"]),
        ("össze", ["ˈ", "ø", "s", "ː", "ɛ"]),
        ("gyönyörű", ["ɟ", "ˈ", "ø", "ɲ", "ø", "r", "y", "ː"]),
        ("kettő", ["k", "ˈ", "ɛ", "t", "ː", "ø", "ː"]),
        ("család", ["t͡ʃ", "ˈ", "ɒ", "l", "a", "ː", "d"]),
        ("dzsungel", ["d͡ʒ", "ˈ", "u", "ŋ", "g", "ɛ", "l"]),
        ("eddz", ["ɛ", "d͡z", "ː"]),
        ("briddzs", ["b", "r", "i", "d͡ʒ", "ː"]),
        ("király", ["k", "ˈ", "i", "r", "a", "ː", "j"]),
        ("hattyú", ["h", "ˈ", "ɒ", "c", "ː", "u", "ː"]),
        ("rózsa", ["r", "ˈ", "o", "ː", "ʒ", "ɒ"]),
        ("cica", ["t͡s", "ˈ", "i", "t͡s", "ɒ"]),
    ],
)
def test_hungarian_words(word, expected):
    assert _assert_round_trip("hungarian", word) == expected
    assert phonemize_hungarian(unicodedata.normalize("NFD", word)) == expected


def test_hungarian_hv_shared_targets_use_hv_ids():
    # Every HV long vowel + ɲ + ɟ + geminate sː must land in HV ids 0..48.
    sentence = "A magyar nyár hosszú: víz, kék szó, kút, tűz!"
    tokens = _assert_round_trip("hungarian", sentence)
    for target in ("a", "e", "i", "o", "u", "y", "ː", "ɲ", "ɟ", "s"):
        assert target in tokens
        assert tokenizer.encode_shared([target])[0] < HV_VOCAB_SIZE


# --- Italian ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("famiglia", ["f", "a", "m", "ˈ", "i", "ʎ", "a"]),
        ("figli", ["f", "ˈ", "i", "ʎ", "i"]),
        ("montagna", ["m", "o", "n", "t", "ˈ", "a", "ɲ", "a"]),
        ("notte", ["n", "ˈ", "o", "t", "ː", "e"]),
        ("bello", ["b", "ˈ", "e", "l", "ː", "o"]),
        ("lasciare", ["l", "a", "ʃ", "ˈ", "a", "r", "e"]),
        ("scena", ["ʃ", "ˈ", "e", "n", "a"]),
        ("macchina", ["m", "a", "k", "ː", "ˈ", "i", "n", "a"]),  # regular penultimate default
        ("occhiali", ["o", "k", "ː", "j", "ˈ", "a", "l", "i"]),
        ("spaghetti", ["s", "p", "a", "g", "ˈ", "e", "t", "ː", "i"]),
        ("giorno", ["d͡ʒ", "ˈ", "o", "r", "n", "o"]),
        ("oggi", ["ˈ", "o", "d͡ʒ", "ː", "i"]),
        ("bacio", ["b", "ˈ", "a", "t͡ʃ", "o"]),
        ("faccia", ["f", "ˈ", "a", "t͡ʃ", "ː", "a"]),
        ("acqua", ["ˈ", "a", "k", "ː", "w", "a"]),
        ("quattro", ["k", "w", "ˈ", "a", "t", "ː", "r", "o"]),
        ("pizza", ["p", "ˈ", "i", "t͡s", "ː", "a"]),
        ("hanno", ["ˈ", "a", "n", "ː", "o"]),
        ("città", ["t͡ʃ", "i", "t", "ː", "ˈ", "a"]),
        ("caffè", ["k", "a", "f", "ː", "ˈ", "ɛ"]),
        ("perché", ["p", "e", "r", "k", "ˈ", "e"]),
        ("però", ["p", "e", "r", "ˈ", "ɔ"]),
        ("più", ["p", "j", "ˈ", "u"]),
        ("l'amico", ["l", "a", "m", "ˈ", "i", "k", "o"]),
        ("c'è", ["t͡ʃ", "ˈ", "ɛ"]),
    ],
)
def test_italian_words(word, expected):
    assert _assert_round_trip("italian", word) == expected
    assert phonemize_italian(word) == expected


def test_italian_sentence_and_hv_targets():
    sentence = "La famiglia mangia lasagne nella bella notte, perché è tardi!"
    tokens = _assert_round_trip("italian", sentence)
    for target in ("ʎ", "ɲ", "t", "l", "ː"):
        assert target in tokens
        assert tokenizer.encode_shared([target])[0] < HV_VOCAB_SIZE


# --- Classical Arabic ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        # Uvular q, voiced velar fricative ɣ, long vowels, tanwin.
        ("قَمَرٌ", ["q", "ˈ", "a", "m", "a", "r", "u", "n"]),
        ("غَرِيبٌ", ["ɣ", "a", "r", "ˈ", "i", "ː", "b", "u", "n"]),
        ("كِتَابٌ", ["k", "i", "t", "ˈ", "a", "ː", "b", "u", "n"]),
        ("يَقُولُ", ["j", "a", "q", "ˈ", "u", "ː", "l", "u"]),
        ("مَدِينَةٌ", ["m", "a", "d", "ˈ", "i", "ː", "n", "a", "t", "u", "n"]),
        # Alif madda, shadda gemination, sun/moon definite article assimilation.
        ("قُرْآنٌ", ["q", "u", "r", "ʔ", "ˈ", "a", "ː", "n", "u", "n"]),
        ("مُدَرِّسٌ", ["m", "u", "d", "ˈ", "a", "r", "ː", "i", "s", "u", "n"]),
        ("الشَّمْسُ", ["ʔ", "a", "ʃ", "ː", "ˈ", "a", "m", "s", "u"]),
        ("النَّاسُ", ["ʔ", "a", "n", "ː", "ˈ", "a", "ː", "s", "u"]),
        ("الرَّحْمٰنُ", ["ʔ", "a", "r", "ː", "a", "ħ", "m", "ˈ", "a", "ː", "n", "u"]),
        ("الْقَمَرُ", ["ʔ", "a", "l", "q", "ˈ", "a", "m", "a", "r", "u"]),
        ("وَالشَّمْسِ", ["w", "a", "ʃ", "ː", "ˈ", "a", "m", "s", "i"]),
        ("بِالْقَلَمِ", ["b", "i", "l", "q", "ˈ", "a", "l", "a", "m", "i"]),
        # Fathatan both before and on final alif.
        ("شُكْرًا", ["ʃ", "ˈ", "u", "k", "r", "a", "n"]),
        ("شُكْراً", ["ʃ", "ˈ", "u", "k", "r", "a", "n"]),
        # Emphatics and pharyngeals.
        ("طَالِبٌ", ["tˤ", "ˈ", "a", "ː", "l", "i", "b", "u", "n"]),
        ("ضَوْءٌ", ["dˤ", "ˈ", "a", "w", "ʔ", "u", "n"]),
        ("صَبَاحٌ", ["sˤ", "a", "b", "ˈ", "a", "ː", "ħ", "u", "n"]),
        ("ظُلْمٌ", ["ðˤ", "ˈ", "u", "l", "m", "u", "n"]),
        ("عَرَبِيٌّ", ["ʕ", "a", "r", "a", "b", "ˈ", "i", "j", "ː", "u", "n"]),
    ],
)
def test_arabic_words(word, expected):
    assert _assert_round_trip("arabic", word) == expected
    assert phonemize_arabic(word) == expected


def test_arabic_shadda_diacritic_order_and_punctuation():
    # Shadda + kasra and kasra + shadda must produce identical gemination before the vowel.
    shadda_first = "مُدَر\u0651\u0650سٌ"
    vowel_first = "مُدَر\u0650\u0651سٌ"
    assert phonemize_arabic(shadda_first) == phonemize_arabic(vowel_first)

    sentence = "السَّلَامُ عَلَيْكُمْ، كَيْفَ حَالُكَ؟ خَيْرٌ؛ شُكْرًا."
    tokens = _assert_round_trip("arabic", sentence)
    assert "," in tokens and "?" in tokens and ";" in tokens and "." in tokens
    for target in ("q", "ɣ", "a", "i", "u", "ː"):
        assert tokenizer.encode_shared([target])[0] < HV_VOCAB_SIZE


def test_arabic_sun_letter_without_written_shadda():
    # Definite article before sun letter still assimilates even if shadda was omitted.
    tokens = _assert_round_trip("arabic", "الشَمْسُ")
    assert "l" not in tokens
    assert tokens[:4] == ["ʔ", "a", "ʃ", "ː"]


# --- Icelandic -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        # Voiceless sonorants (r̥, l̥, n̥, m̥), θ, ð, ɣ, hv -> kʰv, initial aspiration.
        ("hraður", ["r̥", "ˈ", "a", "ː", "ð", "ʏ", "r"]),
        ("hljóð", ["l̥", "j", "o", "u̯", "ː", "ð"]),
        ("hnífur", ["n̥", "ˈ", "i", "ː", "v", "ʏ", "r"]),
        ("hm", ["m̥"]),
        ("þakka", ["θ", "ˈ", "a", "k", "ː", "a"]),
        ("hvað", ["k", "ʰ", "v", "a", "ː", "ð"]),
        ("saga", ["s", "ˈ", "a", "ː", "ɣ", "a"]),
        ("dagur", ["d", "ˈ", "a", "ː", "ɣ", "ʏ", "r"]),
        ("tala", ["t", "ʰ", "ˈ", "a", "ː", "l", "a"]),
        ("koma", ["k", "ʰ", "ˈ", "ɔ", "ː", "m", "a"]),
        ("fjall", ["f", "j", "a", "t", "l̥"]),
        ("allir", ["ˈ", "a", "t", "l̥", "ɪ", "r"]),
        ("ég", ["j", "ɛ", "ː", "ɣ"]),
        ("læra", ["l", "ˈ", "a", "i̯", "ː", "r", "a"]),
        ("mál", ["m", "a", "o̯", "ː", "l"]),
        ("auga", ["ˈ", "œ", "i̯", "ː", "ɣ", "a"]),
        ("íslenska", ["ˈ", "i", "s", "l", "ɛ", "n", "s", "k", "a"]),
    ],
)
def test_icelandic_words(word, expected):
    assert _assert_round_trip("icelandic", word) == expected
    assert phonemize_icelandic(word) == expected


def test_icelandic_sentence_and_hv_targets():
    sentence = "Hraður dagur, hljóð og hnífur — þakka þér!"
    tokens = _assert_round_trip("icelandic", sentence)
    for target in ("r̥", "ɣ", "θ", "a", "ː"):
        assert target in tokens
        assert tokenizer.encode_shared([target])[0] < HV_VOCAB_SIZE
    for donor_target in ("l̥", "n̥", "ð"):
        assert donor_target in tokens


# --- Classical Latin -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        # Long vowels aː..yː and HV-aligned diphthongs.
        ("rōma", ["r", "ˈ", "o", "ː", "m", "a"]),
        ("amīcus", ["a", "m", "ˈ", "i", "ː", "k", "u", "s"]),
        ("rēgīna", ["r", "e", "ː", "g", "ˈ", "i", "ː", "n", "a"]),
        ("lūna", ["l", "ˈ", "u", "ː", "n", "a"]),
        ("māter", ["m", "ˈ", "a", "ː", "t", "e", "r"]),
        ("lȳra", ["l", "ˈ", "y", "ː", "r", "a"]),
        ("caesar", ["k", "ˈ", "a", "e̯", "s", "a", "r"]),
        ("aurum", ["ˈ", "a", "o̯", "r", "u", "m"]),
        ("poena", ["p", "ˈ", "o", "e̯", "n", "a"]),
        # Consonants: qu -> kw, v -> w, aspirates, x -> ks, n -> ŋ before velars, geminates.
        ("aqua", ["ˈ", "a", "k", "w", "a"]),
        ("vīta", ["w", "ˈ", "i", "ː", "t", "a"]),
        ("philosophia", ["p", "ʰ", "i", "l", "o", "s", "ˈ", "o", "p", "ʰ", "i", "a"]),
        ("chorus", ["k", "ʰ", "ˈ", "o", "r", "u", "s"]),
        ("theātrum", ["t", "ʰ", "e", "ˈ", "a", "ː", "t", "r", "u", "m"]),
        ("dīxit", ["d", "ˈ", "i", "ː", "k", "s", "i", "t"]),
        ("longus", ["l", "ˈ", "o", "ŋ", "g", "u", "s"]),
        ("terra", ["t", "ˈ", "e", "r", "ː", "a"]),
        # Classical weight-based stress: heavy penult vs light penult -> antepenult.
        ("puella", ["p", "u", "ˈ", "e", "l", "ː", "a"]),
        ("dominus", ["d", "ˈ", "o", "m", "i", "n", "u", "s"]),
        ("cīvitās", ["k", "ˈ", "i", "ː", "w", "i", "t", "a", "ː", "s"]),
        ("tenebrae", ["t", "ˈ", "e", "n", "e", "b", "r", "a", "e̯"]),
        ("loquitur", ["l", "ˈ", "o", "k", "w", "i", "t", "u", "r"]),
        ("est", ["e", "s", "t"]),
    ],
)
def test_latin_words(word, expected):
    assert _assert_round_trip("latin", word) == expected
    assert phonemize_latin(word) == expected


def test_latin_has_macrons_and_sentence():
    assert has_macrons("Gallia est omnis dīvīsa in partēs trēs.")
    assert has_macrons("R\u006f\u0304ma")  # NFD decomposed macron
    assert not has_macrons("Gallia est omnis divisa in partes tres.")
    assert not has_macrons("")

    tokens = _assert_round_trip("latin", "Gallia est omnis dīvīsa in partēs trēs.")
    assert "ː" in tokens
    assert "." in tokens


# --- Dispatcher & error handling -------------------------------------------------------------


def test_supported_donors_and_empty_inputs():
    assert SUPPORTED_DONORS == ("hungarian", "latin", "arabic", "italian", "icelandic")
    for lang in SUPPORTED_DONORS:
        assert phonemize_donor(lang, "") == []
        assert phonemize_donor(lang, "   ") == []
        assert phonemize_donor(lang, "...") == ["…"]
        assert donor_phonemes(lang, "!") == "!"


def test_unknown_language_raises():
    with pytest.raises(ValueError, match="unsupported donor language"):
        phonemize_donor("klingon", "qapla")


@pytest.mark.parametrize(
    ("language", "bad_text"),
    [
        ("hungarian", "ház 3"),
        ("hungarian", "straße"),
        ("italian", "ciao 2"),
        ("italian", "über"),
        ("arabic", "قَمَرٌ 5"),
        ("arabic", "قَمَرٌ ٥"),
        ("arabic", "hello"),
        ("icelandic", "saga 9"),
        ("icelandic", "città"),
        ("latin", "rōma 4"),
        ("latin", "þorn"),
    ],
)
def test_digits_and_unsupported_characters_raise(language, bad_text):
    with pytest.raises(ValueError):
        phonemize_donor(language, bad_text)
