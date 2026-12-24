import unicodedata

import pytest

from hv_speech.linguistics import g2p, tokenizer
from hv_speech.linguistics.g2p import phonemize, phonemize_word, phonology, to_ipa
from hv_speech.linguistics.text import (
    NormalizationError,
    normalize,
    strip_diacritics,
    strip_stress,
)

# The creator's hand transcriptions (source "commands" in phonology.toml), with the stressed
# syllable in capitals. This is the only stress evidence here that no program generated.
RULE_WORDS = """
Aderī a-DE-rī | Dokimarvose do-ki-MAR-vo-se | Drakarys dra-KA-rys | Embrot EM-brot
Geptot GEP-tot | Gevī GE-vī | Hegnīr HEG-nīr | Iēdrot IĒ-drot | Inkot IN-kot
Lykirī ly-KI-rī | Naejot NAE-jot | Nopot NO-pot | Paerī PAE-rī | Paktot PAK-tot
Parmot PAR-mot | Rāpirī RĀ-pi-rī | Tegot TE-got | Vēzot VĒ-zot | Ynot Y-not
"""
IMPERATIVES = """
Angōs an-GŌS | Angōtōs an-gō-TŌS | Demās de-MĀS | Demātās de-mā-TĀS
Dohaerās do-hae-RĀS | Dohaerātās do-hae-rā-TĀS | Elēnās e-lē-NĀS | Elēnātās e-lē-nā-TĀS
Iōrās iō-RĀS | Iōrātās iō-rā-TĀS | Jātās jā-TĀS | Kisās ki-SĀS | Kisātās ki-sā-TĀS
Māzīs mā-ZĪS | Māzītīs mā-zī-TĪS | Pālēs pā-LĒS | Pālētēs pā-lē-TĒS | Renīs re-NĪS
Renītīs re-nī-TĪS | Rȳbās rȳ-BĀS | Rȳbātās rȳ-bā-TĀS | Sōvēs sō-VĒS | Sōvētēs sō-vē-TĒS
Tymās ty-MĀS | Tymātās ty-mā-TĀS | Umbās um-BĀS | Umbātās um-bā-TĀS
"""


def parse(block):
    return [entry.split() for entry in block.strip().replace("\n", " | ").split(" | ")]


def syllable_lengths_and_stress(transcription):
    parts = transcription.split("-")
    return len(parts), next(i for i, p in enumerate(parts) if p.isupper())


@pytest.mark.parametrize(("word", "transcription"), parse(RULE_WORDS))
def test_default_stress_matches_the_creator(word, transcription):
    w = phonemize_word(normalize(word))
    assert w.stress_source == "rule"
    assert (len(w.syllables), w.stress) == syllable_lengths_and_stress(transcription)


@pytest.mark.parametrize(("word", "transcription"), parse(IMPERATIVES))
def test_imperatives_come_from_the_lexicon(word, transcription):
    w = phonemize_word(normalize(word))
    assert w.stress_source == "lexicon"
    assert (len(w.syllables), w.stress) == syllable_lengths_and_stress(transcription)


@pytest.mark.parametrize(
    ("word", "ipa"),
    [
        ("dovaogēdys", "do.vao̯.ˈgeː.dys"),  # guide_got gives this one in IPA
        ("loraq", "ˈlo.raq"),  # guide_got, modulo tap versus trill
        ("morghūlis", "mor.ˈɣuː.lis"),
        ("zaldrīzes", "zal.ˈdriː.zes"),
        ("aōha", "a.ˈoː.ha"),  # aō is not a diphthong
        ("jorrāelagon", "ɟor.ˈraːe̯.la.gon"),
        ("obūljagon", "o.ˈbuː.ʎa.gon"),
        ("valyrio", "va.ˈly.ri̯o"),  # io counts as one light syllable
        ("atroksia", "a.ˈtro.ksi̯a"),
        ("daor", "dao̯r"),
    ],
)
def test_ipa(word, ipa):
    assert phonemize_word(word).ipa == ipa


@pytest.mark.parametrize(
    ("word", "nasal"), [("inkot", "ŋ"), ("jēnqa", "ɴ"), ("rūnja", "ɲ"), ("lanta", "n")]
)
def test_nasal_assimilation(word, nasal):
    assert nasal in phonemize_word(word).phonemes


def test_length_is_contrastive():
    assert phonemize_word("gevi").phonemes != phonemize_word("gevī").phonemes
    assert phonemize_word("isa").phonemes != phonemize_word("issa").phonemes


def test_inflected_forms_move_stress_with_weight():
    assert phonemize_word("zaldrīzoti").stress == 1  # light penult, heavy antepenult
    assert phonemize_word("zaldrīzī").stress == 1


def test_doubled_digraph_is_one_long_consonant():
    w = phonemize_word("akkho")
    assert w.phonemes == ("ˈ", "a", "x", "ː", "o")
    assert "consonant.geminate_unattested" in w.notes


def test_marked_stress_wins_over_lexicon_and_rule():
    assert phonemize_word(normalize("sṓvēs")).stress == 0
    marked = phonemize_word(normalize("valā́r"))
    assert (marked.text, marked.stress, marked.stress_source) == ("valār", 1, "marked")
    with pytest.raises(ValueError, match="only one stress"):
        phonemize_word(normalize("sṓvḗs"))


def test_composed_and_decomposed_unicode_agree():
    text = "Ȳdra ñuha sōvḗs"
    assert normalize(unicodedata.normalize("NFD", text)) == normalize(text)
    assert normalize("e\u0301\u0304") == normalize("ē\u0301")  # mark order is irrelevant
    assert normalize(normalize(text)) == normalize(text)


def test_normalize_keeps_macrons_and_canonicalizes_punctuation():
    assert normalize("  “Valar   Morghūlis” , issa ... ") == "valar morghūlis, issa…"
    assert normalize("valar(_issa_)daor") == "valar issa daor"
    assert normalize("(issa).") == "issa."
    assert strip_diacritics("ñuhȳ") == "nuhy"
    assert strip_stress(normalize("sōvḗs")) == "sōvēs"


@pytest.mark.parametrize(
    "text", ["valar 3", "çavar", "cavar", "wala", "naïve", "a\u0308", "z\u0301"]
)
def test_unknown_characters_are_errors_not_guesses(text):
    with pytest.raises(NormalizationError):
        normalize(text)


@pytest.mark.parametrize("text", ["", "  ", "...", "!"])
def test_empty_or_punctuation_only(text):
    assert all(isinstance(item, str) for item in phonemize(text))


def test_word_without_vowel_is_an_error():
    with pytest.raises(ValueError, match="no vowel"):
        phonemize("skr")


def test_punctuation_and_hyphens():
    assert to_ipa(phonemize("Daor! Issa-daor.")) == "dao̯r! ˈis.sa dao̯r."


@pytest.mark.parametrize(
    "text", ["Valar morghūlis, valar dohaerys.", "Sōvēs! Lykirī…", "akkho issa qringaomagon"]
)
@pytest.mark.parametrize("prosody", [True, False])
def test_token_round_trip(text, prosody):
    tokens = tokenizer.text_to_symbols(text, prosody=prosody)
    assert tokenizer.decode(tokenizer.encode(tokens)) == tokens
    assert tokenizer.split("".join(tokens)) == tokens


@pytest.mark.parametrize("text", ["— issa", "…issa", "!issa —"])
def test_asr_targets_have_no_stray_spaces(text):
    assert tokenizer.text_to_symbols(text, prosody=False) == ["i", "s", "ː", "a"]


def test_asr_targets_drop_prosody():
    assert tokenizer.text_to_symbols("Issa daor!", prosody=False) == [
        "i", "s", "ː", "a", " ", "d", "a", "o̯", "r",
    ]  # fmt: skip


def test_vocabulary_is_stable():
    # Checkpoints store ids. If this fails, you reordered the vocabulary: append instead.
    assert len(set(tokenizer.SYMBOLS)) == len(tokenizer.SYMBOLS) == 49
    assert tokenizer.encode(["<pad>", " ", "ˈ", "ː", "a", "e̯", "b", "ŋ", "x", "…"]) == [
        0, 2, 3, 4, 5, 11, 15, 35, 38, 48,
    ]  # fmt: skip
    with pytest.raises(ValueError, match="vocabulary"):
        tokenizer.encode(["w"])

    # Shared TTS vocabulary preserves ids 0..48 identically and appends donor-only IPA symbols.
    assert tokenizer.SHARED_SYMBOLS[:49] == tokenizer.SYMBOLS
    assert len(set(tokenizer.SHARED_SYMBOLS)) == len(tokenizer.SHARED_SYMBOLS)
    sample = ["ˈ", "a", "ː", "q", "ɣ", "t͡ʃ", "tˤ", "l̥", "ø", "ʰ"]
    assert tokenizer.split_shared("".join(sample)) == sample
    assert tokenizer.decode_shared(tokenizer.encode_shared(sample)) == sample


def test_spec_is_consistent():
    spec = phonology()
    for rule_id, rule in spec["rules"].items():
        assert rule["status"] in {"confirmed", "uncertain", "contested"}, rule_id
        assert set(rule["sources"]) <= set(spec["sources"]), rule_id
        assert rule["sources"] or rule["status"] == "uncertain", rule_id
        assert rule["status"] != "contested" or "note" in rule, rule_id
    for entry in g2p.tomllib.loads(
        g2p.files("hv_speech.linguistics").joinpath("lexicon.toml").read_text("utf-8")
    )["words"].values():
        assert entry["source"] in spec["sources"]


@pytest.mark.parametrize(
    "word",
    ["valyrio", "mhysa", "vhagar", "iaela", "iuna", "akkho", "iqrimpālegon", "qarth", "daor"],
)
def test_notes_name_real_rules(word):
    notes = phonemize_word(word).notes
    assert notes and set(notes) <= set(phonology()["rules"])
