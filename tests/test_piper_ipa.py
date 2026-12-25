"""Unit tests for Category B Piper IPA-native High Valyrian synthesis mapping."""

from hv_speech.linguistics import tokenizer
from hv_speech.tts.piper_ipa import hv_symbols_to_piper_ids
from hv_speech.tts.synth import resolve_hv_symbols
from hv_speech.tts.vocoder import HiFiGANGenerator, _translate_hifigan_v1_state

_FAKE_MAP = {
    "_": [0],
    "^": [1],
    "$": [2],
    " ": [3],
    ",": [8],
    ".": [10],
    "a": [14],
    "e": [18],
    "i": [21],
    "o": [27],
    "u": [33],
    "y": [37],
    "ɡ": [66],
    "d": [17],
    "h": [20],
    "j": [22],
    "k": [23],
    "l": [24],
    "m": [25],
    "n": [26],
    "r": [30],
    "s": [31],
    "v": [34],
    "z": [38],
    "ʒ": [108],
    "ɲ": [82],
    "ʎ": [104],
    "ˈ": [120],
    "ː": [122],
}


def test_hv_symbols_interleave_and_map_script_g() -> None:
    syms = tokenizer.text_to_symbols("Valar morghūlis, valar dohaerys.", prosody=True)
    ids = hv_symbols_to_piper_ids(syms, _FAKE_MAP, voice_lang="fi_FI")
    assert ids[0] == 1 and ids[1] == 0 and ids[-1] == 2
    # Every non-boundary phoneme is followed by pad 0.
    assert all(ids[i] == 0 for i in range(1, len(ids) - 1, 2))
    # Length mark ː and stress ˈ are preserved for contrastive vowel length.
    assert 122 in ids
    assert 120 in ids
    # Diphthong glide e̯ was cleanly mapped to e (18) instead of dropped.
    assert 18 in ids


def test_base_map_normalizes_ascii_g_and_affricate() -> None:
    ids = hv_symbols_to_piper_ids(["g", "d͡ʒ", "o̯", "r̥"], _FAKE_MAP)
    inner = ids[2:-1:2]
    assert inner == [66, 17, 108, 27, 30]


def test_language_specific_fallbacks_preserve_native_palatals() -> None:
    # Italian keeps native ɲ and ʎ; Finnish adapts them to n+j / l+j.
    it_inner = hv_symbols_to_piper_ids(["ɲ", "ʎ"], _FAKE_MAP, voice_lang="it_IT")[2:-1:2]
    fi_inner = hv_symbols_to_piper_ids(["ɲ", "ʎ"], _FAKE_MAP, voice_lang="fi_FI")[2:-1:2]
    assert it_inner == [82, 104]
    assert fi_inner == [26, 22, 24, 22]


def test_resolve_hv_symbols_replaces_untrained_glides_and_missing_phonemes() -> None:
    seen = {"a", "e", "i", "o", "u", "r", "l", "j", "k", "g", "n"}
    resolved = resolve_hv_symbols(["a", "e̯", "o̯", "r̥", "ʎ", "q", "ɣ"], seen)
    assert resolved == ["a", "e", "o", "r", "l", "j", "k", "g"]


def test_translate_hifigan_v1_state_matches_512ch_generator_keys() -> None:
    gen = HiFiGANGenerator(n_mels=80, channels=512)
    target_sd = gen.state_dict()
    # Synthesize legacy jik876/hifi-gan key names from our generator's exact shapes.
    legacy: dict = {}
    for k, v in target_sd.items():
        lk = k
        if lk.startswith("resblocks."):
            parts = lk.split(".")
            flat_idx = int(parts[1]) * 3 + int(parts[2])
            lk = ".".join(["resblocks", str(flat_idx), *parts[3:]])
        lk = lk.replace(".parametrizations.weight.original0", ".weight_g")
        lk = lk.replace(".parametrizations.weight.original1", ".weight_v")
        legacy[lk] = v.clone()
    translated = _translate_hifigan_v1_state(legacy)
    gen.load_state_dict(translated, strict=True)
