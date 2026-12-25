"""Category B IPA-native High Valyrian synthesis via open-license Piper VITS ONNX voices.

Maps our rule-based High Valyrian IPA phonemizer (`tokenizer.text_to_symbols`) directly into a
Piper voice's `phoneme_id_map` — bypassing espeak-ng's English/foreign grapheme rules so High
Valyrian phonology (long vowels `ː`, geminates, primary stress `ˈ`, palatals) drives a studio
22.05 kHz VITS voice directly via `onnxruntime`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..linguistics import tokenizer

# Canonical IPA -> espeak-style Piper symbol normalization (applies to every Piper voice).
_BASE_MAP: dict[str, tuple[str, ...]] = {
    "g": ("ɡ",),  # espeak-ng uses U+0261 'ɡ', not ASCII 'g'
    "d͡ʒ": ("d", "ʒ"),
    "e̯": ("e",),
    "o̯": ("o",),
    "r̥": ("r",),
}

# Optional per-language fallbacks for High Valyrian phonemes a Piper voice never trained on.
# Keeps symbols that the voice natively articulates untouched, and maps only untrained ones to the
# closest trained gesture so VITS never receives untrained embedding rows.
_VOICE_FALLBACKS: dict[str, dict[str, tuple[str, ...]]] = {
    # Finnish (fi_FI-harri-medium, CC0): fine-tuned from Flemish rdh (has v, z, ɣ) on Finnish
    # (native a, e, i, o, u, y + ː + geminates + r, l, ŋ, h, j); adapt palatals & uvular q.
    "fi": {
        "ɲ": ("n", "j"),
        "ʎ": ("l", "j"),
        "ɟ": ("d", "j"),
        "q": ("k",),
    },
    # Italian (it_IT-paola-medium, CC0): fine-tuned from English hifi_tts_92 (has h, ŋ, ʒ, ʃ) on
    # Italian (native a, e, i, o, u + ɲ, ʎ, dʒ, r, v, z, f + geminates); adapt y, q, ɣ, ɟ.
    "it": {
        "y": ("i",),
        "q": ("k",),
        "ɣ": ("ɡ",),
        "ɟ": ("d", "ʒ"),
    },
    # Hungarian (hu_HU-imre-medium, CC0): native aː,eː,i,iː,o,oː,u,uː,y,yː + ɲ,ɟ,ʃ,ʒ,v,z,h;
    # adapt Italian ʎ, Arabic q/ɣ, and short a/e -> closest Hungarian short vowels ɒ/ɛ.
    "hu": {
        "ʎ": ("l", "j"),
        "q": ("k",),
        "ɣ": ("ɡ",),
    },
}


def hv_symbols_to_piper_ids(
    symbols: list[str],
    phoneme_id_map: dict[str, list[int]],
    *,
    voice_lang: str | None = None,
) -> list[int]:
    """Convert High Valyrian `SYMBOLS` tokens into Piper VITS interleaved phoneme IDs."""
    lang_key = (voice_lang or "").split("_")[0].split("-")[0].lower()
    lang_map = _VOICE_FALLBACKS.get(lang_key, {})

    expanded: list[str] = []
    for sym in symbols:
        if sym in lang_map:
            mapped = lang_map[sym]
        elif sym in _BASE_MAP:
            mapped = _BASE_MAP[sym]
        else:
            mapped = (sym,)
        for piece in mapped:
            if piece in phoneme_id_map:
                expanded.append(piece)

    bos = phoneme_id_map.get("^", [1])
    eos = phoneme_id_map.get("$", [2])
    pad = phoneme_id_map.get("_", [0])

    ids: list[int] = list(bos) + list(pad)
    for sym in expanded:
        ids.extend(phoneme_id_map[sym])
        ids.extend(pad)
    ids.extend(eos)
    return ids


def synthesize_piper_ipa(
    text: str,
    model_path: Path,
    *,
    config_path: Path | None = None,
    length_scale: float | None = None,
    noise_scale: float | None = None,
    noise_w: float | None = None,
    speaker_id: int | None = None,
) -> tuple[np.ndarray, int]:
    """Synthesize High Valyrian text using a Piper ONNX voice driven by our IPA phonemizer."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "onnxruntime is required for Piper synthesis; run `uv sync --extra piper`"
        ) from exc

    model_path = Path(model_path)
    cfg_path = Path(config_path) if config_path is not None else Path(f"{model_path}.json")
    if not model_path.is_file():
        raise FileNotFoundError(f"Piper ONNX model not found: {model_path}")
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Piper config JSON not found: {cfg_path}")

    cfg = json.loads(cfg_path.read_text("utf-8"))
    sample_rate = int(cfg["audio"]["sample_rate"])
    inf = cfg.get("inference", {})
    n_scale = float(inf.get("noise_scale", 0.667) if noise_scale is None else noise_scale)
    l_scale = float(inf.get("length_scale", 1.0) if length_scale is None else length_scale)
    nw_scale = float(inf.get("noise_w", 0.8) if noise_w is None else noise_w)

    voice_lang = (cfg.get("language") or {}).get("code") or (cfg.get("espeak") or {}).get("voice")
    symbols = tokenizer.text_to_symbols(text, prosody=True)
    if not symbols:
        raise ValueError("input text produced no High Valyrian phoneme symbols")
    ids = hv_symbols_to_piper_ids(symbols, cfg["phoneme_id_map"], voice_lang=voice_lang)

    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inputs: dict[str, np.ndarray] = {
        "input": np.array([ids], dtype=np.int64),
        "input_lengths": np.array([len(ids)], dtype=np.int64),
        "scales": np.array([n_scale, l_scale, nw_scale], dtype=np.float32),
    }
    input_names = {i.name for i in sess.get_inputs()}
    if "sid" in input_names:
        inputs["sid"] = np.array([0 if speaker_id is None else speaker_id], dtype=np.int64)

    wav = np.asarray(sess.run(None, inputs)[0], dtype=np.float32).squeeze()
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 0.99:
        wav = wav * (0.95 / peak)
    return wav.astype(np.float32), sample_rate
