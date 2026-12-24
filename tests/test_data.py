import json

import pytest

from hv_speech.data.manifest import load, validate
from hv_speech.data.stats import stats


def codes(path, **kwargs):
    return {(i.level, i.code) for i in validate(path, **kwargs)[1]}


def test_clean_manifest_round_trips(make_manifest):
    path = make_manifest(("Valar morghūlis.", {}), ("Issa daor!", {"split": "test"}))
    assert codes(path, speaker_disjoint=True) == set()
    assert [r.normalized_text for r in load(path)] == ["valar morghūlis.", "issa daor!"]


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"synthetic": True, "split": "test"}, ("error", "synthetic_eval")),
        ({"consent_status": "pending"}, ("error", "consent")),
        ({"consent_status": "withdrawn"}, ("error", "consent")),
        ({"normalized_text": "valar morghulis."}, ("error", "normalization")),
        ({"phonemes": "valar"}, ("warning", "phonemes")),
        ({"phonemes": "wat"}, ("error", "text")),
        ({"raw_text": "valar 3"}, ("error", "text")),
        ({"sample_rate": 22_050}, ("error", "sample_rate")),
        ({"duration": 2.0}, ("error", "duration")),
        ({"checksum": "sha256:" + "0" * 64}, ("error", "checksum")),
        ({"audio_path": "audio/gone.flac"}, ("error", "audio_missing")),
    ],
)
def test_bad_rows_are_reported(make_manifest, overrides, expected):
    assert expected in codes(make_manifest(("Valar morghūlis.", overrides)))


def test_same_sentence_in_two_splits_is_a_leak_even_without_macrons(make_manifest):
    path = make_manifest(
        ("Valar morghūlis.", {}), ("valar morghulis", {"split": "test"}), ("issa", {})
    )
    assert codes(path) == {("error", "text_leak")}


@pytest.mark.parametrize("other", ["Issa daor", "Issa-daor!", "issa...daor", "íssa, daor"])
def test_punctuation_and_stress_marks_do_not_hide_a_leak(make_manifest, other):
    path = make_manifest(("Issa—daor", {}), (other, {"split": "test"}))
    assert ("error", "text_leak") in codes(path)


def test_sources_must_be_registered_and_allow_training(make_manifest):
    sources = {"original-recordings": {"training": "yes"}, "wiki": {"training": "no"}}
    path = make_manifest(("issa", {}), ("daor", {"source": "wiki"}), ("valar", {"source": "x"}))
    found = [(i.code, i.where) for i in validate(path, sources=sources)[1]]
    assert found == [("source", "utt-1"), ("source", "utt-2")]


def test_language_decides_what_is_required(make_manifest):
    english = {"language": "english", "raw_text": "What?", "normalized_text": "what"}
    assert codes(make_manifest(("issa", english | {"phonemes": None}))) == set()
    assert codes(make_manifest(("issa", {"phonemes": None}))) == {("error", "schema")}
    assert codes(make_manifest(("issa", {"language": "High Valyrian"}))) == {("error", "schema")}
    hungarian = {
        "language": "hungarian",
        "raw_text": "Szia!",
        "normalized_text": "szia!",
        "phonemes": "ˈsiɒ!",
    }
    assert codes(make_manifest(("issa", hungarian))) == set()
    assert codes(make_manifest(("issa", hungarian | {"phonemes": "bad$"}))) == {("error", "text")}


def test_speaker_overlap_depends_on_the_claim(make_manifest):
    same = {"speaker_id": "one"}
    path = make_manifest(("issa", same), ("daor", same | {"split": "test"}))
    assert codes(path) == {("warning", "speaker_leak")}
    assert codes(path, speaker_disjoint=True) == {("error", "speaker_leak")}


def test_duplicate_ids_and_audio(make_manifest):
    path = make_manifest(("issa", {}), ("daor", {"split": "test"}))
    first, second = map(json.loads, path.read_text().splitlines())
    second |= {"utterance_id": first["utterance_id"]}
    second |= {k: first[k] for k in ("checksum", "audio_path")}
    path.write_text(json.dumps(first) + "\n" + json.dumps(second) + "\n")
    assert codes(path) == {("error", "duplicate_id"), ("error", "duplicate_audio")}


@pytest.mark.parametrize("bad", ["../escape.wav", "/etc/passwd", "a\\b.wav"])
def test_audio_path_must_stay_inside_the_dataset(make_manifest, bad):
    path = make_manifest(("issa", {}))
    path.write_text(json.dumps(json.loads(path.read_text()) | {"audio_path": bad}))
    assert codes(path) == {("error", "schema")}


def test_malformed_and_empty_manifests(tmp_path):
    path = tmp_path / "m.jsonl"
    path.write_text('{"utterance_id": "x"}\nnot json\n')
    assert len(validate(path)[1]) == 2
    with pytest.raises(ValueError, match="line 1"):
        load(path)
    path.write_text("")
    assert codes(path) == {("error", "empty")}


def test_stats(make_manifest):
    path = make_manifest(
        ("Valar morghūlis.", {}), ("Issa daor!", {"split": "test"}), ("issa", {"synthetic": True})
    )
    s = stats(load(path))
    assert (s["utterances"], s["speakers"], s["words"]) == (3, 3, 5)
    assert s["minutes"] == pytest.approx(3 / 60, abs=1e-3)
    assert s["human_minutes"] == pytest.approx(2 / 60, abs=1e-3)
    assert s["phonemes"]["long_vowels"]["u"] == 1
    assert "aː" in s["phonemes"]["missing_long_vowels"]
    assert "q" in s["phonemes"]["missing_native"] and "a" not in s["phonemes"]["missing_native"]
