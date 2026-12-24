import builtins
import hashlib
import io
import json
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from conftest import tone

from hv_speech.data.fetch import fetch
from hv_speech.data.manifest import load, validate
from hv_speech.data.prepare import (
    convert_to_wav,
    merge_manifests,
    prepare_manifest,
    read_parquet_records,
)


def _wav_bytes(samples: np.ndarray, rate: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, samples, rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _start_mock_hf_server(tree_entries: list[dict], files: dict[str, bytes]):
    hits: dict[str, int] = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            hits[self.path] = hits.get(self.path, 0) + 1
            if self.path == "/api/datasets/org/demo/tree/main/data":
                body = json.dumps(tree_entries).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            prefix = "/datasets/org/demo/resolve/main/"
            if self.path.startswith(prefix):
                rel = self.path[len(prefix) :]
                if rel in files:
                    data = files[rel]
                    range_hdr = self.headers.get("Range")
                    if range_hdr and range_hdr.startswith("bytes="):
                        start_s, _, end_s = range_hdr[6:].partition("-")
                        start = int(start_s)
                        end = int(end_s) if end_s else len(data) - 1
                        chunk = data[start : end + 1]
                        self.send_response(206)
                        self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                        self.send_header("Content-Length", str(len(chunk)))
                        self.end_headers()
                        self.wfile.write(chunk)
                        return
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_port}", hits


def test_fetch_hf_shards_resume_verify_and_max_shards(tmp_path):
    s0 = b"A" * 4096
    s1 = b"B" * 3072
    s2 = b"C" * 2048
    files = {
        "data/train-00000.parquet": s0,
        "data/train-00001.parquet": s1,
        "data/train-00002.parquet": s2,
    }
    tree = [
        {"type": "file", "path": "data/README.md", "size": 10},
        {
            "type": "file",
            "path": "data/train-00002.parquet",
            "size": len(s2),
            "lfs": {"oid": hashlib.sha256(s2).hexdigest(), "size": len(s2)},
        },
        {
            "type": "file",
            "path": "data/train-00000.parquet",
            "size": len(s0),
            "lfs": {"oid": hashlib.sha256(s0).hexdigest(), "size": len(s0)},
        },
        {
            "type": "file",
            "path": "data/train-00001.parquet",
            "size": len(s1),
            "lfs": {"oid": hashlib.sha256(s1).hexdigest(), "size": len(s1)},
        },
    ]
    server, base, hits = _start_mock_hf_server(tree, files)
    try:
        out = tmp_path / "raw"
        shard_dir = out / "demo-src"
        shard_dir.mkdir(parents=True)
        # Pre-seed a partial download of shard 0 to exercise curl resume.
        (shard_dir / "train-00000.parquet.part").write_bytes(s0[:1500])

        corpus = {"hf_repo": "org/demo", "hf_subdir": "data", "source": "demo-src"}
        result = fetch(corpus, out, max_shards=2, api_base=base)
        assert result == shard_dir
        assert (shard_dir / "train-00000.parquet").read_bytes() == s0
        assert (shard_dir / "train-00001.parquet").read_bytes() == s1
        assert not (shard_dir / "train-00002.parquet").exists()
        assert not list(shard_dir.glob("*.part"))

        # Second call skips already-downloaded shards.
        before = dict(hits)
        fetch(corpus, out, max_shards=2, api_base=base)
        assert (
            hits["/datasets/org/demo/resolve/main/data/train-00000.parquet"]
            == before["/datasets/org/demo/resolve/main/data/train-00000.parquet"]
        )
        assert (
            hits["/datasets/org/demo/resolve/main/data/train-00001.parquet"]
            == before["/datasets/org/demo/resolve/main/data/train-00001.parquet"]
        )

        # Bad sha256 fails verification and never renames .part.
        tree[1]["lfs"]["oid"] = "0" * 64
        with pytest.raises(ValueError, match="sha256"):
            fetch(corpus, out, max_shards=3, api_base=base)
        assert not (shard_dir / "train-00002.parquet").exists()
        (shard_dir / "train-00002.parquet.part").unlink()

        # Bad byte size fails verification.
        tree[1]["lfs"] = {"oid": hashlib.sha256(s2).hexdigest(), "size": len(s2) - 1}
        tree[1]["size"] = len(s2) - 1
        with pytest.raises(ValueError, match="bytes"):
            fetch(corpus, out, max_shards=3, api_base=base)
        assert not (shard_dir / "train-00002.parquet").exists()
    finally:
        server.shutdown()
        server.server_close()


def test_convert_to_wav_fast_path_and_ffmpeg_resample(tmp_path):
    mono_22k = tone(seconds=0.8, rate=22_050, hz=300.0, seed=1)
    stereo_22k = np.stack([mono_22k, mono_22k * 0.5], axis=1)
    dst_fast = tmp_path / "fast.wav"
    convert_to_wav(_wav_bytes(stereo_22k, 22_050), dst_fast, sample_rate=22_050)
    info = sf.info(dst_fast)
    assert (info.samplerate, info.channels, info.subtype) == (22_050, 1, "PCM_16")

    wav_16k = _wav_bytes(tone(seconds=0.8, rate=16_000, hz=250.0, seed=2), 16_000)
    dst_sub = tmp_path / "resampled"
    dst_resamp = dst_sub / "out.wav"
    convert_to_wav(wav_16k, dst_resamp, sample_rate=22_050, src_suffix=".wav")
    info2 = sf.info(dst_resamp)
    assert (info2.samplerate, info2.channels, info2.subtype) == (22_050, 1, "PCM_16")
    # Temporary input file inside dst.parent must be cleaned up.
    assert [p.name for p in dst_sub.iterdir()] == ["out.wav"]


def test_read_parquet_records_missing_pyarrow_and_mocked(tmp_path, monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pyarrow" or name.startswith("pyarrow."):
            raise ModuleNotFoundError("No module named 'pyarrow'", name="pyarrow")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="uv sync --extra tts-data"):
        list(read_parquet_records(tmp_path))

    monkeypatch.undo()

    # Mock pyarrow.parquet to verify column auto-detection, audio extraction, and max_rows.
    sample_audio = _wav_bytes(tone(seconds=0.6, rate=16_000, seed=3), 16_000)
    shard = tmp_path / "train-00000.parquet"
    shard.write_bytes(b"mock")

    class FakeBatch:
        def __init__(self, rows):
            self._rows = rows

        def to_pylist(self):
            return self._rows

    class FakeParquetFile:
        def __init__(self, path):
            self.schema_arrow = types.SimpleNamespace(names=["transcript", "audio", "spk"])

        def iter_batches(self, batch_size=256, columns=None):
            yield FakeBatch(
                [
                    {
                        "transcript": "Szia",
                        "audio": {"bytes": sample_audio, "path": "a.flac"},
                        "spk": "speaker-1",
                    },
                    {
                        "transcript": "Világ",
                        "audio": {"bytes": sample_audio, "path": "b.wav"},
                        "spk": None,
                    },
                ]
            )

    fake_pq = types.ModuleType("pyarrow.parquet")
    fake_pq.ParquetFile = FakeParquetFile
    fake_pa = types.ModuleType("pyarrow")
    fake_pa.parquet = fake_pq
    monkeypatch.setitem(sys.modules, "pyarrow", fake_pa)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", fake_pq)

    recs = list(read_parquet_records(tmp_path, speaker_col="spk", default_speaker="spk0"))
    assert len(recs) == 2
    assert recs[0]["utterance_id"] == "train-00000_000000"
    assert recs[0]["text"] == "Szia"
    assert recs[0]["audio_suffix"] == ".flac"
    assert recs[0]["speaker_id"] == "speaker-1"
    assert recs[1]["speaker_id"] == "spk0"

    limited = list(read_parquet_records(tmp_path, max_rows=1))
    assert len(limited) == 1


def test_prepare_manifest_filters_splits_and_validates(tmp_path):
    sources = json.loads(Path("datasets/sources.json").read_text("utf-8"))
    wav_dir = tmp_path / "in_wavs"
    wav_dir.mkdir()

    def make_file(name: str, samples: np.ndarray, rate: int = 16_000) -> Path:
        p = wav_dir / name
        sf.write(p, samples, rate, subtype="PCM_16")
        return p

    # Valid utterances (16 kHz inputs to verify resampling to 22,050 Hz).
    dup_samples = tone(seconds=1.0, rate=16_000, hz=220.0, seed=10)
    records = [
        {
            "utterance_id": f"ok-{i}",
            "text": txt,
            "audio_bytes": _wav_bytes(tone(1.0, 16_000, 200 + 15 * i, seed=i), 16_000),
            "speaker_id": "hu-0",
        }
        for i, txt in enumerate(
            [
                "Szia világ!",
                "szia vilag",  # Same leak key as ok-0: must land in the same split
                "Jó reggelt",
                "Köszönöm szépen",
                "Minden rendben",
                "Alma körte",
                "Tenger és ég",
                "Hosszú út",
            ]
        )
    ]
    # Filtered cases: too short, too long, silent, phonemizer error, duplicate audio.
    records.extend(
        [
            {
                "utterance_id": "short",
                "text": "Rövid",
                "audio_path": make_file("short.wav", tone(0.2, 16_000, pause=0.02, seed=50)),
            },
            {
                "utterance_id": "long",
                "text": "Túl hosszú",
                "audio_path": make_file("long.wav", tone(2.0, 16_000, seed=51)),
            },
            {
                "utterance_id": "silent",
                "text": "Csend",
                "audio_path": make_file("silent.wav", np.zeros(16_000, dtype="float32")),
            },
            {
                "utterance_id": "bad-g2p",
                "text": "BAD_TOKEN",
                "audio_path": make_file("bad.wav", tone(1.0, 16_000, hz=330.0, seed=52)),
            },
            {
                "utterance_id": "too-dense",
                "text": "DENSE_TOKEN",
                "audio_path": make_file("dense.wav", tone(0.6, 16_000, hz=340.0, seed=53)),
            },
            {
                "utterance_id": "dup-a",
                "text": "Egyedi szöveg",
                "audio_bytes": _wav_bytes(dup_samples, 16_000),
            },
            {
                "utterance_id": "dup-b",
                "text": "Másik szöveg",
                "audio_bytes": _wav_bytes(dup_samples, 16_000),
            },
        ]
    )

    def phonemize_hu(text: str) -> str:
        if "BAD_TOKEN" in text:
            raise ValueError("unsupported token")
        if "DENSE_TOKEN" in text:
            return "a" * 200  # 200 phonemes in 0.6 s (~51 mel frames) cannot align
        return "ˈsiɒ"

    out_dir = tmp_path / "prepared"
    manifest_path, summary = prepare_manifest(
        records,
        out_dir,
        language="hungarian",
        source="css10-hungarian",
        license="CC0-1.0",
        phonemize_fn=phonemize_hu,
        sample_rate=22_050,
        min_duration=0.5,
        max_duration=1.5,
        val_fraction=0.35,
        seed=42,
    )

    assert summary["kept"] == 9  # 8 ok-* + dup-a
    assert summary["skipped"]["too_short"] == 1
    assert summary["skipped"]["too_long"] == 1
    assert summary["skipped"]["silent"] == 1
    assert summary["skipped"]["phonemize_error"] == 1
    assert summary["skipped"]["unalignable"] == 1
    assert summary["skipped"]["duplicate_audio"] == 1

    # Rejected WAVs must not be left on disk.
    for rejected in (
        "short.wav",
        "long.wav",
        "silent.wav",
        "bad-g2p.wav",
        "too-dense.wav",
        "dup-b.wav",
    ):
        assert not (out_dir / "wav" / rejected).exists()

    rows, issues = validate(manifest_path, check_audio=True, sources=sources)
    assert len(rows) == 9
    assert [i for i in issues if i.level == "error"] == []
    assert all(r.sample_rate == 22_050 for r in rows)

    by_id = {r.utterance_id: r for r in rows}
    assert by_id["ok-0"].split == by_id["ok-1"].split
    assert summary["train"] > 0 and summary["validation"] > 0

    # Single unique sentence stays in train regardless of val_fraction.
    single_dir = tmp_path / "single"
    single_manifest, single_summary = prepare_manifest(
        [
            {
                "utterance_id": "s0",
                "text": "Egy",
                "audio_bytes": _wav_bytes(tone(1.0, 22_050, seed=1), 22_050),
            },
            {
                "utterance_id": "s1",
                "text": "egy!",
                "audio_bytes": _wav_bytes(tone(1.0, 22_050, seed=2), 22_050),
            },
        ],
        single_dir,
        language="hungarian",
        source="css10-hungarian",
        license="CC0-1.0",
        phonemize_fn=phonemize_hu,
        val_fraction=0.99,
        seed=0,
    )
    assert single_summary["train"] == 2 and single_summary["validation"] == 0
    assert [
        i
        for i in validate(single_manifest, check_audio=True, sources=sources)[1]
        if i.level == "error"
    ] == []


def test_merge_manifests_rebase_dedup_and_cap(tmp_path):
    sources = json.loads(Path("datasets/sources.json").read_text("utf-8"))
    hu_records = [
        {
            "utterance_id": f"utt-{i}",
            "text": f"Magyar mondat {chr(65 + i)}",
            "audio_bytes": _wav_bytes(tone(1.0, 22_050, 200 + 20 * i, seed=i), 22_050),
            "speaker_id": "hu-0",
        }
        for i in range(6)
    ]
    ar_records = [
        {
            "utterance_id": f"utt-{i}",
            "text": f"Arabic sentence {chr(65 + i)}",
            "audio_bytes": _wav_bytes(tone(1.0, 22_050, 300 + 20 * i, seed=100 + i), 22_050),
            "speaker_id": "ar-0",
        }
        for i in range(6)
    ]
    hu_manifest, _ = prepare_manifest(
        hu_records,
        tmp_path / "hu",
        language="hungarian",
        source="css10-hungarian",
        license="CC0-1.0",
        phonemize_fn=lambda _: "ˈsiɒ",
        val_fraction=0.35,
        seed=1,
    )
    ar_manifest, _ = prepare_manifest(
        ar_records,
        tmp_path / "ar",
        language="arabic",
        source="clartts",
        license="CC-BY-4.0",
        phonemize_fn=lambda _: "qaːl",
        val_fraction=0.35,
        seed=1,
    )

    merged = merge_manifests([hu_manifest, ar_manifest], tmp_path / "merged.jsonl")
    rows, issues = validate(merged, check_audio=True, sources=sources)
    assert len(rows) == 12
    assert [i for i in issues if i.level == "error"] == []
    assert all(r.audio_path.startswith(("hu/wav/", "ar/wav/")) for r in rows)
    assert any(r.utterance_id.startswith("clartts_utt-") for r in rows)

    # Cap train split to 2.5 seconds per source deterministically; validation stays intact.
    cap = 2.5 / 3600
    capped_a = merge_manifests(
        [hu_manifest, ar_manifest], tmp_path / "capped_a.jsonl", max_hours_per_source=cap, seed=7
    )
    capped_b = merge_manifests(
        [hu_manifest, ar_manifest], tmp_path / "capped_b.jsonl", max_hours_per_source=cap, seed=7
    )
    rows_a = load(capped_a)
    rows_b = load(capped_b)
    assert [r.utterance_id for r in rows_a] == [r.utterance_id for r in rows_b]

    for src in ("css10-hungarian", "clartts"):
        train_dur = sum(r.duration for r in rows_a if r.source == src and r.split == "train")
        assert train_dur <= 2.5 + 1e-6
    orig_val = sum(r.split == "validation" for r in rows)
    assert sum(r.split == "validation" for r in rows_a) == orig_val

    # Output path that would require '..' in audio_path raises ValueError.
    with pytest.raises(ValueError, match="escapes"):
        merge_manifests([hu_manifest], tmp_path / "elsewhere" / "merged.jsonl")


def test_read_table_records_handles_tsv_and_pipe_metadata(tmp_path):
    from hv_speech.data.prepare import read_table_records

    # 1. TSV with header + clips/ directory (Italian MDC style).
    tsv_dir = tmp_path / "mdc"
    (tsv_dir / "clips").mkdir(parents=True)
    clip = tsv_dir / "clips" / "c01.wav"
    sf.write(clip, tone(0.8, 22_050, seed=1), 22_050)
    (tsv_dir / "validated.tsv").write_text(
        "path\tsentence\tspeaker_id\nc01.wav\tCiao famiglia!\tit_f0\n", encoding="utf-8"
    )
    recs = list(read_table_records(tsv_dir))
    assert len(recs) == 1
    assert recs[0]["utterance_id"] == "c01"
    assert recs[0]["text"] == "Ciao famiglia!"
    assert recs[0]["audio_path"] == clip
    assert recs[0]["speaker_id"] == "it_f0"

    # 2. Headerless pipe-delimited id|text + wav/ directory (Talrómur / LJSpeech style).
    pipe_dir = tmp_path / "tal"
    (pipe_dir / "wav").mkdir(parents=True)
    w = pipe_dir / "wav" / "is01.wav"
    sf.write(w, tone(0.8, 22_050, seed=2), 22_050)
    (pipe_dir / "metadata.csv").write_text("is01|Hrafn og saga.\n", encoding="utf-8")
    recs2 = list(read_table_records(pipe_dir, default_speaker="is_a"))
    assert len(recs2) == 1
    assert recs2[0]["audio_path"] == w
    assert recs2[0]["speaker_id"] == "is_a"
