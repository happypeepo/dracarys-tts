"""Explicit, resumable downloads of the reference corpora. Nothing downloads as a side effect."""

import hashlib
import json
import shutil
import subprocess
import tomllib
import urllib.parse
import urllib.request
from pathlib import Path


def corpora(registry: Path) -> dict[str, dict]:
    return tomllib.loads(registry.read_text("utf-8"))


def _entry_size(entry: dict) -> int:
    lfs = entry.get("lfs")
    if isinstance(lfs, dict) and "size" in lfs:
        return int(lfs["size"])
    return int(entry["size"])


def _fetch_hf_shards(
    corpus: dict,
    directory: Path,
    *,
    max_shards: int | None = None,
    api_base: str = "https://huggingface.co",
) -> Path:
    base = api_base.rstrip("/")
    repo = corpus["hf_repo"].strip("/")
    subdir = corpus.get("hf_subdir", "").strip("/")
    tree_url = f"{base}/api/datasets/{repo}/tree/main"
    if subdir:
        tree_url = f"{tree_url}/{subdir}"

    with urllib.request.urlopen(tree_url, timeout=30) as resp:
        entries = json.loads(resp.read().decode("utf-8"))

    shards = sorted(
        (
            e
            for e in entries
            if e.get("type", "file") != "directory" and str(e.get("path", "")).endswith(".parquet")
        ),
        key=lambda e: e["path"],
    )
    if max_shards is not None:
        shards = shards[:max_shards]
    if not shards:
        raise ValueError(f"no .parquet shards found at {tree_url}")

    corpus_subdir = Path(corpus.get("source") or repo.rsplit("/", 1)[-1]).name
    target_dir = directory / corpus_subdir
    target_dir.mkdir(parents=True, exist_ok=True)

    pending = [e for e in shards if not (target_dir / Path(e["path"]).name).exists()]
    if pending:
        total = sum(_entry_size(e) for e in pending)
        have = sum(
            part.stat().st_size
            for e in pending
            if (part := target_dir / (Path(e["path"]).name + ".part")).exists()
        )
        needed = 2.5 * total - have
        if shutil.disk_usage(target_dir).free < needed:
            raise OSError(f"need about {needed / 1e9:.1f} GB free in {target_dir}")

    for entry in pending:
        filename = Path(entry["path"]).name
        target = target_dir / filename
        partial = target.with_name(target.name + ".part")
        encoded_path = urllib.parse.quote(entry["path"], safe="/")
        url = f"{base}/datasets/{repo}/resolve/main/{encoded_path}"
        subprocess.run(
            ["curl", "--fail", "--location", "--continue-at", "-", "--output", partial, url],
            check=True,
        )
        expected_size = _entry_size(entry)
        size = partial.stat().st_size
        if size != expected_size:
            raise ValueError(f"{partial} has {size} bytes, expected {expected_size}")
        lfs = entry.get("lfs")
        oid = lfs.get("oid") if isinstance(lfs, dict) else None
        if oid:
            with partial.open("rb") as f:
                actual = hashlib.file_digest(f, "sha256").hexdigest()
            if actual != oid:
                raise ValueError(f"{partial} has sha256 {actual}, expected {oid}: delete it")
        partial.rename(target)

    return target_dir


def fetch(
    corpus: dict,
    directory: Path,
    *,
    max_shards: int | None = None,
    api_base: str = "https://huggingface.co",
) -> Path:
    """Download with curl, resuming a partial file, and verify it before giving it its name."""
    if "hf_repo" in corpus:
        return _fetch_hf_shards(corpus, directory, max_shards=max_shards, api_base=api_base)
    target = directory / corpus["url"].rsplit("/", 1)[1]
    if target.exists():
        return target
    directory.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    have = partial.stat().st_size if partial.exists() else 0
    # The archive and its unpacked copy exist side by side for a while.
    needed = 2.5 * corpus["bytes"] - have
    if shutil.disk_usage(directory).free < needed:
        raise OSError(f"need about {needed / 1e9:.1f} GB free in {directory}")
    subprocess.run(
        ["curl", "--fail", "--location", "--continue-at", "-", "--output", partial, corpus["url"]],
        check=True,
    )
    size = partial.stat().st_size
    if size != corpus["bytes"]:
        raise ValueError(f"{partial} has {size} bytes, expected {corpus['bytes']}")
    if "md5" in corpus:
        with partial.open("rb") as f:
            actual = hashlib.file_digest(f, "md5").hexdigest()
        if actual != corpus["md5"]:
            raise ValueError(f"{partial} has md5 {actual}, expected {corpus['md5']}: delete it")
    return partial.rename(target)
