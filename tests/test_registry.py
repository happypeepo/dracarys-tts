import json
from pathlib import Path


def test_every_source_is_fully_described():
    sources = json.loads(Path("datasets/sources.json").read_text("utf-8"))
    fields = set(sources["original-recordings"])
    for name, s in sources.items():
        assert set(s) == fields, name
        assert {s["training"], s["redistribution"], s["commercial"]} <= {"yes", "no", "unclear"}
        # Nothing may be marked usable for a model without a clear right to train on it.
        assert s["training"] == "yes" or not any(s["suitability"].values()), name
