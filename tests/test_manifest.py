import numpy as np

from sonobase.data.manifest import (
    ManifestEntry,
    build_manifest_from_dir,
    read_manifest,
    write_manifest,
)
from sonobase.utils.io import write_wav


def test_manifest_round_trip(tmp_path):
    entries = [
        ManifestEntry(path="a.wav", label="dog", duration=1.0),
        ManifestEntry(path="b.wav", label="cat", extra={"fold": 2}),
    ]
    out = tmp_path / "train.jsonl"
    write_manifest(out, entries)
    loaded = read_manifest(out)
    assert [e.path for e in loaded] == ["a.wav", "b.wav"]
    assert loaded[0].label == "dog"
    assert loaded[1].extra["fold"] == 2


def test_manifest_skips_blank_lines(tmp_path):
    out = tmp_path / "m.jsonl"
    out.write_text('{"path": "x.wav"}\n\n{"path": "y.wav"}\n', encoding="utf-8")
    assert len(read_manifest(out)) == 2


def test_build_manifest_from_dir(tmp_path):
    sig = np.zeros(1000, dtype=np.float32)
    (tmp_path / "dog").mkdir()
    (tmp_path / "cat").mkdir()
    write_wav(tmp_path / "dog" / "1.wav", sig, 16000)
    write_wav(tmp_path / "cat" / "1.wav", sig, 16000)
    entries = build_manifest_from_dir(tmp_path, label_from_parent=True)
    labels = sorted(e.label for e in entries)
    assert labels == ["cat", "dog"]
    assert all(not e.path.startswith("/") for e in entries)
