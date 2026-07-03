"""Dataset manifests.

A manifest is a JSON-lines file where each line describes one audio clip. This
keeps datasets self-describing and easy to shard, without pulling in a heavy
metadata format.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from sonobase._typing import PathLike


@dataclass
class ManifestEntry:
    """One row of a manifest: a clip path plus optional metadata."""

    path: str
    label: str | None = None
    duration: float | None = None
    extra: dict = field(default_factory=dict)


def _entry_from_dict(obj: dict) -> ManifestEntry:
    known = {"path", "label", "duration"}
    extra = {k: v for k, v in obj.items() if k not in known}
    return ManifestEntry(
        path=obj["path"],
        label=obj.get("label"),
        duration=obj.get("duration"),
        extra=extra,
    )


def read_manifest(path: PathLike) -> list[ManifestEntry]:
    """Read a JSON-lines manifest into a list of :class:`ManifestEntry`."""
    entries: list[ManifestEntry] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            entries.append(_entry_from_dict(json.loads(line)))
    return entries


def write_manifest(path: PathLike, entries: list[ManifestEntry]) -> None:
    """Write entries to ``path`` as JSON lines, flattening ``extra``."""
    with open(path, "w", encoding="utf-8") as fh:
        for entry in entries:
            row: dict[str, object] = {"path": entry.path}
            if entry.label is not None:
                row["label"] = entry.label
            if entry.duration is not None:
                row["duration"] = entry.duration
            row.update(entry.extra)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_manifest_from_dir(
    root: PathLike,
    pattern: str = "*.wav",
    *,
    label_from_parent: bool = False,
) -> list[ManifestEntry]:
    """Scan ``root`` for files matching ``pattern`` and build a manifest.

    Paths are stored relative to ``root``. With ``label_from_parent`` the
    immediate parent directory name is used as the clip label (a common layout
    for sound-event datasets).
    """
    root = Path(root)
    entries: list[ManifestEntry] = []
    for file in sorted(root.rglob(pattern)):
        label = file.parent.name if label_from_parent else None
        entries.append(ManifestEntry(path=str(file.relative_to(root)), label=label))
    return entries


__all__ = [
    "ManifestEntry",
    "build_manifest_from_dir",
    "read_manifest",
    "write_manifest",
]
