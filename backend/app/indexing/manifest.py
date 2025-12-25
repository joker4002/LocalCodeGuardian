from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ManifestEntry:
    path: str
    md5: str
    vector_ids: list[str]


class Manifest:
    def __init__(self, manifest_path: str) -> None:
        self._path = Path(manifest_path)
        self._data: dict[str, ManifestEntry] = {}

    def load(self) -> None:
        if not self._path.exists():
            self._data = {}
            return

        raw = json.loads(self._path.read_text(encoding="utf-8"))
        entries: dict[str, ManifestEntry] = {}
        for file_path, obj in (raw.get("files") or {}).items():
            entries[file_path] = ManifestEntry(
                path=file_path,
                md5=str(obj.get("md5", "")),
                vector_ids=[str(x) for x in (obj.get("vector_ids") or [])],
            )
        self._data = entries

    def save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        raw = {
            "files": {
                k: {"md5": v.md5, "vector_ids": v.vector_ids}
                for k, v in self._data.items()
            }
        }
        self._path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")

    def get(self, file_path: str) -> ManifestEntry | None:
        return self._data.get(file_path)

    def upsert(self, file_path: str, md5: str, vector_ids: list[str]) -> None:
        self._data[file_path] = ManifestEntry(path=file_path, md5=md5, vector_ids=vector_ids)

    def remove(self, file_path: str) -> None:
        if file_path in self._data:
            del self._data[file_path]
