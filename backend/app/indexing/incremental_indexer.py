from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Iterable

from ..rag.chroma_store import ChromaStore
from ..rag.embedder import Embedder
from ..rag.retriever import VectorCache
from .file_hashing import md5_bytes
from .manifest import Manifest


class IncrementalIndexer:
    def __init__(
        self,
        chroma_persist_dir: str,
        collection_name: str,
        manifest_path: str,
        embedder: Embedder,
    ) -> None:
        self._store = ChromaStore(persist_dir=chroma_persist_dir, collection_name=collection_name)
        self._manifest = Manifest(manifest_path)
        self._embedder = embedder
        self.vector_cache = VectorCache()

        self._manifest.load()
        self._reload_cache_from_chroma()

    async def index_path(self, repo_path: str) -> list[str]:
        root = Path(repo_path)
        if not root.exists():
            return []

        files = [p for p in _iter_files(root) if _is_code_file(p)]
        updated_ids: list[str] = []

        for path in files:
            rel = str(path.relative_to(root)).replace("\\", "/")
            content = await asyncio.to_thread(path.read_bytes)
            digest = md5_bytes(content)

            entry = self._manifest.get(rel)
            if entry is not None and entry.md5 == digest:
                continue

            old_ids = entry.vector_ids if entry is not None else []
            if old_ids:
                self._store.delete(old_ids)

            text = _decode_bytes(content)
            vector_id = f"{rel}:{digest}"
            embedding = await self._embedder.embed_text(text)

            self._store.upsert(
                ids=[vector_id],
                embeddings=[embedding],
                documents=[text],
                metadatas=[{"path": rel, "md5": digest}],
            )

            self._manifest.upsert(rel, digest, [vector_id])
            updated_ids.append(vector_id)

        self._manifest.save()
        self._reload_cache_from_chroma()
        return updated_ids

    def _reload_cache_from_chroma(self) -> None:
        dump = self._store.get_all()
        self.vector_cache.load_from_chroma(dump)


def _iter_files(root: Path) -> Iterable[Path]:
    ignore_dirs = {".git", ".venv", "venv", "__pycache__", ".mypy_cache", ".pytest_cache", "data"}

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in ignore_dirs]
        for name in filenames:
            yield Path(dirpath) / name


def _is_code_file(path: Path) -> bool:
    ext = path.suffix.lower()
    return ext in {
        ".py",
        ".js",
        ".ts",
        ".tsx",
        ".java",
        ".go",
        ".rs",
        ".cpp",
        ".c",
        ".h",
        ".hpp",
        ".cs",
        ".php",
        ".rb",
        ".md",
        ".yaml",
        ".yml",
        ".toml",
        ".json",
    }


def _decode_bytes(data: bytes) -> str:
    return data.decode("utf-8", errors="ignore")
