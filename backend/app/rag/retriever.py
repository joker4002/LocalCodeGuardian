from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import numpy as np

from .embedder import Embedder


@dataclass
class CachedVector:
    vector_id: str
    embedding: np.ndarray
    metadata: dict[str, Any]
    document: str


class VectorCache:
    def __init__(self) -> None:
        self._items: list[CachedVector] = []
        self._id_to_index: dict[str, int] = {}

    @property
    def items(self) -> list[CachedVector]:
        return self._items

    def upsert(
        self,
        vector_id: str,
        embedding: list[float],
        metadata: dict[str, Any],
        document: str,
    ) -> None:
        emb = np.asarray(embedding, dtype=np.float32)

        if vector_id in self._id_to_index:
            idx = self._id_to_index[vector_id]
            self._items[idx] = CachedVector(
                vector_id=vector_id,
                embedding=emb,
                metadata=metadata,
                document=document,
            )
            return

        self._id_to_index[vector_id] = len(self._items)
        self._items.append(
            CachedVector(
                vector_id=vector_id,
                embedding=emb,
                metadata=metadata,
                document=document,
            )
        )

    def load_from_chroma(self, chroma_dump: dict[str, Any]) -> None:
        ids = chroma_dump.get("ids") or []
        embeddings = chroma_dump.get("embeddings") or []
        metadatas = chroma_dump.get("metadatas") or []
        documents = chroma_dump.get("documents") or []

        self._items = []
        self._id_to_index = {}

        for i, vector_id in enumerate(ids):
            embedding = embeddings[i]
            metadata = metadatas[i] or {}
            document = documents[i] or ""
            self.upsert(
                vector_id=str(vector_id),
                embedding=embedding,
                metadata=dict(metadata),
                document=str(document),
            )


class InMemoryRetriever:
    def __init__(self, cache: VectorCache, embedder: Embedder) -> None:
        self._cache = cache
        self._embedder = embedder

    async def search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        if not self._cache.items:
            return []

        q = np.asarray(await self._embedder.embed_text(query), dtype=np.float32)

        embeddings = np.stack([it.embedding for it in self._cache.items], axis=0)
        scores = await asyncio.to_thread(_cosine_scores, embeddings, q)

        idxs = np.argsort(-scores)[: max(1, int(top_k))]
        results: list[dict[str, Any]] = []
        for idx in idxs:
            item = self._cache.items[int(idx)]
            results.append(
                {
                    "vector_id": item.vector_id,
                    "score": float(scores[int(idx)]),
                    "path": item.metadata.get("path"),
                    "content": item.document,
                    "metadata": item.metadata,
                }
            )
        return results


def _cosine_scores(embeddings: np.ndarray, query: np.ndarray) -> np.ndarray:
    denom = (np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query) + 1e-12)
    return (embeddings @ query) / denom
