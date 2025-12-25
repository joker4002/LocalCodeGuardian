from __future__ import annotations

import asyncio
from typing import Sequence

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


class Embedder:
    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model: SentenceTransformer | None = None

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        model = await self._get_model()
        embeddings = await asyncio.to_thread(
            model.encode,
            list(texts),
            batch_size=16,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        arr = np.asarray(embeddings, dtype=np.float32)
        return arr.tolist()

    async def embed_text(self, text: str) -> list[float]:
        return (await self.embed_texts([text]))[0]

    async def _get_model(self) -> SentenceTransformer:
        if self._model is not None:
            return self._model

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = SentenceTransformer(self._model_name, device=device)
        return self._model
