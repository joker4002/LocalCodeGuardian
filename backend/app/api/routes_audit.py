from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, Field

from ..core.config import AppConfig
from ..inference.gpu_scheduler import build_ollama_options
from ..inference.ollama_client import OllamaClient
from ..analysis.pca import pca_2d
from ..rag.embedder import Embedder
from ..rag.retriever import InMemoryRetriever
from ..indexing.incremental_indexer import IncrementalIndexer


router = APIRouter()


class AuditRequest(BaseModel):
    code: str = Field(min_length=1)
    prompt: str | None = None
    repo_path: str | None = None
    top_k: int = 5


class AuditResponse(BaseModel):
    report: str
    retrieved: list[dict[str, Any]]
    points: list[dict[str, Any]] = []
    timings: dict[str, float] = {}


@router.post("/audit", response_model=AuditResponse)
async def audit(req: AuditRequest) -> AuditResponse:
    config = load_runtime_config()

    embedder = Embedder(model_name=config.embedding_model_name)
    indexer = IncrementalIndexer(
        chroma_persist_dir=config.chroma_persist_dir,
        collection_name=config.chroma_collection,
        manifest_path=config.manifest_path,
        embedder=embedder,
    )

    retrieved: list[dict[str, Any]] = []
    points: list[dict[str, Any]] = []
    updated_ids: list[str] = []
    timings: dict[str, float] = {}

    if req.repo_path:
        t0 = time.perf_counter()
        updated_ids = await indexer.index_path(req.repo_path)
        timings["index_s"] = float(time.perf_counter() - t0)

        t1 = time.perf_counter()
        retriever = InMemoryRetriever(indexer.vector_cache, embedder=embedder)
        retrieved = await retriever.search(req.code, top_k=req.top_k)
        timings["retrieve_s"] = float(time.perf_counter() - t1)

        embeddings = [it.embedding.tolist() for it in indexer.vector_cache.items]
        coords = pca_2d(embeddings)
        for i, item in enumerate(indexer.vector_cache.items):
            x, y = coords[i]
            path = item.metadata.get("path")
            points.append(
                {
                    "vector_id": item.vector_id,
                    "x": float(x),
                    "y": float(y),
                    "path": path,
                    "is_new": item.vector_id in set(updated_ids),
                }
            )

    context_block = _format_context(retrieved)
    user_prompt = (req.prompt or "").strip()

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": "You are a strict, security-focused code auditor. Provide actionable findings.",
        },
        {
            "role": "user",
            "content": _build_user_message(
                code=req.code,
                user_prompt=user_prompt,
                context_block=context_block,
            ),
        },
    ]

    client = OllamaClient(
        base_url=config.ollama_base_url,
        timeout_s=config.ollama_request_timeout_s,
    )
    options = build_ollama_options(config)

    t2 = time.perf_counter()
    report = await client.chat(
        model=config.ollama_model,
        messages=messages,
        options=options,
    )
    timings["llm_s"] = float(time.perf_counter() - t2)

    timings["total_s"] = float(sum(timings.values()))
    return AuditResponse(report=report, retrieved=retrieved, points=points, timings=timings)


def load_runtime_config() -> AppConfig:
    from ..core.config import load_config

    return load_config()


def _format_context(items: list[dict[str, Any]]) -> str:
    if not items:
        return ""

    parts: list[str] = []
    for item in items:
        path = str(item.get("path", ""))
        score = item.get("score")
        content = str(item.get("content", ""))
        parts.append(
            "\n".join(
                [
                    f"FILE: {path}",
                    f"SCORE: {score}",
                    "CONTENT:",
                    content,
                ]
            )
        )

    return "\n\n---\n\n".join(parts)


def _build_user_message(code: str, user_prompt: str, context_block: str) -> str:
    prompt_parts: list[str] = []

    if user_prompt:
        prompt_parts.append(user_prompt)

    if context_block:
        prompt_parts.append("Relevant repository context:\n" + context_block)

    prompt_parts.append("Target code to audit:\n" + code)

    prompt_parts.append(
        "Return:\n"
        "1) Summary\n"
        "2) Findings (severity, evidence, exploit scenario)\n"
        "3) Fix recommendations (with code snippets when helpful)\n"
    )

    return "\n\n".join(prompt_parts)
