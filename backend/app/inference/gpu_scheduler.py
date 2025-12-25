from __future__ import annotations

from typing import Any

from ..core.config import AppConfig


def build_ollama_options(config: AppConfig) -> dict[str, Any]:
    options: dict[str, Any] = {}
    if config.ollama_num_gpu is not None:
        options["num_gpu"] = config.ollama_num_gpu

    return options
