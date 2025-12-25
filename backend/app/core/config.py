import os
from dataclasses import dataclass


@dataclass(frozen=True)
class AppConfig:
    ollama_base_url: str
    ollama_model: str
    ollama_request_timeout_s: float
    ollama_num_gpu: int | None

    chroma_persist_dir: str
    chroma_collection: str
    manifest_path: str

    embedding_model_name: str


def load_config() -> AppConfig:
    return AppConfig(
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/api"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3:8b-instruct-q4_K_M"),
        ollama_request_timeout_s=float(os.getenv("OLLAMA_TIMEOUT_S", "600")),
        ollama_num_gpu=_read_int_env("OLLAMA_NUM_GPU"),
        chroma_persist_dir=os.getenv("CHROMA_PERSIST_DIR", "data/chroma"),
        chroma_collection=os.getenv("CHROMA_COLLECTION", "code"),
        manifest_path=os.getenv("MANIFEST_PATH", "data/manifests/manifest.json"),
        embedding_model_name=os.getenv(
            "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
        ),
    )


def _read_int_env(name: str) -> int | None:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return None
    return int(value)
