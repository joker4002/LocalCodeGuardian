from __future__ import annotations


class ModelServiceUnavailable(Exception):
    pass


class CudaOutOfMemoryError(Exception):
    pass


def is_cuda_oom(exc: BaseException) -> bool:
    message = str(exc).lower()
    return "cuda out of memory" in message or "cublas" in message
