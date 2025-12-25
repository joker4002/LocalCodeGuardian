from __future__ import annotations

import hashlib


def md5_bytes(data: bytes) -> str:
    h = hashlib.md5()
    h.update(data)
    return h.hexdigest()


def md5_text(text: str) -> str:
    return md5_bytes(text.encode("utf-8", errors="ignore"))
