from __future__ import annotations

import hashlib


def stable_id(prefix: str, text: str) -> str:
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"