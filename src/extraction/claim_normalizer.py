from __future__ import annotations

import re


class ClaimNormalizer:
    def normalize(self, text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[“”\"'`]", "", text)
        text = re.sub(r"\s*[,;:]\s*", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()