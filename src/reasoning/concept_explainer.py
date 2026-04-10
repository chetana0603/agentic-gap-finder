from __future__ import annotations

import re
from typing import Dict, List


class ConceptExplainer:
    """
    Lightweight grounded explainer for simple concept questions.
    """

    def generate(self, query: str, chunks: List[Dict]) -> str:
        if not chunks:
            return "I could not find enough grounded material in the indexed corpus to explain this concept."

        cleaned_texts = []
        seen = set()

        for chunk in chunks[:6]:
            text = (chunk.get("text") or "").strip()
            if not text:
                continue

            text = self._clean_text(text)
            if not text or text in seen:
                continue

            seen.add(text)
            cleaned_texts.append(text)

        if not cleaned_texts:
            return "I found relevant material, but it was not clean enough to form a concise explanation."

        first = cleaned_texts[0]
        rest = " ".join(cleaned_texts[1:4]) if len(cleaned_texts) > 1 else ""

        if rest:
            return f"{first} Additional retrieved evidence suggests: {rest}"

        return first

    def _clean_text(self, text: str) -> str:
        text = re.sub(r"\s+", " ", text).strip()
        return text[:1600]