from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List

try:
    from sentence_transformers import CrossEncoder
except Exception:
    CrossEncoder = None


class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self.model = None

        if CrossEncoder is not None:
            try:
                self.model = CrossEncoder(model_name)
            except Exception:
                self.model = None

    def rerank_claims(self, query: str, claims: List[Dict]) -> List[Dict]:
        if not claims:
            return []

        if self.model is not None:
            pairs = [(query, c.get("claim_text", "")) for c in claims]
            try:
                scores = self.model.predict(pairs)
                reranked = []
                for claim, score in zip(claims, scores):
                    item = dict(claim)
                    item["retrieval_score"] = float(score)
                    reranked.append(item)
                reranked.sort(key=lambda x: x.get("retrieval_score", 0.0), reverse=True)
                return reranked
            except Exception:
                pass

        return self._heuristic_rerank(query, claims, text_field="claim_text")

    def rerank_chunks(self, query: str, chunks: List[Dict]) -> List[Dict]:
        if not chunks:
            return []

        if self.model is not None:
            pairs = [(query, c.get("text", "")) for c in chunks]
            try:
                scores = self.model.predict(pairs)
                reranked = []
                for chunk, score in zip(chunks, scores):
                    item = dict(chunk)
                    item["retrieval_score"] = float(score)
                    reranked.append(item)
                reranked.sort(key=lambda x: x.get("retrieval_score", 0.0), reverse=True)
                return reranked
            except Exception:
                pass

        return self._heuristic_rerank(query, chunks, text_field="text")

    def _heuristic_rerank(self, query: str, items: List[Dict], text_field: str) -> List[Dict]:
        query_terms = self._tokenize(query)
        reranked = []

        for item in items:
            text = item.get(text_field, "") or ""
            base_score = float(item.get("retrieval_score", 0.0) or 0.0)

            lexical = self._lexical_overlap_score(query_terms, self._tokenize(text))
            phrase_bonus = self._phrase_bonus(query, text)
            title_style_bonus = self._title_style_bonus(text)
            noise_penalty = self._noise_penalty(text)

            score = (
                0.45 * base_score
                + 0.35 * lexical
                + 0.15 * phrase_bonus
                + 0.05 * title_style_bonus
                - 0.15 * noise_penalty
            )

            updated = dict(item)
            updated["retrieval_score"] = float(score)
            reranked.append(updated)

        reranked.sort(key=lambda x: x.get("retrieval_score", 0.0), reverse=True)
        return reranked

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"[a-zA-Z0-9\-]+", text.lower())

    def _lexical_overlap_score(self, query_terms: List[str], text_terms: List[str]) -> float:
        if not query_terms or not text_terms:
            return 0.0

        q = Counter(query_terms)
        t = Counter(text_terms)

        overlap = sum(min(q[w], t[w]) for w in q)
        denom = max(len(set(query_terms)), 1)
        return overlap / denom

    def _phrase_bonus(self, query: str, text: str) -> float:
        q = query.lower().strip()
        t = text.lower()

        bonuses = 0.0
        for phrase in [
            "reinforcement learning",
            "multi-agent reinforcement learning",
            "offline reinforcement learning",
            "policy gradient",
            "sample efficiency",
            "exploration",
            "generalization",
            "coordination",
        ]:
            if phrase in q and phrase in t:
                bonuses += 0.25
        return min(bonuses, 1.0)

    def _title_style_bonus(self, text: str) -> float:
        if len(text.split()) > 4 and len(text) < 180:
            return 0.2
        return 0.0

    def _noise_penalty(self, text: str) -> float:
        t = text.lower()
        bad = [
            "discussion and future work",
            "numerical experiments",
            "algorithm 1",
            "table ",
            "figure ",
            "appendix",
            "supported by",
            "email:",
            "published as a conference paper",
        ]
        return 1.0 if any(p in t for p in bad) else 0.0